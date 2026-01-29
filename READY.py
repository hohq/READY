import argparse
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1" 
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ['RAY_worker_num_grpc_internal_threads'] = '1'
os.environ['TORCH_NUM_THREADS']='1'

from population import *
from utils import *
from utils.client_utils import save_llm_stats
from utils.log_utils import LogActor, remote_log_info, remote_log_warning, remote_log_error, remote_log_success
from ray_utils import _C1_remote, _C2_remote, _M1_remote, _M2_remote,_M3_remote,_vanllm_remote # 导入
from evo_operators import *
from database import IndividualRecorder
from knowledge_transfer import transfer_direction_decide, transfer_knowledge_direction  # <--- 新增这一行
import pandas as pd
# from problem import *
from evaluator import * 
import traceback
# from problem.problem import evaluate_algorithm_on_problem
from utils.generate_utils import set_llm_config  # 新增导入
from concurrent.futures import ThreadPoolExecutor, as_completed
import shutil
import re
import ray
import sys
from loguru import logger
import openai
import datetime
from tqdm import tqdm
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from evaluator.evaluator import Evaluator
from database import IndividualRecorder
sys.path.append(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

timestamp = datetime.datetime.now().strftime("%Y-%m-%d-%H:%M:%S")
os.environ.setdefault("RAY_TMPDIR", "/root/autodl-tmp/ray_tmp/ray")
os.environ.setdefault("TMPDIR", "/root/autodl-tmp/ray_tmp")


class READY:
    """
    READY class for evolutionary algorithms.
    """

    def __init__(self, task_description_list,task_brief_description_list, config):
        if not ray.is_initialized():
            # 定义环境变量字典
            env_vars = {
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "VECLIB_MAXIMUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "TORCH_NUM_THREADS": "1",                  # [新增] 关键：限制 PyTorch 线程
                "RAY_worker_num_grpc_internal_threads": "1" # [新增] 限制 Ray 通信线程
            }
            
            ray.init(
                ignore_reinit_error=True,
                _temp_dir=os.environ.get("RAY_TMPDIR", "/root/autodl-tmp/ray_tmp/ray"),
                logging_level="ERROR",
                include_dashboard=False,
                # [新增] 强制 Ray Worker 使用单线程模式
                runtime_env={"env_vars": env_vars} 
            )
        self.task_description_list = task_description_list
        self.task_brief_description_list=task_brief_description_list
        self.config = config
        record_dir = self.config.get(
            "individual_record_dir", f"output/{timestamp}/individual_records"
        )
        self.recorder = IndividualRecorder(record_dir)
        
        self.log_actor=LogActor.remote(log_path=f"log/ready_run_ray_{timestamp}.log")        
        # 保存日志路径，以便传递给 Ray workers
        remote_log_info(self.log_actor, "LogActor initialized for READY.")
        self.llm_config = get_llm_client_config(self.config)

        # 在 config 里保存一份“纯数据”的 llm_runtime，用于 Ray 进程重建 client
        self.config["llm_runtime"] = {
            "API_KEY": self.llm_config["API_KEY"],
            "BASE_URL": self.llm_config["BASE_URL"],
            "model": self.llm_config["model"],
        }
    

    def initialization(self):
        remote_log_info(self.log_actor, "Initializing population...")
        set_llm_config(self.llm_config)
        
        self.READY_population = Population(
            config=self.config,
            client=self.llm_config["client"],
            task_description_list=self.task_description_list,
            task_brief_description_list=self.task_brief_description_list,
        )
        self.READY_population.init_population(difference_rate=0.1,llm_runtime=self.config["llm_runtime"],log_actor=self.log_actor)
        for nich in self.READY_population.niches:
            self.recorder.add(-1, nich.metabbo_algorithm, "initial", nich.individuals, "selected")
        self.recorder.flush(-1)
        remote_log_info(self.log_actor, "Initialization complete.")




    def run(self, epoches):
        """
        用 Ray 并行：以**个体为粒度**全局并行，
        对所有 niche 的所有个体统一提交算子任务。
        """
        remote_log_info(self.log_actor, "Starting run method.")
        remote_log_info(self.log_actor,f"ablation: {self.config.get('ablation_replace_ops', [])}")
        # ("ablation: ",self.config.get("ablation_replace_ops", []))
        writer = SummaryWriter(log_dir="/root/tf-logs")
        llm_config = self.config["llm_runtime"]

        for epoch in tqdm(range(epoches), desc="Evolving"):
            remote_log_info(self.log_actor, f"Starting Epoch {epoch + 1}/{epoches}")
            new_archive_candidates = []


            all_inds = []
            for nich in self.READY_population.niches:
                for ind in nich.individuals:
                    all_inds.append((nich, ind))

            remote_log_info(
                self.log_actor,
                f"[Epoch {epoch}] Global parallel over {len(all_inds)} individuals."
            )

            task_tracking = {} 
            MAX_RETRIES = 1    
            TASK_TIMEOUT = 4000 

            def submit_task(nich, op_type, ind, retry_count=0):
                if op_type == "M1":
                    ref = _M1_remote.remote(llm_config, self.config, ind, self.READY_population, self.log_actor)
                elif op_type == "M3":
                    ref = _M3_remote.remote(llm_config, self.config, self.config["parent_m"], ind, self.READY_population, self.log_actor)
                elif op_type == "C2":
                    ref = _C2_remote.remote(llm_config, self.config, ind, self.config["parent_m"], self.READY_population, self.log_actor)
                elif op_type == "C1":
                    ref = _C1_remote.remote(llm_config, self.config, self.READY_population, ind, self.log_actor)
                elif op_type == "M2":
                    ref = _M2_remote.remote(llm_config, self.config, ind, self.READY_population, self.log_actor)
                elif op_type == "VANLLM":
                    ref = _vanllm_remote.remote(llm_config, self.config, ind, self.READY_population, self.log_actor)
                else:
                    return None
                return ref

            for nich, ind in all_inds:
                for op_type in ["M1", "M3", "C2", "C1", "M2"]:
                    if op_type not in self.config["ablation_replace_ops"]:
                        ref = submit_task(nich, op_type, ind)
                        if ref:
                            task_tracking[ref] = {"info": (nich, op_type, ind), "retries": 0, "start_time": time.time()}
                    else:
                        # 使用 vanLLM 替代复杂算子逻辑，注意参数数量与 ray_utils 一致
                        op_type="VANLLM"
                        ref=submit_task(nich, op_type, ind)
                        # ref = _vanllm_remote.remote(llm_config, self.config, ind, self.READY_population, self.log_actor)
                        if ref:
                            task_tracking[ref] = {"info": (nich, "VANLLM", ind), "retries": 0, "start_time": time.time()}

            # ========= 3. 异步取回结果 & 超时重试逻辑 =========
            final_results = [] # 存储 ( (nich, op_type), (ind_new, op_name) )
            
            pbar = tqdm(total=len(task_tracking), desc=f"Epoch {epoch} Tasks", leave=False)
            while task_tracking:
                # 每 10 秒检查一次完成情况
                ready_refs, _ = ray.wait(list(task_tracking.keys()), timeout=10.0)
                
                now = time.time()
                for ref in ready_refs:
                    task_data = task_tracking.pop(ref)
                    nich, op_type, ind = task_data["info"]
                    try:
                        res = ray.get(ref) # 此时已 ready，不会阻塞
                        if res[0] is None: # 逻辑失败（如 LLM 报错）
                            if task_data["retries"] < MAX_RETRIES:
                                remote_log_warning(self.log_actor, f"[Retry] Task {op_type} for {getattr(ind,'id','NA')} failed, retrying...")
                                new_ref = submit_task(nich, op_type, ind, task_data["retries"] + 1)
                                task_tracking[new_ref] = {"info": (nich, op_type, ind), "retries": task_data["retries"] + 1, "start_time": now}
                                continue # 不更新进度条
                            else:
                                remote_log_error(self.log_actor, f"[Failed] Task {op_type} for {getattr(ind,'id','NA')} exhausted retries.")
                        
                        final_results.append(((nich, op_type), res))
                        pbar.update(1)
                    except Exception as e:
                        remote_log_error(self.log_actor, f"Ray get error: {e}")

                # 检查超时卡死的任务
                for ref, data in list(task_tracking.items()):
                    duration = now - data["start_time"]
                    if duration > TASK_TIMEOUT:
                        nich, op_type, ind = data["info"]
                        remote_log_error(self.log_actor, f"[Timeout] Task {op_type} for {getattr(ind,'id','NA')} ran {duration:.1f}s. Cancelling...")
                        ray.cancel(ref, force=True) # 强制杀死卡死的 Worker 进程
                        task_tracking.pop(ref)
                        
                        if data["retries"] < MAX_RETRIES:
                            remote_log_warning(self.log_actor, f"[Retry] Resubmitting timed-out task {op_type}...")
                            new_ref = submit_task(nich, op_type, ind, data["retries"] + 1)
                            task_tracking[new_ref] = {"info": (nich, op_type, ind), "retries": data["retries"] + 1, "start_time": now}
                        else:
                            pbar.update(1) # 彻底放弃
            pbar.close()

            # ========= 4. 按 niche 聚合新个体 & 记录 by_operator =========
            per_niche_generated = {nich: [] for nich in self.READY_population.niches}
            per_niche_by_op = {
                nich: {"M1": [], "M3": [], "C2": [], "C1": [], "M2": [],"VANLLM": []}
                for nich in self.READY_population.niches
            }

            for (nich, _), (res, op_name) in final_results:
                ind_new = None
                # 处理 M3 算子特有的返回结构 (Individual, Summary)
                if op_name == "M3":
                    ind_new, summary = res
                    if summary:
                        # 必须在主进程中显式调用，才能更新主进程的 Archive 状态
                        self.READY_population.archive.summary_collect(summary)
                else:
                    ind_new = res

                if ind_new is not None:
                    per_niche_generated[nich].append(ind_new)
                    per_niche_by_op[nich].setdefault(op_name, []).append(ind_new)

            # ========= 5. 对每个 niche 做选择、记录 =========
            for nich in self.READY_population.niches:
                generated_population = per_niche_generated.get(nich, [])
                by_operator = per_niche_by_op.get(nich, {})

                # 分 operator 记录生成个体
                try:
                    for op, inds in by_operator.items():
                        if not inds:
                            continue
                        self.recorder.add(
                            epoch,
                            nich.metabbo_algorithm,
                            op,
                            inds,
                            "generated",
                        )
                except Exception as e:
                    remote_log_error(
                        self.log_actor,
                        f"Recorder add generated failed for niche {nich.metabbo_algorithm}: {e}",
                    )

                # 环境选择：原个体 + 新个体
                candidates = nich.individuals + generated_population
                selected, unselected = nich.selection(candidates)

                nich.individuals = selected

                # 记录选择结果
                try:
                    self.recorder.add(
                        epoch,
                        nich.metabbo_algorithm,
                        "selection",
                        selected,
                        "selected",
                    )
                    self.recorder.add(
                        epoch,
                        nich.metabbo_algorithm,
                        "selection",
                        unselected,
                        "eliminated",
                    )
                except Exception as e:
                    remote_log_error(
                        self.log_actor,
                        f"Recorder add selection failed for niche {nich.metabbo_algorithm}: {e}",
                    )

                # 累积未选中个体，统一入档
                new_archive_candidates.extend(unselected)
                
            # ========= 6. 知识迁移、档案更新、统计等保持不变 =========
            # ... 下面保持你原来的 KT、archive、统计等代码不变 ...
            # 进行知识迁移
            # === Knowledge Transfer Start ===
            if self.config.get("enable_knowledge_transfer", True):
                try:
                    # 1. 决定迁移方向
                    kt_pairs = transfer_direction_decide(
                        s_t_num=3,
                        # 这个参数应该设定为？ 
                        # 我的想法是n*(n-1)/2
                        llm_config=self.config["llm_runtime"], 
                        population=self.READY_population, 
                        log_actor=self.log_actor
                    )
                    
                    # 2. 生成迁移个体
                    # [修改] 传入 self.READY_population 以便记录历史
                    kt_results = transfer_knowledge_direction(
                        kt_pairs, 
                        self.log_actor, 
                        self.READY_population,
                        llm_config=self.config["llm_runtime"]
                    )
                    
                    # 3. 按目标 Niche 分组整理新个体
                    from collections import defaultdict
                    kt_by_niche = defaultdict(list)
                    for res in kt_results:
                        new_ind = res["new_individual"]
                        if new_ind is not None:
                            # res["target_niche"] 是 map 中的 dict {'index':..., 'niche':...}
                            target_niche_obj = res["target_niche"]["niche"]
                            kt_by_niche[target_niche_obj].append(new_ind)
                    
                    # 4. 替换最差个体
                    for niche, new_inds in kt_by_niche.items():
                        if not new_inds:
                            continue
                        
                        # 记录生成的 KT 个体
                        self.recorder.add(epoch, niche.metabbo_algorithm, "KT", new_inds, "generated")

                        # 排序：假设 fitness 越小越好，从小到大排，最差的(Fitness最大)在最后
                        # 如果是最大化问题，请改为 reverse=True
                        niche.individuals.sort(key=lambda x: x.fitness)
                        
                        # 确定替换数量，不能超过种群现有数量
                        num_replace = min(len(new_inds), len(niche.individuals))
                        
                        if num_replace > 0:
                            remote_log_info(self.log_actor, f"[KT] Replacing worst {num_replace} individuals in {niche.metabbo_algorithm}")
                            
                            # 替换列表末尾的个体 (最差的)
                            # 例如: [Best, Medium, Worst], new=[New] -> [Best, Medium, New]
                            replaced_inds=[]
                            for i in range(num_replace):
                                # 倒数第 i+1 个位置
                                idx_to_replace = -(i + 1)
                                replaced_ind=niche.individuals[idx_to_replace]
                                replaced_inds.append(replaced_ind)
                                niche.individuals[idx_to_replace] = new_inds[i]
                            # 这里应该把替换进去的个体也加入档案
                            new_archive_candidates.extend(replaced_inds)
                            # 再次排序保持有序状态，方便后续操作
                            niche.individuals.sort(key=lambda ind: ind.fitness, reverse=False)
                    # self.recorder.add(
                    #         epoch,
                    #         nich.metabbo_algorithm,
                    #         "epoch_final",
                    #         selected,
                    #         "epoch",
                    #     )
                except Exception as e:
                    remote_log_error(self.log_actor, f"[KT] Knowledge Transfer failed: {e}")
                    remote_log_error(self.log_actor, traceback.format_exc())
            else:
                remote_log_info(self.log_actor, "[KT] Knowledge Transfer is disabled in config.")
            # === Knowledge Transfer End ===
            
            # [Bug] 这里的 nich 和 selected 是上一层循环残留的变量，只会记录最后一个 niche
            # 建议将其移入上方的选择循环中，或者重新遍历记录
            for nich in self.READY_population.niches:
                self.recorder.add(
                        epoch,
                        nich.metabbo_algorithm,
                        "epoch_final",
                        nich.individuals, # 使用当前 niche 的个体
                        "epoch",
                    )
            
            # ===== 统一更新存档 =====
            for ind in new_archive_candidates:
                self.READY_population.archive.add(ind)
            self.READY_population.archive.update_archive()

            # 保存记录
            path = self.recorder.flush(epoch)
            if path:
                remote_log_info(self.log_actor, f"Recorded individuals saved to {path}")

            # niche 内部统计
            for nich in self.READY_population.niches:
                nich.nich_fitness_collect()
                remote_log_info(self.log_actor, f"Track of the nich:{nich.collect_fitness_all}")

            # 统计指标
            code_lengths = [
                len(ind.reward_code)
                for nich in self.READY_population.niches
                for ind in nich.individuals
            ]
            fitnesses = [
                ind.fitness
                for nich in self.READY_population.niches
                for ind in nich.individuals
            ]
            avg_length = np.mean(code_lengths) if code_lengths else 0
            max_length = np.max(code_lengths) if code_lengths else 0
            min_length = np.min(code_lengths) if code_lengths else 0
            avg_fitness = np.mean(fitnesses) if fitnesses else 0
            max_fitness = np.max(fitnesses) if fitnesses else 0
            min_fitness = np.min(fitnesses) if fitnesses else 0

            # 写入 TensorBoard
            writer.add_scalar("code_length/avg", float(avg_length), epoch)
            writer.add_scalar("code_length/max", float(max_length), epoch)
            writer.add_scalar("code_length/min", float(min_length), epoch)
            writer.add_scalar("fitness/avg", float(avg_fitness), epoch)
            writer.add_scalar("fitness/max", float(max_fitness), epoch)
            writer.add_scalar("fitness/min", float(min_fitness), epoch)

            remote_log_info(self.log_actor,
                f"Epoch {epoch + 1} code length stats: "
                f"avg={avg_length}, max={max_length}, min={min_length}"
            )
            remote_log_info(self.log_actor, f"Epoch {epoch + 1} finished.")
            # 删除两代之外的 agentmodel
            self._cleanup_agent_models(epoch, generations_to_keep=2)

        writer.close()

    def _cleanup_agent_models(self, current_generation, generations_to_keep=2):
        """
        删除指定代数之外的 agentmodel，只保留最新的 3 个模型。
        适配新的路径结构：agent_model/{algo}_evaluator/{timestamp}_{uuid}
        """
        # 获取当前配置中所有需要优化的算法
        algs_to_opt = self.config.get("algs_to_opt", [])
        if not algs_to_opt:
            algs_to_opt = ["RLDAS"] 

        base_agent_dir = self.config.get("agent_root_dir", "agent_model")

        for algo in algs_to_opt:
            # 构造该算法的模型保存目录
            agent_save_dir = os.path.join(base_agent_dir, f"{algo}_evaluator")
            
            if not os.path.exists(agent_save_dir):
                # 如果该算法还没生成模型目录，跳过
                continue

            # 获取所有模型目录
            model_dirs = []
            for d in os.listdir(agent_save_dir):
                full_path = os.path.join(agent_save_dir, d)
                if not os.path.isdir(full_path):
                    continue
                
                # 适配新的命名格式: YYYYMMDD_HHMMSS_UUID (例如: 20251116_213000_a1b2c3d4)
                # 正则匹配: 8位数字 + _ + 6位数字 + _ + 任意字符
                match = re.match(r"^(\d{8}_\d{6})_.*$", d)
                if match:
                    timestamp_str = match.group(1) # 提取 YYYYMMDD_HHMMSS
                    try:
                        timestamp = datetime.datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S")
                        model_dirs.append((full_path, timestamp))
                    except ValueError:
                        remote_log_warning(self.log_actor, f"Could not parse timestamp from directory: {d}")
                else:
                    # 兼容旧格式 (带 T 的) 以防万一
                    match_old = re.match(r"^(\d{8}T\d{6})_.*$", d)
                    if match_old:
                        try:
                            timestamp = datetime.datetime.strptime(match_old.group(1), "%Y%m%dT%H%M%S")
                            model_dirs.append((full_path, timestamp))
                        except ValueError:
                            pass

            # 按时间戳降序排序 (最新的在前)
            model_dirs.sort(key=lambda item: item[1], reverse=True)

            # 保留最新的 3 个模型 (或者 generations_to_keep，这里按你原逻辑保留3个)
            # 如果你想保留更多，可以把 3 改为 generations_to_keep + 1 之类的
            keep_count = 3 
            
            if len(model_dirs) > keep_count:
                dirs_to_remove = model_dirs[keep_count:]
                for model_path, _ in dirs_to_remove:
                    try:
                        shutil.rmtree(model_path)  # 删除整个目录
                        # remote_log_info(self.log_actor, f"Deleted old agent model: {model_path}")
                    except Exception as e:
                        remote_log_error(self.log_actor, f"Error deleting {model_path}: {e}")

    def output_result(self):
        remote_log_info(self.log_actor, "Algorithm run finished.")
        best_individuals=[]
        for nich in self.READY_population.niches:
            remote_log_info(self.log_actor, f"Track of the nich{nich.metabbo_algorithm}:{nich.collect_fitness_all}")
            remote_log_info(self.log_actor, f"Best individual in nich {nich.niche_id}:")
            best_individual = nich.get_representative_individual()
            remote_log_info(self.log_actor,f"Thought: {best_individual.thought}")
            remote_log_info(self.log_actor,f"Code:\n{best_individual.reward_code}")
            remote_log_info(self.log_actor, f"Fitness: {best_individual.fitness}")
            best_individuals.append(best_individual)

        self.save_best_individuals(best_individuals=best_individuals)        
        
        
    def save_best_individuals(self,best_individuals=None):
        if best_individuals is None:
            best_individuals = []
            for nich in self.READY_population.niches:
                best_individuals.append(nich.get_representative_individual())
        output_dir = f"output/{timestamp}/best_individuals"
        os.makedirs(output_dir, exist_ok=True)
        df=pd.DataFrame(columns=["Niche_ID","Fitness", "Thought", "Code"])
        
        # [新增] 保存 baseline 信息的 DataFrame
        baseline_data = []

        for idx, individual in enumerate(best_individuals):
            # niche_id 是 1-based，需要减 1 才能作为 list 索引
            niche_id = individual.niche_id
            current_niche = self.READY_population.niches[niche_id - 1] # [修复]
            
            if individual is None:
                remote_log_warning(self.log_actor, f"No best individual found in niche {current_niche.metabbo_algorithm}. Skipping save.")
                continue
            niche_dir = os.path.join(output_dir, f"niche_{idx}")
            os.makedirs(niche_dir, exist_ok=True)
            file_path = os.path.join(niche_dir, "best_individual.txt")
            with open(file_path, "w") as f:
                f.write(f"Fitness: {individual.fitness}\n")
                f.write(f"Thought: {individual.thought}\n")
                f.write("Code:\n")
                f.write(individual.reward_code)
            remote_log_info(self.log_actor, f"Saved best individual of niche {current_niche.metabbo_algorithm} to {file_path}")
            df.loc[idx]=[idx,individual.fitness,individual.thought,individual.reward_code]
            

            baseline_cost = getattr(current_niche, "baseline_stat_full_cost", getattr(current_niche, "baseline_stat", None))
            baseline_fitness = getattr(current_niche, "baseline_fitness", None)

            if baseline_cost:
                baseline_record = {
                    "Niche_ID": niche_id,
                    "Algorithm": current_niche.metabbo_algorithm,
                    "Baseline_Fitness": baseline_fitness,
                    "Baseline_Stat": str(baseline_cost) 
                }
                baseline_data.append(baseline_record)
                
                # 也可以单独保存每个 niche 的 baseline 到文件
                baseline_path = os.path.join(niche_dir, "baseline_stat.txt")
                with open(baseline_path, "w") as f:
                    f.write(f"Baseline Fitness: {baseline_fitness}\n")
                    f.write(str(baseline_cost))

        csv_path=os.path.join(output_dir, "best_individuals_summary.csv")
        df.to_csv(csv_path,index=False)
        remote_log_info(self.log_actor, f"Saved summary of best individuals to {csv_path}")
        
        # [新增] 保存汇总的 baseline 信息
        if baseline_data:
            baseline_df = pd.DataFrame(baseline_data)
            baseline_csv_path = os.path.join(output_dir, "baseline_summary.csv")
            baseline_df.to_csv(baseline_csv_path, index=False)
            remote_log_info(self.log_actor, f"Saved summary of baselines to {baseline_csv_path}")
        
        
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="READY Ablation Runner")
    parser.add_argument("--replace_ops", nargs="+", default=[], help="Operators to replace with vanLLM")
    parser.add_argument("--selection", default="mild_prob_ranked", help="Selection method")
    parser.add_argument("--no_kt", action="store_true", help="Disable Knowledge Transfer")
    parser.add_argument("--exp_name", default="", help="Experiment name suffix")
    parser.add_argument("--llm", default="", help="LLM model to use")
    parser.add_argument("--epochs", type=int, default=7, help="Number of epochs to evolve")
    
    args, unknown = parser.parse_known_args()
    if args.exp_name:
        timestamp = f"{args.exp_name}_{timestamp}"
        print(f"=== Running Experiment: {args.exp_name} | Timestamp: {timestamp} ===")

    # 将超参数放入配置字典
    config = {
        "Niche_nums": 4,  # 修正键名
        "CN_chose_niches_k": 2,
        "parent_m": 2,

        "llm": "deepseek-chat",

        "ablation_replace_ops": [], 
        

        "niche_selection_method": "mild_prob_ranked",


        "enable_knowledge_transfer": True,


        "algs_to_opt": ["DEDQN","RLEPSO","RLDAS"],
        
        "seed": 124825,


        

        "k": 2,
        "Population_size_N": 4,
        "archive_size_E": 100,
        "Niche_size": 5,  
        "problem_description": "bbob-10D",
        "train_problem": "bbob-10D",

        "train_parallel_mode": "dummy",
        "test_parallel_mode": "Serial",

        "test_run":3,
        "train_difficulty": "difficult",
        "device": "cpu",
        "test_problem": "bbob-10D",

        "cleanup_after_eval": True,
        "cleanup_on_error": False,         
        "cleanup_baseline_artifacts": False,
        "test_difficulty": "difficult",

        "train_time_limit_sec":1800, 
        "no_tb":True
    }

    if args.replace_ops:
        config["ablation_replace_ops"] = args.replace_ops
    if args.selection:
        config["niche_selection_method"] = args.selection
    if args.no_kt:
        config["enable_knowledge_transfer"] = False
        print(">> Ablation: Knowledge Transfer DISABLED via command line.")
    if args.llm:
        config["llm"] = args.llm
        print(f">> LLM override: {config['llm']}")
    
    print(f"Final Config - Replace Ops: {config.get('ablation_replace_ops')}")
    print(f"Final Config - Selection: {config.get('niche_selection_method')}")


    algo_desc_list = []
    task_description_list = []
    task_brief_description_list=[]
    for i, algorithm in enumerate(config["algs_to_opt"]):
        algo_desc = prompts_utils.get_metabbo_algorithm_description(algorithm)
        
        get_algorithms_reward_info_description = (
            prompts_utils.get_algorithms_reward_info_description(algorithm)
        )
        get_problem_reward_info_description = (
            prompts_utils.get_algorithms_reward_info_description("Problem")
        )
        
        task_description = prompts_utils.construct_task_description(
            algo_desc,
            get_algorithms_reward_info_description,
            get_problem_reward_info_description,
        )
        task_brief_description=prompts_utils.construct_task_brief_description(algo_desc)
        algo_desc_list.append((algorithm, algo_desc, task_description))
        task_description_list.append(task_description)
        task_brief_description_list.append(task_brief_description)

    ready = READY(task_description_list,task_brief_description_list, config)
    ready.initialization()
    ready.run(epoches=args.epochs)
    ready.output_result()
    
    save_llm_stats(f"output_directory/{timestamp}", log_actor=ready.log_actor)