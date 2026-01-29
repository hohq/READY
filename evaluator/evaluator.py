from loguru import logger
import numpy as np
import torch
import math
import gc
import psutil # <--- 1. 导入 psutil 库
import time
import shutil  # 新增
import traceback
from metaevobox import Config, Trainer, Tester, get_baseline # 导入 Tester 和 get_baseline
from .optimizer import *
from .trainer import *
from metaevobox.environment.problem.utils import construct_problem_set
import sys
import os
import re
import ray 
import logging 
from utils.log_utils import remote_log, remote_log_success, remote_log_error, remote_log_info,remote_log_debug,remote_log_warning
import copy
import uuid
import textwrap  
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from unittest.mock import patch  # 新增导入
class Evaluator:
    def __init__(self, algorithm_str: str = "RLDEAFL", config: dict = None, log_actor=None):
        if config is None:
            raise ValueError("Config must be provided to initialize Evaluator.")
        self.id_counter=0
        self.config_dict = config
        self.algorithm_str = algorithm_str
        self.log_actor=log_actor
        self.time_now = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        
        self.debug_info = None  # 用于存储调试信息

        self.process = psutil.Process(os.getpid())

        self.cleanup_after_eval: bool = bool(self.config_dict.get("cleanup_after_eval", True))
        self.cleanup_on_error: bool = bool(self.config_dict.get("cleanup_on_error", False))
        self.baseline = None
        
        
    def _config_from_dict(self, ConfigCls, cfg: dict):
        """
        构造 Config：
        - 先尝试 kwargs（若支持）
        - 否则用 sys.argv 覆盖方式，传入 argparse 风格的参数（下划线）
        同时过滤掉不被 __init__ 接受的 kwargs。
        """

        valid_keys = [
            "device",
            "seed",
            "train_batch_size",
            "test_batch_size",
            "max_epoch",
            "maxFEs",
            "train_parallel_mode",
            "test_parallel_mode",
            "tb_dir",
            "dim",
            "log_dir",
            "agent_save_dir",
            "baselines",
            "train_time_limit_sec",
            "no_tb",
            "test_run",
            "train_problem",
            "test_problem",
            "train_difficulty",
            "test_difficulty",
            "problem_description",

            "cleanup_after_eval",
            "cleanup_on_error",
        ]
        filtered = {k: v for k, v in cfg.items() if k in valid_keys}

        with patch.object(sys, "argv", ["worker"]):
            print("filtered", filtered)
            return ConfigCls(filtered)

    def get_trainer_optimizer_cls(self):
        if self.algorithm_str == "RLDEAFL":
            OptCls = RLDEAFL_Optimizer
            AgentCls = RLDEAFL
        elif self.algorithm_str == "QLPSO":
            OptCls = QLPSO_Optimizer
            AgentCls = QLPSO
        elif self.algorithm_str == "GLEET":
            OptCls = GLEET_Optimizer
            AgentCls = GLEET
        elif self.algorithm_str == "LDE":
            OptCls = LDE_Optimizer
            AgentCls = LDE
        elif self.algorithm_str == "RLDAS":
            OptCls = RLDAS_Optimizer
            AgentCls = RLDAS
        elif self.algorithm_str == "DEDDQN":
            OptCls = DEDDQN_Optimizer
            AgentCls = DEDDQN
        elif self.algorithm_str == "DEDQN":
            OptCls = DEDQN_Optimizer
            AgentCls = DEDQN
        elif self.algorithm_str == "RLEPSO":
            OptCls = RLEPSO_Optimizer
            AgentCls = RLEPSO
        else:
            raise ValueError(f"Unsupported algorithm string: {self.algorithm_str}")
        return AgentCls, OptCls
    
    def get_trainer_optimizer(self,config):
        
        if self.algorithm_str == "RLDEAFL":
            optimizer = RLDEAFL_Optimizer(config, reward_fn=None)
            agent = RLDEAFL(config)
        elif self.algorithm_str == "QLPSO":
            optimizer = QLPSO_Optimizer(config, reward_fn=None)
            agent = QLPSO(config) # 假设有对应的Agent
        elif self.algorithm_str == "GLEET":
            optimizer = GLEET_Optimizer(config, reward_fn=None)
            agent = GLEET(config) # 假设有对应的Agent
        elif self.algorithm_str == "LDE":
            optimizer = LDE_Optimizer(config, reward_fn=None)
            agent = LDE(config)  # 假设有对应的Agent
        elif self.algorithm_str == "RLDAS":
            optimizer = RLDAS_Optimizer(config, reward_fn=None)
            agent = RLDAS(config)  # 假设有对应的Agent
        elif self.algorithm_str == "DEDDQN":
            optimizer = DEDDQN_Optimizer(config, reward_fn=None)
            agent = DEDDQN(config)  # 假设有对应的Agent
        elif self.algorithm_str == "DEDQN":
            optimizer = DEDQN_Optimizer(config, reward_fn=None)
            agent = DEDQN(config)  # 假设有对应的Agent
        elif self.algorithm_str == "RLEPSO":
            optimizer = RLEPSO_Optimizer(config, reward_fn=None)
            agent = RLEPSO(config)  # 假设有对应的Agent

        else:
            raise ValueError(f"Unsupported algorithm string: {self.algorithm_str}")
        return agent, optimizer
    
    def get_baseline(self):
        AgentCls, OptCls = self.get_trainer_optimizer_cls()

        cfg_copy = copy.deepcopy(self.config_dict)
        
        unique_suffix = uuid.uuid4().hex[:8]
        
        # Unique agent save dir
        cfg_copy["agent_save_dir"] = os.path.join(
            cfg_copy.get("agent_root_dir", "./agent_model"), 
            f"{self.algorithm_str}_baseline_{unique_suffix}"
        )
        os.makedirs(cfg_copy["agent_save_dir"], exist_ok=True)
        time_tag = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        # Unique tensorboard dir to avoid FileExistsError
        original_tb_dir = cfg_copy.get("tb_dir", "output/tensorboard")
        temp_tb_dir = os.path.join(original_tb_dir, f"baseline_temp_{self.algorithm_str}_{unique_suffix}_{time_tag}")
        cfg_copy["tb_dir"] = temp_tb_dir

        # Unique log dir to avoid FileExistsError (Fix for the new traceback)
        original_log_dir = cfg_copy.get("log_dir", "output/train_log")
        temp_log_dir = os.path.join(original_log_dir, f"baseline_temp_{self.algorithm_str}_{unique_suffix}_{time_tag}")
        cfg_copy["log_dir"] = temp_log_dir
        
        # 构造 Config
        b_config = self._config_from_dict(Config, cfg_copy)
        b_config, b_ds = construct_problem_set(b_config)
        
        b_agent = AgentCls(b_config)
        # baseline 通常使用默认 reward，或者 config 中指定的原始 reward
        b_opt = OptCls(b_config, reward_fn=None)
        b_trainer = Trainer(b_config, b_agent, b_opt, b_ds)
        
        # 执行训练
        try:
            b_trainer.train()
        except Exception as e:
            remote_log_error(self.log_actor, f"[get_baseline] Training failed: {e}")
            self._safe_rmtree(temp_tb_dir)
            self._safe_rmtree(temp_log_dir)
            self._safe_rmtree(cfg_copy["agent_save_dir"])
            raise e
        

        model_dir = b_config.agent_save_dir
        model_file = self._find_latest_model_file(model_dir)
        
        if model_file is None:
            remote_log_error(self.log_actor, "[get_baseline] Training finished but no model file found.")
            self._safe_rmtree(temp_tb_dir)
            self._safe_rmtree(temp_log_dir)
            self._safe_rmtree(cfg_copy["agent_save_dir"])
            return float("inf")

        # 构造测试配置
        test_cfg_copy = copy.deepcopy(self.config_dict)
        test_cfg_copy["baselines"] = {
            self.algorithm_str: {
                "agent": AgentCls,
                "optimizer": OptCls,
                "model_load_path": model_file,
            }
        }
        # Also use unique tb_dir for tester to be safe
        test_cfg_copy["tb_dir"] = temp_tb_dir 
        test_cfg_copy["log_dir"] = temp_log_dir
        
        test_config = self._config_from_dict(Config, test_cfg_copy)
        test_config, test_datasets = construct_problem_set(test_config)
        
        # 构建 baselines (调用 metaevobox.get_baseline)
        built_baselines, test_config = get_baseline(test_config)
        
        # 执行测试
        tester = Tester(test_config, built_baselines, test_datasets)
        try:
            tester.test(log=True)
        finally:
            # Cleanup temporary directories
            self._safe_rmtree(temp_tb_dir)
            self._safe_rmtree(temp_log_dir)
            self._safe_rmtree(cfg_copy["agent_save_dir"])
        
        # 计算 Fitness (取所有测试问题的平均值)
        if not tester.test_results or 'cost' not in tester.test_results:
             return float("inf")
             
        all_final_costs = []
        cost_dict = tester.test_results['cost']
        

        return cost_dict

    def _log_memory_usage(self, stage: str):
        """记录当前进程的内存使用情况"""
        mem_info = self.process.memory_info()
        rss_mb = mem_info.rss / (1024 * 1024)
        vms_mb = mem_info.vms / (1024 * 1024)

    def _safe_rmtree(self, path: str, retries: int = 3, delay: float = 0.2):
        if not path or not os.path.exists(path):
            return
        for i in range(retries):
            try:
                shutil.rmtree(path)
                return
            except Exception as e:
                if i == retries - 1:
                    remote_log_warning(self.log_actor, f"[Cleanup] 删除目录失败: {path}, err={e}")
                time.sleep(delay)

    def evaluate(self, individual):
        """
        便捷包装：先训练再测试，返回 (fitness, reward_sequence, reward_component_history)。
        """
        train_summary = {}
        try:
            train_summary = self.train(individual,self.config_dict)
            test_result = self.test(individual,model_file=train_summary.get("model_dir"))
            full_cost= test_result["full_cost"] if test_result["ok"] else {}
            reward_sequence = train_summary.get("reward_sequence", [])
            
            reward_component_history = train_summary.get("reward_component_history", [])
            
        except Exception as e:
            remote_log_error(self.log_actor, f"[Evaluator.evaluate] 评估失败: {e}")
            # remote_log_error(self.log_actor, traceback.format_exc())
            # 出错时是否清理
            
            if self.cleanup_on_error:
                # 尝试清理可能存在的目录
                dirs_to_clean = []
                if train_summary:
                    dirs_to_clean.append(train_summary.get("model_dir"))
                    dirs_to_clean.append(train_summary.get("tb_dir"))
                    dirs_to_clean.append(train_summary.get("log_dir"))
                self._cleanup(dirs_to_clean)
                
            individual.debug_info = traceback.format_exc()
            return float("-inf"), [], []

        # 清理与日志
        self._log_memory_usage(f"End Eval:")
        gc.collect()
        
        dirs_to_clean = []
        if train_summary:
            dirs_to_clean.append(train_summary.get("model_dir"))
            dirs_to_clean.append(train_summary.get("tb_dir"))
            dirs_to_clean.append(train_summary.get("log_dir"))
        self._cleanup(dirs_to_clean)

        return reward_sequence, reward_component_history, full_cost
        

    def _cleanup(self, paths=None):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._log_memory_usage(f"After Cleanup:")
        
        if not self.cleanup_after_eval:
            remote_log_info(self.log_actor, f"[Cleanup] cleanup_after_eval=False, skipping deletion.")
            return

        if paths is None:
            return
            
        # 支持单个路径或路径列表
        if isinstance(paths, str):
            paths = [paths]
            
        for path in paths:
            try:
                if path and os.path.isdir(path):
                    self._safe_rmtree(path)
                    # remote_log_info(self.log_actor, f"[Cleanup] 已删除目录: {path}")
            except Exception as e:
                remote_log_warning(self.log_actor, f"[Cleanup] 清理目录 {path} 时发生异常: {e}")

    def train(self, individual, config_dict):
        """
        仅执行一次训练，返回训练摘要（模型路径、奖励轨迹等），不做测试。
        """
        train_time_limit_sec = config_dict.get("train_time_limit_sec", None)

        # 用一个短 uuid 做唯一标识，避免目录过长
        time_tag = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        unique_tag = uuid.uuid4().hex[:8]
        
        # 提前定义路径变量，确保异常处理时能访问
        agent_save_path = os.path.join(
            "./agent_model",
            f"{self.algorithm_str}_evaluator",
            f"{time_tag}_{unique_tag}"
        )
        
        original_tb_dir = config_dict.get("tb_dir", "output/tensorboard")
        temp_tb_dir = os.path.join(original_tb_dir, f"train_{time_tag}_{self.algorithm_str}_{unique_tag}")
        
        original_log_dir = config_dict.get("log_dir", "output/train_log")
        temp_log_dir = os.path.join(original_log_dir, f"train_{time_tag}_{self.algorithm_str}_{unique_tag}")
        
        indiv_dir = agent_save_path # 默认值

        try:
            os.makedirs(agent_save_path, exist_ok=True)

            config_dict = dict(config_dict)
            config_dict["agent_save_dir"] = agent_save_path
            config_dict["tb_dir"] = temp_tb_dir
            config_dict["log_dir"] = temp_log_dir
            
            train_limit_dict = {
                "train_time_limit_sec": train_time_limit_sec
            }
            config_dict.update(train_limit_dict)

            config = self._config_from_dict(Config, config_dict)
            config, datasets = construct_problem_set(config)
            agent, optimizer = self.get_trainer_optimizer(config)
            trainer = Trainer(config, agent, optimizer, datasets)
            

            indiv_dir = config.agent_save_dir 
            
            self.id_counter += 1
            self._log_memory_usage("Start Train:")


            if not individual.reward_code or not isinstance(individual.reward_code, str):
                raise ValueError("Reward code is empty or not a string.")
            
            if "def reward" not in individual.reward_code:
                raise ValueError(f"Invalid reward code: missing 'def reward' definition. Content preview: {individual.reward_code[:50]}...")


            safe_code = self.wrap_reward_code_with_safety(individual.reward_code)
            optimizer.set_reward_fn(safe_code)

            trainer.train()

            reward_sequence_raw = getattr(agent, "reward_sequence", []) or []
            reward_sequence = [float(np.mean(r)) for r in reward_sequence_raw] if reward_sequence_raw else []
            reward_component_history = getattr(agent, "reward_component_history", []) or []
            summary = {
                "ok": True,
                "model_dir": config.agent_save_dir,
                "tb_dir": temp_tb_dir,   
                "log_dir": temp_log_dir, 
                "reward_sequence": reward_sequence,
                "reward_component_history": reward_component_history,
            }
            return summary
        except Exception as e:
            remote_log_error(self.log_actor, f"[Evaluator.train] 训练阶段失败: {e}")
            remote_log_error(self.log_actor, traceback.format_exc())
            individual.debug_info = traceback.format_exc()
            if self.cleanup_on_error:
                self._cleanup([indiv_dir, temp_tb_dir, temp_log_dir])
            return {
                "ok": False,
                "error": str(e),
                "traceback": traceback.format_exc(),
                "model_dir": indiv_dir,
                "tb_dir": temp_tb_dir,
                "log_dir": temp_log_dir,
                "reward_sequence": [],
                "reward_component_history": [],
            }
    def _find_latest_model_file(self,root_dir, patterns=(".pth", ".pt", ".ckpt", ".pkl")):
        latest_path, latest_mtime = None, -1
        for dirpath, _, filenames in os.walk(root_dir):
            for name in filenames:
                if name.endswith(patterns):
                    path = os.path.join(dirpath, name)
                    try:
                        mtime = os.path.getmtime(path)
                    except OSError:
                        continue
                    if mtime > latest_mtime:
                        latest_path, latest_mtime = path, mtime
        return latest_path

    def test(self, individual, model_file: str = None):
        """
        仅执行测试。若未传入 model_file，尝试使用最近一次训练产物目录扫描。
        返回测试结果文件路径与基本信息。
        """
        try:
            if model_file is None:
                remote_log_error(self.log_actor, "[Evaluator.test] model_file is None, skip testing.")
                return {
                    "ok": False,
                    "error": "model_file is None (training likely failed)",
                    "traceback": "",
                    "model_file": None,
                    "full_cost": {}
                }
            # ===============================================

            model_file = self._find_latest_model_file(model_file)
            print("model_file:", model_file)

            agent, optimizer = self.get_trainer_optimizer_cls()
            
            
            cfg_copy = copy.deepcopy(self.config_dict)
            
            unique_suffix = uuid.uuid4().hex[:8]
            time_tag = time.strftime("%Y%m%d_%H%M%S", time.localtime())
            temp_tb_dir = os.path.join(cfg_copy.get("tb_dir", "output/tensorboard"), f"test_{time_tag}_{self.algorithm_str}_{unique_suffix}")
            temp_log_dir = os.path.join(cfg_copy.get("log_dir", "output/train_log"), f"test_{time_tag}_{self.algorithm_str}_{unique_suffix}")
            
            cfg_copy["tb_dir"] = temp_tb_dir
            cfg_copy["log_dir"] = temp_log_dir
            cfg_copy["baselines"] = {
                self.algorithm_str: {
                    "agent": agent,
                    "optimizer": optimizer,
                    "model_load_path": model_file,
                }
            }
            
            
            test_config = self._config_from_dict(Config,cfg_copy)
            test_config, test_datasets = construct_problem_set(test_config)
            
            built, test_config = get_baseline(test_config)
            tester = Tester(test_config, built, test_datasets)
            tester.test(log=True)
            
            if not tester.test_results or 'cost' not in tester.test_results:
                remote_log_warning(self.log_actor, "[Evaluator.test] No cost results found.")
                return {
                    "ok": False, 
                    "error": "No cost results", 
                    "full_cost": {}
                }

            all_final_costs = []
            cost_dict = tester.test_results['cost']

            
            individual.full_cost = cost_dict
            # === 修正结束 ===
            if self.cleanup_after_eval:
                self._safe_rmtree(temp_tb_dir)
                self._safe_rmtree(temp_log_dir)
                
            return {
                "ok": True,
                "model_file": model_file,
                # "test_fitness": fitness,
                "full_cost": cost_dict,
            }
        except Exception as e:
            remote_log_error(self.log_actor, f"[Evaluator.test] 测试阶段失败: {e}")
            remote_log_error(self.log_actor, traceback.format_exc())
            individual.debug_info = traceback.format_exc()
            return {
                "ok": False,
                "error": str(e),
                "traceback": traceback.format_exc(),
                "model_file": model_file,
                "test_results_path": None,
            }
            
    def wrap_reward_code_with_safety(self, code: str) -> str:
        code = code.replace("return reward,", "return total_reward,")
        lines = code.split('\n')
        new_lines = []
        inside_reward = False
        body_indent = None
        extra_indent = "    "

        for _, line in enumerate(lines):
            if not inside_reward and re.match(r'^\s*def\s+reward\s*\(', line):
                new_lines.append(line)
                inside_reward = True
                continue

            if inside_reward:
                if not line.strip():
                    new_lines.append(line)
                    continue

                current_indent_match = re.match(r'^(\s*)', line)
                current_indent = current_indent_match.group(1) if current_indent_match else ""

                if body_indent is None:
                    body_indent = current_indent

                    # 超时 + traceback 打印
                    new_lines.append(f"{body_indent}import os")
                    new_lines.append(f"{body_indent}import sys")
                    new_lines.append(f"{body_indent}import traceback")
                    new_lines.append(f"{body_indent}try:")

                if not line.startswith(body_indent):
                    # 离开函数体：补齐 except/finally 并结束
                    new_lines.append(f"{body_indent}except Exception as e:")
                    new_lines.append(f"{body_indent}{extra_indent}traceback.print_exc(file=sys.stderr)")
                    new_lines.append(f"{body_indent}{extra_indent}raise e")
                    
                    inside_reward = False
                    body_indent = None
                    new_lines.append(line)
                else:
                    new_lines.append(extra_indent + line)
            else:
                new_lines.append(line)

        if inside_reward and body_indent is not None:
            new_lines.append(f"{body_indent}except Exception as e:")
            new_lines.append(f"{body_indent}{extra_indent}traceback.print_exc(file=sys.stderr)")
            new_lines.append(f"{body_indent}{extra_indent}raise e")  # 重新抛出异常以便外层捕获

        return "\n".join(new_lines)

