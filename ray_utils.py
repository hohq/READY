import traceback
import ray
import openai
import sys
import os
import random
import time
from loguru import logger
from utils.log_utils import remote_log, remote_log_success, remote_log_error, remote_log_info,remote_log_debug,remote_log_warning
from utils import prompts_utils, generate_utils
# 使用绝对导入 (因为 parent_dir 已经在 sys.path 中)
from evo_operators import M3
from evo_operators import C2
from evo_operators import C1
from evo_operators import M2 # 导入新算子
from evo_operators import M1
from evo_operators import vanilla_evolution # vanLLM
# 移除全局固定种子，或仅作为基准值
BASE_SEED = 124825

@ray.remote(num_cpus=3, max_retries=0)
def _m1_remote(llm_config, config, ind, population, log_actor):
    try:
        random.seed(BASE_SEED + os.getpid() + int(time.time() * 1000) % 1000)
        if "client" not in llm_config:
            llm_config = llm_config.copy()
            llm_config["client"] = openai.Client(
                api_key=llm_config["API_KEY"], base_url=llm_config["BASE_URL"],timeout=600.0
            )
        sleep_time = random.uniform(0, 10)
        time.sleep(sleep_time)  # 随机等待，避免并发请求过多
        new_ind = M1(llm_config, config, ind, population,log_actor)
        return new_ind, "M1"
    except Exception as e:
        remote_log_error(log_actor, f"[Ray-M1] ind {getattr(ind,'id','NA')} failed: {e}")
        remote_log_error(log_actor, traceback.format_exc())
        return None, "M1"
    
@ray.remote(num_cpus=3, max_retries=0)
def _se_remote(llm_config, config, parent_m, ind, population, log_actor):
    try:
        random.seed(BASE_SEED + os.getpid() + int(time.time() * 1000) % 1000)
        if "client" not in llm_config:
            llm_config = llm_config.copy()
            llm_config["client"] = openai.Client(
                api_key=llm_config["API_KEY"], base_url=llm_config["BASE_URL"],timeout=600.0
            )
        sleep_time = random.uniform(0, 10)
        time.sleep(sleep_time)  # 随机等待，避免并发请求过多
        new_ind, summary = M3(llm_config, config, parent_m, ind, population, log_actor)
        return (new_ind, summary), "M3" # 修改：返回元组包含 summary
    except Exception as e:
        remote_log_error(log_actor, f"[Ray-M3] ind {getattr(ind,'id','NA')} failed: {e}")
        remote_log_error(log_actor, traceback.format_exc())
        return (None, None), "M3"

@ray.remote(num_cpus=3, max_retries=0)
def _C2_remote(llm_config, config, ind, parent_m, population, log_actor):
    try:
        random.seed(BASE_SEED + os.getpid() + int(time.time() * 1000) % 1000)
        if "client" not in llm_config:
            llm_config = llm_config.copy()
            llm_config["client"] = openai.Client(
                api_key=llm_config["API_KEY"], base_url=llm_config["BASE_URL"],timeout=600.0
            )
        sleep_time = random.uniform(0, 10)
        time.sleep(sleep_time)  # 随机等待，避免并发请求过多
        new_ind = C2(llm_config, config, ind, parent_m, population,log_actor)
        return new_ind, "C2"
    except Exception as e:
        remote_log_error(log_actor, f"[Ray-C2] ind {getattr(ind,'id','NA')} failed: {e}")
        remote_log_error(log_actor, traceback.format_exc())
        return None, "C2"

@ray.remote(num_cpus=3, max_retries=0)
def _C1_remote(llm_config, config, population, ind, log_actor):
    try:
        random.seed(BASE_SEED + os.getpid() + int(time.time() * 1000) % 1000)
        if "client" not in llm_config:
            llm_config = llm_config.copy()
            llm_config["client"] = openai.Client(
                api_key=llm_config["API_KEY"], base_url=llm_config["BASE_URL"],timeout=600.0
            )
        sleep_time = random.uniform(0, 10)
        time.sleep(sleep_time)  # 随机等待，避免并发请求过多
        new_ind = C1(llm_config, config, population, ind,log_actor)
        return new_ind, "C1"
    except Exception as e:
        remote_log_error(log_actor, f"[Ray-C1] ind {getattr(ind,'id','NA')} failed: {e}")
        remote_log_error(log_actor, traceback.format_exc())
        return None, "C1"

@ray.remote(num_cpus=3, max_retries=0)
def _M3_remote(llm_config, config, ind, population, log_actor):
    try:
        random.seed(BASE_SEED + os.getpid() + int(time.time() * 1000) % 1000)
        if "client" not in llm_config:
            llm_config = llm_config.copy()
            llm_config["client"] = openai.Client(
                api_key=llm_config["API_KEY"], base_url=llm_config["BASE_URL"],timeout=600.0
            )
        
        sleep_time = random.uniform(0, 10)
        time.sleep(sleep_time)  # 随机等待，避免并发请求过多
        new_ind = M2(llm_config, config, ind, population, log_actor)
        return new_ind, "M3"
    except Exception as e:
        remote_log_error(log_actor, f"[Ray-M3] ind {getattr(ind,'id','NA')} failed: {e}")
        remote_log_error(log_actor, traceback.format_exc())
        return None, "M3"

@ray.remote(num_cpus=3, max_retries=0)
def _kt_remote(transfer_strategy, source_nich, target_nich, individual, config, llm_config, log_actor):
    try:
        random.seed(BASE_SEED + os.getpid() + int(time.time() * 1000) % 1000)
        if "client" not in llm_config:
            llm_config = llm_config.copy()
            llm_config["client"] = openai.Client(
                api_key=llm_config["API_KEY"], base_url=llm_config["BASE_URL"],timeout=600.0
            )
        
        sleep_time = random.uniform(0, 10)
        time.sleep(sleep_time)

        source_task_desc=source_nich.task_description
        target_task_desc=target_nich.task_description
        target_metabbo=target_nich.metabbo_algorithm
        KT_prompt=prompts_utils.construct_KT_prompt(transfer_strategy,source_task_desc,target_task_desc,individual)
        
        remote_log_info(log_actor, f"=== KT: Knowledge Transfer Prompt ===\n{KT_prompt}\n====================================")
        new_individual=generate_utils.generate_and_evaluate_offspring(
            KT_prompt,config,"KT",metabbo_algorithm=target_metabbo,llm_config=llm_config,niche_id=target_nich.niche_id,log_actor=log_actor)
        
        if new_individual:
            remote_log_info(log_actor, f"=== KT: Knowledge Transfer Succeeded for target_niche {target_nich.metabbo_algorithm} ===")
            return new_individual, "KT"
        else:
            remote_log_error(log_actor, f"=== KT: Knowledge Transfer Failed for target_niche {target_nich.metabbo_algorithm} ===")
            return None, "KT"
    except Exception as e:
        remote_log_error(log_actor, f"[Ray-KT] failed: {e}")
        remote_log_error(log_actor, traceback.format_exc())
        return None, "KT"

@ray.remote(num_cpus=3, max_retries=0)
def _vanllm_remote(llm_config, config, ind, population, log_actor):
    try:
        random.seed(BASE_SEED + os.getpid() + int(time.time() * 1000) % 1000)
        if "client" not in llm_config:
            llm_config = llm_config.copy()
            llm_config["client"] = openai.Client(
                api_key=llm_config["API_KEY"], base_url=llm_config["BASE_URL"],timeout=600.0
            )
        
        sleep_time = random.uniform(0, 5)
        time.sleep(sleep_time)
        new_ind = vanilla_evolution(llm_config, config, ind, population, log_actor)
        return new_ind, "vanLLM"
    except Exception as e:
        remote_log_error(log_actor, f"[Ray-vanLLM] ind {getattr(ind,'id','NA')} failed: {e}")
        remote_log_error(log_actor, traceback.format_exc())
        return None, "vanLLM"


if __name__ == "__main__":
    def test_import():
        print("Ray utils imported successfully.")
    test_import()