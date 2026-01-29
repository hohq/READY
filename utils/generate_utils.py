# llm fix code

import logging
import sys
import openai
from utils import parser
from loguru import logger
from utils import client_utils, prompts_utils
from evaluator import Evaluator
import numpy as np
from utils.log_utils import remote_log, remote_log_success, remote_log_error, remote_log_info,remote_log_debug,remote_log_warning
_LLM_CONFIG = None

def set_llm_config(llm_config: dict,log_actor=None):
    """
    设置全局 LLM 配置，避免在每次生成时重复传递。
    llm_config 需包含: {'client': openai.Client 或 OpenAI, 'model': str}
    """
    global _LLM_CONFIG
    required_keys = {"client", "model"}
    if not llm_config or not required_keys.issubset(llm_config.keys()):
        raise ValueError(f"llm_config must include keys: {required_keys}")
    _LLM_CONFIG = llm_config
    remote_log_info(log_actor, f"Global LLM config set. Model={_LLM_CONFIG['model']}")

def get_llm_config():
    if _LLM_CONFIG is None:
        raise RuntimeError("Global LLM config not set. Call set_llm_config() first.")
    return _LLM_CONFIG

def generate_from_prompt(
    user_prompt: str,
    system_prompt=None,
    max_retries=3,
    log_context=None,
    llm_config=None,
    log_actor=None
) -> tuple[str | None, str | None]:
    """
    通用生成函数。优先使用传入 llm_config；否则回退到全局 _LLM_CONFIG。
    """
    # if llm_config is None:
        # llm_config = get_llm_config()
    model = llm_config["model"]
    
    API_KEY = llm_config.get("API_KEY", None)
    BASE_URL = llm_config.get("BASE_URL", None)
        
    # client = llm_config["client"]
    if "client" in llm_config:
        client = llm_config["client"]
    else:
        # if client is None:
        client=openai.OpenAI(api_key=API_KEY, base_url=BASE_URL)
    if client is None:
        client=openai.OpenAI(api_key=API_KEY, base_url=BASE_URL)

    for attempt in range(max_retries):
        remote_log_info(log_actor, f"[Gen] {log_context} Attempt {attempt+1}/{max_retries}")
        messages = client_utils.get_client_input(user_prompt, system_prompt)
        
        # [修改] 传入 log_actor 和 log_context
        response = client_utils.call_client(
            client, 
            messages, 
            model, 
            log_actor=log_actor, 
            log_context=log_context
        )
        
        remote_log_debug(log_actor, f"[Resp] {log_context} Attempt {attempt+1}: {response}")
        thought = parser.parse_thought(response)
        code = parser.parse_code(response)

        # [Fix] 增加对 code 内容的校验，防止 parser 返回错误信息字符串
        if code and "Parsing failed" in code:
            code = None
        if thought and "Parsing failed" in thought:
            thought = None
        
        if thought and code:
            remote_log_debug(log_actor, f"[Parse OK] {log_context}")
            remote_log_debug(log_actor, f"[Thought] {thought[:60]}...")
            remote_log_debug(log_actor, f"[Code] {code[:60]}...")
            return thought, code
        remote_log_debug(log_actor, f"[Parse Fail] {log_context} attempt {attempt+1}")
    
    remote_log_error(log_actor, f"[Fail] {log_context} exhausted retries.")
    return None, None

def evaluate_and_fix_individual(
    eval_function: callable, individual, max_retries: int, individual_index: int,llm_config,log_actor=None
) -> bool:
    """
    评估一个个体，并在评估失败时尝试修复它。
    """
    for fix_try in range(max_retries):
        # error_msg_for_fix = "Evaluation failed without a specific exception."
        try:
            reward_sequence, reward_component_history, full_cost = eval_function(individual)
            
            # [Fix] 检查评估器是否返回了失败信号 (Evaluator 出错时通常返回 -inf 和空列表)
            # 如果 full_cost 为空且 reward_sequence 为 -inf，说明 Evaluator 内部捕获了异常
            if not full_cost and (reward_sequence == float("-inf") or reward_sequence == -float("inf")):
                # 获取之前的 debug_info (Evaluator 应该已经把 traceback 写入 individual.debug_info)
                error_detail = individual.debug_info if individual.debug_info else "Evaluator returned failure signal."
                raise RuntimeError(f"Evaluation failed internally: {error_detail}")

            # remote_log_debug(log_actor, f"Individual {individual_index} evaluation returned reward_sequence: {len(reward_sequence)}, reward_component_history: {reward_component_history.keys()}, full_cost: {full_cost}")
            # final_best = fitness  # 假设评估函数返回的 fitness 即为 final_best
            # 步骤 2: 检查评估是否成功
            # if final_best is not None and np.isfinite(final_best):
            #     # 步骤 3: 将评估结果赋给个体
            individual.reward_sequence = reward_sequence
            individual.reward_component_history = reward_component_history
            individual.full_cost = full_cost
            
            #     remote_log_success(
            #         log_actor,
            #         f"Individual {individual_index} evaluation successful with fitness {individual.fitness:.4e} on attempt {fix_try + 1}."
            #     )
            return True
            # else:
            #     error_msg_for_fix="Evaluation returned None or non-finite fitness."
            #     remote_log_warning(log_actor, f"Individual {individual_index} evaluation returned None or non-finite fitness on attempt {fix_try + 1}.")
            # return True
        except Exception as e:
            error_msg_for_fix = str(e)+str(individual.debug_info) if  individual.debug_info else str(e)
            individual.debug_info = error_msg_for_fix
            remote_log_warning(
                log_actor,
                f"Individual {individual_index} evaluation failed with exception on attempt {fix_try + 1}: {e}. Trying to fix..."
            )

        if fix_try >= max_retries - 1:
            break # 如果达到最大尝试次数，则退出循环

        # 步骤 4: 如果评估失败，尝试修复
        log_context = f"FIX_IND"
        fix_prompt = prompts_utils.construct_fix_prompt(
            individual.reward_code, individual.thought, individual.hyperparameters, error_msg_for_fix
        )
        sys_prompt = "You are a helpful assistant that fixes code errors. You will be given a python reward function, its thought, and an error message. Your task is to fix the code while maintaining its thought and return the corrected version in the specified format."
        remote_log_info(log_actor, f"Individual {individual.metabbo_algorithm} attempting fix attempt {fix_try + 1}.")
        remote_log_debug(log_actor, f"Fix Prompt:\n{fix_prompt}")
        fixed_thought, fixed_code = generate_from_prompt(
            user_prompt=fix_prompt,
            system_prompt=sys_prompt,
            log_context=log_context,
            llm_config=llm_config,
            max_retries=1,
            log_actor=log_actor
        )

        if fixed_code:
            individual.reward_code = fixed_code
            if fixed_thought:
                individual.thought = fixed_thought
            # 修复后，需要重新设置 reward 函数
            # 获取 Evaluator 实例
        else:
            
            remote_log_error(
                log_actor,
                "Failed to get a valid fix from LLM. Retrying with original broken code."
            )
        error_msg_for_fix=None  # 重置错误消息以避免重复记录
    remote_log_error(log_actor, f"Individual {individual_index} failed all evaluation and fix attempts.")
    return False

def generate_and_evaluate_offspring(
    prompt: str,
    # evalfunction: callable,
    config,
    log_context: str,
    max_retries: int = 2,
    metabbo_algorithm=None,
    problem=None,
    llm_config=None,
    niche_id=None,
    log_actor=None,
    # baseline_value=None # [移除] 不再需要
):
    """
    高级辅助：生成 + 评估 + 修复。可选传 llm_config，否则用全局。
    """
    
    from population.individual import Individual
    

    max_regenerate_attempts = 3
    
    for regen_attempt in range(max_regenerate_attempts):
        if regen_attempt > 0:
            remote_log_info(log_actor, f"{log_context}: Fix failed, attempting to RE-GENERATE from scratch (Attempt {regen_attempt+1}/{max_regenerate_attempts})...")

        thought, code = generate_from_prompt(
            prompt,
            max_retries=max_retries,
            log_context=log_context,
            llm_config=llm_config,
            log_actor=log_actor
        )
        
        if not thought or not code:
            remote_log_error(log_actor, f"{log_context}: generation failed.")
            # 如果生成都失败了，重试也没意义，直接 continue 或 return
            continue 
            
        niche_id = niche_id if niche_id else None
        
        new_individual = Individual(
            thought=thought,
            reward_code=code,
            metabbo_algorithm=metabbo_algorithm,
            problem=problem,
            niche_id=niche_id,    
        )
        
        evaluator=Evaluator(metabbo_algorithm,config,log_actor=log_actor)
        
        evalfunction = evaluator.evaluate
        
        # 内部尝试修复 max_retries 次
        is_successful = evaluate_and_fix_individual(
            evalfunction, new_individual, 1, f"{log_context} offspring",llm_config,log_actor=log_actor
        )

        if is_successful:
            # [修改] 不再传入 baseline_value
            new_individual.cal_fitness(log_actor=log_actor)
        
            remote_log_success(log_actor, 
f"""
New {new_individual.metabbo_algorithm} individual thought
{new_individual.thought}
New individual code
{new_individual.reward_code}

-----------> Fitness {new_individual.fitness:.4e}
"""
    )
            return new_individual
    
    # 如果所有重试生成都失败了
    remote_log_error(log_actor, f"{log_context}: offspring invalid after {max_regenerate_attempts} regeneration attempts.")
    return None
