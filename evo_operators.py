from population import Individual, Population, Archive,Nich_Population
from utils import prompts_utils, client_utils, generate_utils
import openai
from loguru import logger
from tqdm import tqdm
import random
import numpy as np
import gc
from utils.log_utils import remote_log, remote_log_success, remote_log_error, remote_log_info,remote_log_debug,remote_log_warning
code_format_prompt=prompts_utils.construct_code_format()
def M1(
    llm_config,
    config,
    individual: Individual,
    population: Population,
    log_actor,
):
    """
    (V) Failure Reflection-based Evolution (F-RE):
    专注于个体表现最差的问题（Bad Cases），让 LLM 分析原因并提出改进建议，
    然后基于该建议生成新个体。
    """
    API_KEY = llm_config["API_KEY"]
    BASE_URL = llm_config["BASE_URL"]
    model = llm_config["model"]
    client = llm_config["client"]
    
    nich = population.get_niche_by_id(individual.niche_id)
    remote_log_info(log_actor, f"Applying F-RE to individual {str(individual.metabbo_algorithm)}...")


    if not individual.fitness_full:
        remote_log_warning(log_actor, "F-RE: Individual has no fitness details. Skipping.")
        return individual
    
    sorted_problems = sorted(individual.fitness_full, key=lambda x: (x["normalized_fitness"], random.random()), reverse=True)
    
    top_k_bad = sorted_problems[:3]
    
    if not top_k_bad:
        remote_log_warning(log_actor, "F-RE: No valid bad cases found.")
        return individual

    # 3. 构建 Reviewer Prompt (逻辑已移至 prompts_utils)
    review_prompt = prompts_utils.construct_reviewer_F_prompt(
        individual, 
        nich.task_description, 
        top_k_bad
    )
    
    remote_log_debug(log_actor, f"F-RE Prompt:\n{review_prompt}")

    # 4. 获取 LLM 反思
    try:
        messages = client_utils.get_client_input(review_prompt)
        reflection = client_utils.call_client(
            client, 
            messages, 
            model, 
            log_actor=log_actor, 
            log_context="F-RE_Reflection"
        )
    except Exception as e:
        remote_log_error(log_actor, f"[F-RE] individual reflection failed: {e}")
        return individual

    remote_log_debug(log_actor, f"=== F-RE: LLM Reflection ===\n{reflection}\n========================")

    # 5. 基于反思生成新个体
    re_prompt = prompts_utils.construct_RE_prompt(
        individual, nich.task_description, reflection, code_format_prompt
    )

    # 6. 生成并评估
    new_individual = generate_utils.generate_and_evaluate_offspring(
        re_prompt, 
        config, 
        "F-RE",
        metabbo_algorithm=individual.metabbo_algorithm,
        llm_config=llm_config,
        niche_id=individual.niche_id,
        log_actor=log_actor,
        # baseline_value=nich.baseline_stat # [移除]
    )

    if new_individual:
        new_individual.add_to_history(individual)
        return new_individual
    else:
        remote_log_warning(log_actor, "F-RE: All attempts failed, using original individual as fallback.")
        return individual

def M3(
    # client,
    llm_config,
    config, 
    parent_m, 
    individual: Individual,  
    population: Population,
    log_actor,
) -> tuple[Individual, str]: # 修改返回值，包含 summary
    """
    for ray 
    parrallel SE by individual
    """
    API_KEY = llm_config["API_KEY"]
    BASE_URL = llm_config["BASE_URL"]
    model=llm_config["model"]
    client=openai.OpenAI(api_key=API_KEY, base_url=BASE_URL)
    # client=llm_config["client"]
    llm_config["client"]=client
    remote_log_info(log_actor, f"Applying SE using archive summary...")
    nich= population.get_niche_by_id(individual.niche_id)
    # 步骤 1: 获取LLM的总结
    archive= population.archive
    summary_prompt = prompts_utils.construct_summarizer_prompt(
        archive, nich.task_description
    )
    remote_log_info(log_actor, f"SE_ind Summary Prompt:\n{summary_prompt}")
    
    messages = client_utils.get_client_input(summary_prompt)
    # [修改] 传入 log_actor 和 context
    summary = client_utils.call_client(
        client, 
        messages, 
        model, 
        log_actor=log_actor, 
        log_context="SE_Summary"
    )
    # archive.summary = summary  # 更新存档的总结
    # population.archive.summary_collect(summary)
    remote_log_info(log_actor, f"=== SE: Archive Summary Response ===\n{summary}\n====================================")
    
    # 步骤 2: 构建进化 Prompt
    m_population_list = nich.m_sample(parent_m)
    m_population_prompt = prompts_utils.construct_m_population_prompt(
            m_population_list=m_population_list, task_description=nich.task_description
        )
    se_prompt = prompts_utils.construct_SE_prompt(
            m=len(m_population_list),
            m_population_prompt=m_population_prompt,
            task_description=nich.task_description,
            individual=individual,
            summary=summary,
        )
    remote_log_info(log_actor, f"SE_ind Evolution Prompt:\n{se_prompt}")

        # 步骤 2.2: 调用通用工具函数生成并验证后代
    new_individual = generate_utils.generate_and_evaluate_offspring(
            se_prompt,  config,"SE",metabbo_algorithm=individual.metabbo_algorithm,llm_config=llm_config,niche_id=individual.niche_id ,log_actor=log_actor
            # baseline_value=nich.baseline_stat # [移除]
        )

    if new_individual:
        new_individual.add_to_history(individual)
        new_individual.cal_fitness(log_actor=log_actor)
        return new_individual, summary # 返回个体和生成的总结
    else:
        remote_log_warning(
            log_actor,
            "SE_ind: All attempts failed, using original individual as fallback."
        )
        return individual, None

def C2(
    # client,
    llm_config,
    config,
    individual1: Individual,
    parent_m,
    # k,
    population: Population,
    log_actor,
):
    API_KEY = llm_config["API_KEY"]
    BASE_URL = llm_config["BASE_URL"]
    model=llm_config["model"]
    client=openai.OpenAI(api_key=API_KEY, base_url=BASE_URL)
    # client=llm_config["client"]
    llm_config["client"]=client
    
    nich= population.get_niche_by_id(individual1.niche_id)
    remote_log_info(log_actor, f"Applying CN for niche {nich.metabbo_algorithm} ...")
    k=1
    # 排除当前 niche
    other_niches = [n for n in population.niches if n.niche_id != individual1.niche_id]
    if not other_niches:
        return individual1
    # k_nich = random.sample(other_niches, k)[0]
    len_other_nich=len(other_niches)
    k_nich_inds=np.random.choice(len_other_nich,size=k,replace=False)
    k_nich=other_niches[k_nich_inds[0]]

    k_niche_rep_individual = k_nich.get_representative_individual()

    cn_prompt = prompts_utils.construct_CN_prompt(
            individual1=individual1,
            individual2=k_niche_rep_individual,
            task_description=nich.task_description,
        )
    remote_log_info(log_actor, f"CN_ind Prompt:\n{cn_prompt}")
    new_individual = generate_utils.generate_and_evaluate_offspring(
            cn_prompt, config, "CN",metabbo_algorithm=individual1.metabbo_algorithm,llm_config=llm_config,niche_id=individual1.niche_id,log_actor=log_actor
        
        )
    if new_individual:
        new_individual.add_to_history(individual1)
        return new_individual
    else:
        remote_log_warning(log_actor, f"CN: All attempts failed, using origin as fallback.")
        
        return individual1

def C1(
    # client,
    llm_config,
    config,
    population: Population,
    individual: Individual,
    log_actor,
    ):
    """
    for ray 
    parrallel LGE by individual
    """
    API_KEY = llm_config["API_KEY"]
    BASE_URL = llm_config["BASE_URL"]
    model=llm_config["model"]
    client=openai.OpenAI(api_key=API_KEY, base_url=BASE_URL)
    # client=llm_config["client"]
    llm_config["client"]=client
    
    nich = population.get_niche_by_id(individual.niche_id)
    if nich is None:
        logger.error(f"LGE_ind: Could not find niche for individual {str(individual.metabbo_algorithm)[:8]}. Skipping.")
        return individual  
    global_best =population.get_global_best()
    niche_best = nich.get_representative_individual()
    if not global_best:
        remote_log_warning(log_actor, "LGE_ind: No global best found. Skipping LGE operator.")
        return individual  
    if not niche_best:
        remote_log_warning(log_actor, f"LGE_ind: Niche {nich.niche_id} has no best individual. Using global best twice.")
        niche_best = global_best
    lge_prompt = prompts_utils.construct_LGE_prompt(
        chosen_individual=individual,
        cluster_best_individual=niche_best,
        global_best_individual=global_best,
        task_description=nich.task_description,
    )
    remote_log_info(log_actor, f"LGE_ind Prompt:\n{lge_prompt}")
    new_individual = generate_utils.generate_and_evaluate_offspring(
            lge_prompt, config, "LGE",metabbo_algorithm=individual.metabbo_algorithm,llm_config=llm_config,niche_id=individual.niche_id,log_actor=log_actor
            # baseline_value=nich.baseline_stat # [移除]
        )
    if new_individual:
        new_individual.add_to_history(individual)
        return new_individual
    else:
        remote_log_warning(log_actor, f"LGE_ind: All attempts failed, using original as fallback.")
        return individual


def select(client,nich: Nich_Population,generated_population):
    generated_pop_prompt=prompts_utils.construct_generated_pop_info(nich,generated_population)
    selected_pop,unselected_pop=generate_utils.select_offspring(generated_pop_prompt)

    nich.individual_pop=selected_pop
    return selected_pop, unselected_pop

def M2(
    llm_config,
    config,
    individual: Individual,
    population: Population,
    log_actor,
) -> Individual:
    """
    (V) History-Guided Evolution (HGE):
    基于个体自身的进化历史轨迹（祖先链），识别优化趋势并推断下一步改进。
    """
    API_KEY = llm_config["API_KEY"]
    BASE_URL = llm_config["BASE_URL"]
    model=llm_config["model"]
    client=openai.OpenAI(api_key=API_KEY, base_url=BASE_URL)
    # client=llm_config["client"]
    llm_config["client"]=client
    
    # 1. 检查是否有足够的历史信息
    if not individual.ancestors or len(individual.ancestors) < 1:
        # 如果没有历史，返回原个体
        remote_log_warning(log_actor, f"HGE: No sufficient history for individual {str(individual.metabbo_algorithm)[:8]}. Skipping HGE operator.")
        return individual
    
    nich = population.get_niche_by_id(individual.niche_id)
    remote_log_info(log_actor, f"Applying HGE to individual (History len: {len(individual.ancestors)})...")

    # 2. 格式化历史轨迹字符串
    history_trace_str = ""
    for idx, ancestor in enumerate(individual.ancestors):
        
        history_trace_str += f"--- Generation -{len(individual.ancestors) - idx} ---\n"
        history_trace_str += f"Fitness: {ancestor['fitness']}\n"
        history_trace_str += f"History Fitness Detailed: {ancestor['fitness_full']}\n"
        history_trace_str += f"Thought: {ancestor['thought']}\n"
        history_trace_str += f"Code: {ancestor['code']}\n"

        history_trace_str += "\n"

    # 3. 构建 Prompt
    hge_prompt = prompts_utils.construct_HGE_prompt(
        task_description=nich.task_description,
        history_trace=history_trace_str,
        current_fitness=individual.fitness,
        fitness_detailed=individual.fitness_full,
        current_code=individual.reward_code,
        current_thought=individual.thought,
    )
    remote_log_debug(log_actor, f"HGE_ind Prompt:\n{hge_prompt}")
    new_individual = generate_utils.generate_and_evaluate_offspring(
        hge_prompt, 
        config, 
        "HGE",
        metabbo_algorithm=individual.metabbo_algorithm,
        llm_config=llm_config,
        niche_id=individual.niche_id,
        log_actor=log_actor
    )

    if new_individual:

        new_individual.add_to_history(individual)
        return new_individual
    else:
        remote_log_warning(log_actor, f"HGE: All attempts failed, using original individual as fallback.")
        return individual



def vanilla_evolution(
    llm_config,
    config,
    individual: Individual,
    population: Population,
    log_actor,
) -> Individual:
    """
    Vanilla Evolution (vanLLM):
    Just simple mutation/generation based on current individual.
    """
    API_KEY = llm_config["API_KEY"]
    BASE_URL = llm_config["BASE_URL"]
    model=llm_config["model"]
    client=openai.OpenAI(api_key=API_KEY, base_url=BASE_URL)
    llm_config["client"]=client

    nich = population.get_niche_by_id(individual.niche_id)
    remote_log_info(log_actor, f"Applying vanLLM to individual {str(individual.metabbo_algorithm)[:8]}...")

    vanllm_prompt = prompts_utils.construct_vanllm_prompt(
        task_description=nich.task_description,
        thought=individual.thought,
        code=individual.reward_code
    )
    
    new_individual = generate_utils.generate_and_evaluate_offspring(
        vanllm_prompt,
        config,
        "vanLLM",
        metabbo_algorithm=individual.metabbo_algorithm,
        llm_config=llm_config,
        niche_id=individual.niche_id,
        log_actor=log_actor
    )
    return new_individual
