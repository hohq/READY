from utils import *
import ray
from ray_utils import _kt_remote

def format_kt_history(history_list):
    if not history_list:
        return "No historical knowledge transfer records available yet."
    
    formatted_str = ""
    recent_history = history_list[-3:]
    for idx, record in enumerate(recent_history):
        formatted_str += (
            f"{idx+1}. [Source: {record['source']} -> Target: {record['target']}] "
            f"Result: {record['result']}. "
            f"Strategy: {record['strategy']}\n"
        )
    return formatted_str

def transfer_direction_decide(s_t_num, llm_config, population, log_actor):
    # s_t_num=source_target 的数量
    source_target_pairs=[]
    if "client" not in llm_config:
        llm_config = llm_config.copy()
        llm_config["client"] = openai.Client(
            api_key=llm_config["API_KEY"], base_url=llm_config["BASE_URL"]
        )    
    client=llm_config["client"]
    model=llm_config["model"]
    
    # [修改] 将 population.kt_historical_info 格式化为字符串
    history_str = format_kt_history(population.kt_historical_info)
    
    # [修改] 传入格式化后的字符串
    direction_prompt = prompts_utils.construct_KT_direction_prompt(
        history_str, 
        population.niches, 
        s_t_num
    )
    remote_log_info(log_actor, f"=== KT: Knowledge Transfer Direction Prompt ===\n{direction_prompt}\n====================================")
    messages = client_utils.get_client_input(direction_prompt)
    
    # [修改] 传入 log_actor 和 context
    transfer_knowledge_res = client_utils.call_client(
        client, 
        messages, 
        model, 
        log_actor=log_actor, 
        log_context="KT_Direction"
    )
    
    remote_log_debug(log_actor,
        f"=== KT: LLM Knowledge Transfer Response ===\n{transfer_knowledge_res}\n===================================="
    )
    parse_source_target=parser.parse_knowledge_transfer(transfer_knowledge_res,s_t_num)
    # parse_source_target 应该是一个列表，包含n个source-target对
    
    def build_taskid_to_niche_map(population):
        mapping = {}
        for idx, nich in enumerate(population.niches):
            task_id = str(nich.metabbo_algorithm)
            mapping[task_id] = {
                "index": idx,
                "niche": nich,
            }
        return mapping
    niche_map=build_taskid_to_niche_map(population)

        
    for item in parse_source_target:
        source=item["source_task_Metabbo_algorithm"]
        target=item["target_task_Metabbo_algorithm"]
        if source not in niche_map and source.replace("-", "") in niche_map:
            source = source.replace("-", "")
    
        if target not in niche_map and target.replace("-", "") in niche_map:
            target = target.replace("-", "")
            
            
        if source not in niche_map:
            remote_log_error(log_actor, f"[KT] Source task '{source}' not found in niches . Skipping.")
            continue
        if target not in niche_map:
            remote_log_error(log_actor, f"[KT] Target task '{target}' not found in niches . Skipping.")
            continue

        rationale=item["rationale"]
        transfer_strategy=item["transfer_strategy_guidance"]
        source_niche=niche_map[source]
        target_niche=niche_map[target]
        
        source_target={
            "source_niche":source_niche,
            "target_niche":target_niche,
            "transfer_strategy":"**WHY**: " + rationale + " **HOW**: "+transfer_strategy
        }
        source_target_pairs.append(source_target)
    remote_log_info(log_actor, f"=== KT: Parsed {len(source_target_pairs)} Source-Target Pairs ===")
    
    return source_target_pairs

# [修改] 增加 population 参数，以便记录历史
def transfer_knowledge_direction(source_target_pairs, log_actor, population,llm_config):
    new_individuals_list = []
    futures = []
    meta_data_list = []
    
    for pair in source_target_pairs:
        remote_log_info(log_actor, f"pair: {pair}")
        source_nich = pair["source_niche"]
        
        target_nich = pair["target_niche"]
        transfer_strategy = pair["transfer_strategy"]
        
        source_algo_name = source_nich['niche'].metabbo_algorithm
        target_algo_name = target_nich['niche'].metabbo_algorithm

        remote_log_info(None, f"=== KT: Transfer from {source_algo_name} to {target_algo_name} using strategy: {transfer_strategy} ===")
        
        individual = source_nich['niche'].get_representative_individual()
        
        future = _kt_remote.remote(
            transfer_strategy,
            source_nich['niche'],
            target_nich['niche'],
            individual,
            source_nich['niche'].config,
            llm_config,
            log_actor
        )
        futures.append(future)
        meta_data_list.append({
            "source_algo_name": source_algo_name,
            "target_algo_name": target_algo_name,
            "transfer_strategy": transfer_strategy,
            "target_nich": target_nich
        })

    # 等待所有结果
    results = ray.get(futures)

    for i, (new_individual, op_name) in enumerate(results):
        meta = meta_data_list[i]
        target_nich = meta["target_nich"]
        source_algo_name = meta["source_algo_name"]
        target_algo_name = meta["target_algo_name"]
        transfer_strategy = meta["transfer_strategy"]

        kt_record = {
            "source": source_algo_name,
            "target": target_algo_name,
            "strategy": transfer_strategy,
            "result": "Failed", 
            "fitness": None
        }

        if new_individual:
            target_best_ind = target_nich['niche'].get_representative_individual()
            target_best_fitness = target_best_ind.fitness if target_best_ind else float('inf')
            target_worst_ind=target_nich['niche'].get_worst_individual()
            target_worst_fitness=target_worst_ind.fitness if target_worst_ind else float('inf')
            kt_record["fitness"] = new_individual.fitness
            
            
            if new_individual.fitness < target_best_fitness:
                kt_record["result"] = "Success (Improved Best)"
            elif new_individual.fitness < target_worst_fitness:
                kt_record["result"] = "Success (Improved Worst)"
            else:
                kt_record["result"] = "Valid Generation (No Improvement)"
        else:
            kt_record["result"] = "Failed (Code Generation Error)"

        # 将记录添加到 population 中
        population.kt_historical_info.append(kt_record)
        
        new_individuals_list.append({"target_niche": target_nich, "new_individual": new_individual})
        
    return new_individuals_list

def transfer_knowledge_ind(transfer_strategy,source_nich,target_nich,individual,config,llm_config,log_actor,):
    source_task_desc=source_nich.task_description
    target_task_desc=target_nich.task_description
    target_metabbo=target_nich.metabbo_algorithm
    KT_prompt=prompts_utils.construct_KT_prompt(transfer_strategy,source_task_desc,target_task_desc,individual)
    if "client" not in llm_config:
        llm_config = llm_config.copy()
        llm_config["client"] = openai.Client(
            api_key=llm_config["API_KEY"], base_url=llm_config["BASE_URL"]
        )
    client=llm_config["client"]
    model=llm_config["model"]
    remote_log_info(log_actor, f"=== KT: Knowledge Transfer Prompt ===\n{KT_prompt}\n====================================")
    new_individual=generate_utils.generate_and_evaluate_offspring(
        KT_prompt,config,"KT",metabbo_algorithm=target_metabbo,llm_config=llm_config,niche_id=target_nich.niche_id,log_actor=log_actor)
    if new_individual:
        remote_log_info(log_actor, f"=== KT: Knowledge Transfer Succeeded for target_niche {target_nich.metabbo_algorithm} ===")
        return new_individual
    else:
        remote_log_error(log_actor, f"=== KT: Knowledge Transfer Failed for target_niche {target_nich.metabbo_algorithm} ===")
        return None


