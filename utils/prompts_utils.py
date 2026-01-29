import os
import numpy as np
import re


def get_prompt_template(prompt_name):
    """Retrieves the content of a prompt template from a file.
    This function constructs the path to a markdown file within the 'prompts'
    directory, which is expected to be located one level above the directory
    containing this script. It then reads and returns the content of the file.
    Args:
        prompt_name (str): The name of the prompt template to retrieve. This
            should correspond to a markdown file (without the .md extension)
            in the 'prompts' directory.
    Returns:
        str: The content of the specified prompt template file.
    Raises:
        FileNotFoundError: If the prompt file corresponding to `prompt_name`
            does not exist.
    """

    # Construct the correct path to the 'prompts' directory
    prompts_dir = os.path.join(os.path.dirname(__file__), "..", "prompts")
    file_path = os.path.join(prompts_dir, f"{prompt_name}.md")
    with open(
        file_path,
        "r",
        encoding="utf-8",
    ) as file:
        return file.read()


def get_problem_description(problem_name="Metabbo_function_lite"):
    # 获取 prompts 目录
    prompts_dir = os.path.join(
        os.path.dirname(__file__), "..", "prompts", "problem_description"
    )
    # 拼接文件名
    file_path = os.path.join(prompts_dir, f"{problem_name}.md")
    # 读取文件内容
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def get_problem_description_by_id(problem_id=1):
    # 获取 prompts 目录
    prompts_dir = os.path.join(
        os.path.dirname(__file__), "..", "prompts", "problem_description", "Metabbo_F"
    )
    # 拼接文件名
    file_path = os.path.join(prompts_dir, f"{problem_id}.md")
    # 读取文件内容
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def get_problem_description_by_name_or_id(problem_identifier):
    """
    根据问题名称或 ID 获取问题描述。
    支持 "F1", "f1", "Sphere", "1" 等格式。
    """
    # 1. 尝试提取数字 ID
    match = re.search(r"(\d+)", str(problem_identifier))
    if match:
        prob_id = int(match.group(1))
        # BBOB 问题 ID 范围通常是 1-24
        if 1 <= prob_id <= 24:
            return get_problem_description_indexed(prob_id)
    
    # 2. 如果没有数字或 ID 超出范围，尝试名称匹配 (这里简化处理，假设名称包含在描述文件中)
    # 由于我们没有名称到 ID 的完整映射表，这里如果提取不到 ID，就返回原始名称作为描述
    # 或者您可以建立一个映射表
    
    # 简单的映射表示例 (根据 bbob_numpy.py)
    name_map = {
        "Sphere": 1, "Ellipsoidal": 2, "Rastrigin": 3, "Buche_Rastrigin": 4, "Linear_Slope": 5,
        "Attractive_Sector": 6, "Step_Ellipsoidal": 7, "Rosenbrock_original": 8, "Rosenbrock_rotated": 9,
        "Ellipsoidal_high_cond": 10, "Discus": 11, "Bent_Cigar": 12, "Sharp_Ridge": 13, "Different_Powers": 14,
        "Rastrigin_F15": 15, "Weierstrass": 16, "Schaffers": 17, "Schaffers_high_cond": 18,
        "Composite_Grie_rosen": 19, "Schwefel": 20, "Gallagher_101Peaks": 21, "Gallagher_21Peaks": 22,
        "Katsuura": 23, "Lunacek_bi_Rastrigin": 24
    }
    
    for name, pid in name_map.items():
        if name.lower() in str(problem_identifier).lower():
            return get_problem_description_indexed(pid)

    return f"Description for problem {problem_identifier} not found."

def concentrate_problem_descriptions(problem_ids):
    # todo: 参数化
    descriptions = []
    for pid in problem_ids:
        desc = get_problem_description_indexed(pid)
        descriptions.append(desc)
    return "\n".join(descriptions)


def get_algorithms_reward_info_description(algorithms="RLDEAFL"):
    # 获取 prompts 目录
    prompts_dir = os.path.join(
        os.path.dirname(__file__), "..", "prompts", "reward_info_description"
    )
    # 拼接文件名
    file_path = os.path.join(prompts_dir, f"{algorithms}_reward_info.md")
    # 读取文件内容
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def get_metabbo_algorithm_description(algorithm_name="RLDEAFL"):
    # 获取 prompts 目录
    prompts_dir = os.path.join(
        os.path.dirname(__file__), "..", "prompts", "Metabbo_alg_description"
    )
    # 拼接文件名
    file_path = os.path.join(prompts_dir, f"{algorithm_name}.md")
    # 读取文件内容
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

def get_nich_original_reward_thought(algorithm_name):
    # 获取 prompts 目录
    prompts_dir = os.path.join(
        os.path.dirname(__file__), "..", "prompts", "Metabbo_original_reward"
    )
    
    # 读取 reward code
    code_path = os.path.join(prompts_dir, "code", f"{algorithm_name}_original_reward.md")
    with open(code_path, "r", encoding="utf-8") as f:
        reward_code = f.read()
        
    # 读取 thought
    thought_path = os.path.join(prompts_dir, "thought", f"{algorithm_name}.md")
    with open(thought_path, "r", encoding="utf-8") as f:
        thought = f.read()
        
    return reward_code, thought


initial_prompt_template_P1 = get_prompt_template("initial_population_p1")
code_format_template = get_prompt_template("code_format")
summarizer_prompt_template_p1 = get_prompt_template("summarizer_P1")

summarizer_prompt_template_p2 = get_prompt_template("summarizer_P2")
review_prompt_template = get_prompt_template("reviewer")
output_format_template = get_prompt_template("output_format")
RE_prompt_template = get_prompt_template("RE")
mutation_prompt_template = get_prompt_template("mutation")
C2_prompt_template = get_prompt_template("C2")
M3_prompt_template = get_prompt_template("M3")
C1_prompt_template = get_prompt_template("C1")
M2_prompt_template = get_prompt_template("M2")
fix_output_format_template = get_prompt_template("fix_output_format")
task_description_template = get_prompt_template("task_description")
task_brief_description_template = get_prompt_template("task_brief_description")
select_prompt_template = get_prompt_template("select")
KT_direction_prompt_template = get_prompt_template("direction_kt")
KT_prompt_template=get_prompt_template("knowledge_transfer")
reviewer_F_prompt_template = get_prompt_template("reviewer_F")  # 新增
vanllm_prompt_template = get_prompt_template("vanllm") # 新增 ablation experiment prompt
Metabbo_problem_description_list=[]
for pid in range(1,25):
    desc=get_problem_description_by_id(pid)
    Metabbo_problem_description_list.append(desc)

def get_problem_description_indexed(problem_id):
    return Metabbo_problem_description_list[problem_id - 1]
    
    
def construct_code_format(
    Function_Name="solve",
    # 修改：输入现在是单个 solution，而不是 population
    In_Variables=" initial_solution, individual_upper, individual_lower, objective_function ",
    Output_Nums="1",
    Out_Variables=" best_solution ",
):
    # 修改：明确告知输入是一个向量
    # input_description = "The 'initial_solution' is a 1D numpy array representing a single starting point for the optimization."

    # 新增：添加一条至关重要的行为准则，防止类型混淆
    # behavior_instruction = "CRITICAL: The variable holding the solution vector (e.g., 'current_solution' or 'x') MUST remain a numpy array throughout the function. Do NOT reassign it to a scalar value like the output of the objective_function."

    # 从模板构造基本格式
    base_prompt = code_format_template.format(
        Function_Name=Function_Name,
        Input_Nums="4",  # 参数数量不变
        In_Variables=In_Variables,
        Output_Nums=Output_Nums,
        Out_Variables=Out_Variables,
    )
    # 返回组合后的提示
    return f"{base_prompt}\n"

def construct_task_brief_description(algorithm_description):
    task_brief_description = task_brief_description_template.format(
        Metabbo_algorithm_description=algorithm_description,
    )
    return task_brief_description
    
    
def construct_task_description(
    # problem_description,
    algorithm_description,
    algs_reward_info_description,
    problem_reward_info_description,
):

    task_description = task_description_template.format(
        # problem_description=problem_description,
        Metabbo_algorithm_description=algorithm_description,
        algs_reward_info_description=algs_reward_info_description,
        problem_reward_info_description=problem_reward_info_description,
    )
    # 返回构造好的任务描述

    return task_description


def construct_initial_population_prompt(
    task_description,
    previous_ideas,
    difference_rate,
    len_previous_ideas=0
):
    previous_ideas_num = len_previous_ideas
    final_prompt = ""

    initial_prompt_P1 = initial_prompt_template_P1.format(
        Task_description=task_description,
        reinforcement_learning_rewards_nums=previous_ideas_num,
    )
    difference_rate_prompt = f"Please create a new reward that differs from the existing reward by at least {difference_rate} %"
    better_prompt = "The new reward should perform better than **the existing rewards** on the given task.(if not, try your best to make it better than **the original reward**)"
    additional_prompt = "You can understand the inputs and outputs based on the current reward's code."
    code_format_prompt = construct_code_format()
    final_prompt = (
        initial_prompt_P1
        # + task_code
        + previous_ideas
        + difference_rate_prompt
        + code_format_prompt
        + better_prompt
        + additional_prompt
        + output_format_template
    )
    return final_prompt


def concatenate_previous_ideas(
    previous_ideas,
    new_thought,
    previous_reward_performance,
    previous_reward_component_performance,
    len_previous_ideas=0,
):
    """Formats a new thought with a sequential number based on a list of previous ideas.
    This function takes a list of previous ideas and a new thought string. It
    constructs a formatted string for the new thought, prefixing it with a number
    that sequentially follows the count of previous ideas. For example, if there
    are 3 previous ideas, the new thought will be numbered as "No. 4".
    Note: This function does not concatenate the content of the `previous_ideas` list.
    It only uses the length of the list to number the `new_thought`.
    Args:
        previous_ideas (list): A list of prior ideas. If this list is empty,
            the function returns a specific message.
        new_thought (str): The new idea string to be formatted.
    Returns:
        str: A formatted string for the new thought, or "No previous ideas provided."
             if the `previous_ideas` list is empty. If `new_thought` is empty or None,
             an empty string is returned (unless `previous_ideas` is also empty).
    """

    if not previous_ideas:
        return "No previous ideas provided."

    concatenated_ideas = previous_ideas

    if new_thought:
        concatenated_ideas += f"""
## No. {len_previous_ideas} reward:
- its idea is: "{new_thought}" and its performance on previous tasks is {previous_reward_performance}
    """

    return concatenated_ideas.strip()

def format_sequence(seq, limit=100):
    """
    辅助函数：将长序列格式化为紧凑的字符串。
    如果序列过长，只保留开头 5 个和最后 limit 个。
    """
    if seq is None or len(seq) == 0:
        return "[]"
    
    # 确保是列表且元素是原生类型（处理 numpy）
    if isinstance(seq, np.ndarray):
        seq = seq.tolist()
    
    # 如果长度在可接受范围内，直接返回
    if len(seq) <= limit:
        return str([round(x, 4) if isinstance(x, (float, np.floating)) else x for x in seq])
    
    # 否则进行截断：保留前3个，中间省略，保留后Limit个
    head = seq[:3]
    tail = seq[-limit:]
    
    # 格式化数字，保留4位小数节省 Token
    head_str = ", ".join([f"{x:.4f}" if isinstance(x, (float, np.floating)) else str(x) for x in head])
    tail_str = ", ".join([f"{x:.4f}" if isinstance(x, (float, np.floating)) else str(x) for x in tail])
    
    return f"[{head_str}, ... ({len(seq)-3-limit} steps omitted) ..., {tail_str}]"

def format_dict_history(hist_dict, limit=100):
    """
    辅助函数：格式化字典历史，使其紧凑且易读。
    """
    if not hist_dict:
        return "{}"
    
    lines = []
    for key, val_list in hist_dict.items():
        formatted_list = format_sequence(val_list, limit)
        lines.append(f"  - {key}: {formatted_list}")
    return "\n".join(lines)
def construct_review_prompt(individual, task_description):
    """Constructs a review prompt by formatting a template.
    This function populates a predefined `review_prompt_template` with the
    thought process and code from an individual's solution, along with the
    original task description.
    Args:
        individual: An object representing a solution, which must have 'thought'
            and 'code' attributes.
        task_description (str): The description of the task that the
            individual's code is intended to solve.
    Returns:
        str: A formatted string that serves as a prompt for reviewing the
             individual's solution.
    """
    reward_hist_str = format_sequence(individual.reward_sequence, limit=100)
    
    # 2. 格式化 Component History (Dict)
    # 同样截断，避免某个 component 刷屏
    comp_hist_str = format_dict_history(individual.reward_component_history, limit=100)
    review_prompt = review_prompt_template.format(
        Thought=individual.thought,
        Code=individual.reward_code,
        Reward_history=reward_hist_str,
        Reward_component_history=comp_hist_str,
        Task_Description=task_description,
    )
    return review_prompt


def construct_summarizer_prompt(archive, task_description):
    # todo:previous_summary 怎么存
    # ok: 存在archive里
    reinforcement_learning_reward_nums = len(archive.individuals)
    population_prompt = ""
    for index, individual in enumerate(archive.individuals):
        if not individual.thought:
            individual.thought = "No thoughts provided."
        if not individual.reward_code:
            individual.reward_code = "No code provided."
        population_prompt += f"""
            Reward No. {index}'s thought is:
        "{individual.thought}"
          """

    summarizer_p1 = summarizer_prompt_template_p1.format(
        Task_Description=task_description,
        # Previous_Summary=previous_summary,
        reinforcement_learning_reward_nums=reinforcement_learning_reward_nums,
    )
    population_prompt = population_prompt.strip()

    summarizer_p2 = summarizer_prompt_template_p2

    final_summarizer_prompt = summarizer_p1 + population_prompt + summarizer_p2
    return final_summarizer_prompt


def construct_FRE_prompt(individual, task_description, reflection, code_format_prompt):
    final_prompt = ""
    RE_prompt = RE_prompt_template.format(
        Thoughts=individual.thought,
        Code=individual.reward_code,
        Task_description=task_description,
        Reflection=reflection,
    )
    final_prompt = RE_prompt + code_format_prompt + output_format_template

    return final_prompt


def construct_mutation_prompt(individual, task_description, code_format_prompt):
    mutation_prompt = mutation_prompt_template.format(
        Thought=individual.thought,
        Code=individual.reward_code,
        Task_description=task_description,
    )
    final_prompt = mutation_prompt + code_format_prompt + output_format_template

    return final_prompt


def construct_C2_prompt(individual1, individual2, task_description):
    """
    Construct a prompt for the C2 task.
    """
    reinforcement_learning_reward_nums = 2
    final_prompt = ""

    initial_prompt = C2_prompt_template.format(
        Task_description=task_description,
        reinforcement_learning_reward_nums=reinforcement_learning_reward_nums,
    )
    population_prompt = ""

    if not individual1.thought:
        individual1.thought = "No thoughts provided."
    if not individual1.reward_code:
        individual1.reward_code = "No code provided."
    if not individual2.thought:
        individual2.thought = "No thoughts provided."
    if not individual2.reward_code:
        individual2.reward_code = "No code provided."

    population_prompt += f"""The No. 1 Reward and the corresponding code are:
        {individual1.thought}
        {individual1.reward_code}
        The No. 2 Reward and the corresponding code are:
        {individual2.thought}
        {individual2.reward_code}
    """

    addition_prompt = "Please take Reward No. 1 as the main framework and try to incorporate the characteristics of the other rewards into it to create a better reward."
    final_prompt = (
        initial_prompt
        + population_prompt
        + addition_prompt
        + code_format_template
        + output_format_template
    )

    return final_prompt


def construct_m_population_prompt(m_population_list, task_description):
    """
    Construct a prompt for the M3 task.
    """
    reinforcement_learning_reward_nums = len(m_population_list)
    final_prompt = ""

    population_prompt = ""
    for index, list_individual in enumerate(m_population_list):
        if not list_individual.thought:
            list_individual.thought = "No thoughts provided."
        if not list_individual.reward_code:
            list_individual.reward_code = "No code provided."
        population_prompt += f"""The No. {index + 1} Reward and the corresponding code are:
        {list_individual.thought}
        {list_individual.reward_code}
          """
    return population_prompt.strip()


# def construct_m_population_prompt(m_population_list, task_description):
#     """
#     Construct a prompt for the M3 task.
#     """
#     reinforcement_learning_reward_nums = len(m_population_list)
#     final_prompt = ""

#     population_prompt = ""
#     for index, list_individual in enumerate(m_population_list):
#         if not list_individual.thought:
#             list_individual.thought = "No thoughts provided."
#         if not list_individual.reward_code:
#             list_individual.reward_code = "No code provided."
#         population_prompt += f"""
# The No. {index + 1} algorithm is:{list_individual.thought}\n
#           """
#     return population_prompt.strip()


def construct_M3_prompt(m, m_population_prompt, task_description, individual, summary):
    """
    Construct a prompt for the M3 task.
    """
    final_prompt = ""

    initial_prompt = M3_prompt_template.format(
        Task=task_description,
        reinforcement_learning_reward_nums=m,
    )
    population_prompt = m_population_prompt

    summary_prompt = f"""The summary of the archive is: {summary}"""
    addition_prompt = f"""Please analyze the summary and then modify the following reward to create a more promising reward. The thoughts and code for the reward to be modified are as follows:
    {individual.thought}
    {individual.reward_code}
    """

    final_prompt = (
        initial_prompt
        + population_prompt
        + summary_prompt
        + addition_prompt
        + code_format_template
        + output_format_template
    )

    return final_prompt


def construct_C1_prompt(
    chosen_individual, global_best_individual, cluster_best_individual, task_description
):
    C1_prompt = C1_prompt_template.format(
        Task_description=task_description,
        cluster_best_reinforcement_learning_reward_thought=cluster_best_individual.thought,
        cluster_best_reinforcement_learning_reward_code=cluster_best_individual.reward_code,
        global_best_reinforcement_learning_reward_thought=global_best_individual.thought,
        global_best_reinforcement_learning_reward_code=global_best_individual.reward_code,
        chosen_reinforcement_learning_reward_thought=chosen_individual.thought,
        chosen_reinforcement_learning_reward_code=chosen_individual.reward_code,
    )
    final_prompt = C1_prompt + code_format_template + output_format_template
    return final_prompt


def construct_fix_prompt(code, thought, hyperparameters_dict, error_message):
    """
    构建用于修复代码的提示。
    """

    user_prompt = f"Please analyze and fix the following code:\n```code\n{code}\n```"
    user_prompt += f"\nThought: {thought}"
    # user_prompt += f"\nHyperParameters: {hyperparameters_dict}"
    user_prompt += f"\n**!!!Error message!!!**: {error_message}"

    user_prompt += f"""
First, describe your concept for the new reward and its main steps in as few words as possible while ensuring clarity.The description of the reward is the thought of the code.
Next, provide the corrected code in the specified format.
Do not include any comments in the code.
**All package imports (e.g., `import numpy as np`) MUST be declared inside the function scope.**
"""

    user_prompt += fix_output_format_template

    return f"{user_prompt}"



def construct_KT_direction_prompt(kt_historical_info,niches,N_direction):
    def niches_info_prompt(niches):
        niches_info = ""
        for index, nich in enumerate(niches):
            niches_info += f"""The {nich.metabbo_algorithm} niche's task description is:
            {nich.task_description}
              """
            for ind_index, individual in enumerate(nich.individuals):
                if not individual.thought:
                    individual.thought = "No thoughts provided."
                if not individual.reward_code:
                    individual.reward_code = "No code provided."
                niches_info += f"""The No. {ind_index + 1} Reward thought in this niche tasks is:
        {individual.thought}
        """
        return niches_info.strip()
    niches_prompt = niches_info_prompt(niches)
    KT_direction_prompt = KT_direction_prompt_template.format(
        kt_historical_info=kt_historical_info,
        tasks_descriptions=niches_prompt,
        N_direction=N_direction,
    )
    final_prompt = KT_direction_prompt
    
    return final_prompt


def construct_KT_prompt(transfer_strategy,source_task_des,target_task_des,source_individual):
    KT_prompt = KT_prompt_template.format(
        transfer_strategy_guidance=transfer_strategy,
        source_task_description=source_task_des,
        target_task_description=target_task_des,
        source_individual_thought=source_individual.thought,
        source_individual_code=source_individual.reward_code,
        
    )
    final_prompt = KT_prompt + code_format_template + output_format_template

    return final_prompt

def construct_M2_prompt(task_description, history_trace, current_fitness,fitness_detailed, current_code, current_thought):

    
    M2_prompt = M2_prompt_template.format(
        Task=task_description,
        History_Trace=history_trace,
        Current_Fitness=current_fitness,
        Fitness_Detailed=fitness_detailed,
        Current_Code=current_code,
        Current_Thought=current_thought,
    )
    final_prompt = M2_prompt + code_format_template + output_format_template   
    return final_prompt

# 新增构造函数
def construct_reviewer_F_prompt(individual, task_description, top_k_bad_cases):
    """
    Constructs the reviewer prompt for F-RE.
    Args:
        individual: The individual object.
        task_description: Description of the task.
        top_k_bad_cases: List of dicts, e.g. [{'problem': 'F1', 'normalized_fitness': 1.5}, ...]
    """
    bad_case_characteristics = ""
    bad_case_performance = ""
    
    for i, item in enumerate(top_k_bad_cases):
        prob_name = item["problem"] # e.g. "F1" or "Sphere"
        fit = item["normalized_fitness"]
        
        # Get problem description
        prob_desc = get_problem_description_by_name_or_id(prob_name)
        
        bad_case_characteristics += f"**Bad Case {i+1}: {prob_name}**\n{prob_desc}\n\n"
        bad_case_performance += f"**Bad Case {i+1}: {prob_name}**\nNormalized Cost Ratio (Fitness): {fit:.4f} (Lower is better)\n\n"
    
    final_prompt=reviewer_F_prompt_template.format(
        Task_description=task_description,
        Thought=individual.thought,
        Code=individual.reward_code,
        Bad_Case_Characteristics=bad_case_characteristics,
        Bad_Case_Performance=bad_case_performance,
    )
    return final_prompt

def construct_vanllm_prompt(task_description, thought, code):
    vanllm_prompt = vanllm_prompt_template.format(
        Task_description=task_description,
        Thought=thought,
        Code=code
    )
    final_prompt = vanllm_prompt + code_format_template + output_format_template
    return final_prompt
