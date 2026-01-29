import numpy as np
from .base_population import BasePopulation
from .individual import Individual
from utils import prompts_utils, generate_utils
from utils.log_utils import remote_log, remote_log_success, remote_log_error, remote_log_info
from loguru import logger
from tqdm import tqdm
# from feature import get_feature_vectors
from evaluator import Evaluator # 1. 导入 Evaluator

class Nich_Population(BasePopulation):
    """
    代表一个特定的生态位（Niche）。
    它是一个更简单的个体容器，具有一个ID。
    """

    def __init__(
        self,
        niche_id: int,
        config,
        task_description=None,
        task_brief_description=None,
        nich_size=0,
        metabbo_algorithm=None,
        problem=None,
        train_test_config: dict = None, 
        
    ):
        super().__init__()
        self.niche_id = niche_id
        self.task_description = task_description
        self.nich_size = nich_size
        self.individuals: list[Individual] = []
        self.metabbo_algorithm = metabbo_algorithm
        self.problem = problem
        self.collect_fitness_all=[]
        self.config=config
        self.task_brief_description=task_brief_description
        # 2. 根据传入的参数为该生态位创建专属的评估器
        if train_test_config is None:
            train_test_config = {}
        self.baseline_stat_full_cost=None
        self.baseline_stat_fitness_full=None
        self.baseline_fitness=None
    def get_baseline_stat(self,log_actor):
        bs_eva=Evaluator(self.metabbo_algorithm,self.config,log_actor=log_actor)
        bs_stat=bs_eva.get_baseline()
        return bs_stat

    def cal_baseline_fitness(self):
        """
        计算 Baseline 的适应度，逻辑与 Individual.cal_fitness 一致。
        """
        if not self.baseline_stat_full_cost:
            self.baseline_fitness = float("inf")
            self.baseline_stat_fitness_full = []
            return

        fitness_list = []
        self.baseline_stat_fitness_full = []

        # 遍历每个问题
        for problem, algo_dict in self.baseline_stat_full_cost.items():
            problem_perfs = []
            # 假设 Y_opt = 0 (Regret 形式)
            p_star = 0.0
            
            for _, runs in algo_dict.items():
                if not runs:
                    continue
                
                first_elem = runs[0]
                
                # Case 1: 拥有完整轨迹 (List/Array) -> 计算 Perf
                if isinstance(first_elem, (list, np.ndarray)):
                    for run in runs:
                        if len(run) > 0:
                            y_init = run[0]
                            y_final = run[-1]
                            
                            numerator = y_final - p_star
                            denominator = y_init - p_star
                            
                            if abs(denominator) < 1e-9:
                                if abs(numerator) < 1e-9:
                                    perf = 0.0 
                                else:
                                    perf = 1.0 
                            else:
                                perf = numerator / denominator
                            
                            problem_perfs.append(perf)
                # Case 2: 只有最终值 -> 无法计算 Perf
                else:
                    pass

            if problem_perfs:
                avg_perf = np.median(problem_perfs)
                fitness_list.append(avg_perf)
                self.baseline_stat_fitness_full.append({
                    "problem": problem,
                    "normalized_fitness": avg_perf,
                    "metric_type": "normalized_perf"
                })
            
        if fitness_list:
            self.baseline_fitness = np.mean(fitness_list)
        else:
            self.baseline_fitness = float("inf")

    def init_niche(self,log_actor=None,llm_config=None):
        self.baseline_stat_full_cost=self.get_baseline_stat(log_actor)
        self.cal_baseline_fitness()
        remote_log_info(log_actor,f"-------> nich {self.metabbo_algorithm} baseline {self.baseline_fitness}")
        remote_log_info(log_actor,f"-------> nich {self.metabbo_algorithm} baseline stat full {self.baseline_stat_fitness_full}")
        remote_log_info(log_actor,f"-------> nich {self.metabbo_algorithm} baseline end")
        nich_original_reward,nich_original_thought=prompts_utils.get_nich_original_reward_thought(
            self.metabbo_algorithm
        )
        
        original_individual=Individual(thought=nich_original_thought,reward_code=nich_original_reward,metabbo_algorithm=self.metabbo_algorithm,problem=self.problem,niche_id=self.niche_id)
        original_individual.fitness=self.baseline_fitness
        original_individual.fitness_full=self.baseline_stat_fitness_full
        self.add_individual(original_individual)
        remote_log_info(log_actor,f"-------> nich {self.metabbo_algorithm} add original individual with fitness {original_individual.fitness}")
        previous_ideas="No. 1 reward is the original reward for the "+self.metabbo_algorithm+" algorithm.\n"\
+"- its idea is: "+nich_original_thought+"\n"\
+"- its performance on previous tasks is "+str(self.baseline_fitness)+"\n"\
+"**Your proposed reward code should be better than this original one.**\n"
        len_previous_ideas = 1
        max_retries = 2 # 增加重试次数，给予更多生成时间
        max_forced_retries = 10
        forced_retries=0
        while len(self.individuals) < self.nich_size:
            forced_retries = 0
            new_individual = None
            i = len(self.individuals) + 1
            remote_log_info(log_actor, f"Generating individual {i} in niche {self.metabbo_algorithm}...")
            # remote_log_info(log_actor, f"init_prompt")
            tmp_list_ind=[]
            while forced_retries < max_forced_retries:
                log_context = f"nich {self.metabbo_algorithm} individual {i} generation (attempt {forced_retries + 1})"
                initial_prompt = prompts_utils.construct_initial_population_prompt(
                    self.task_description,
                    previous_ideas,
                    difference_rate=95,
                    len_previous_ideas=len_previous_ideas,
                )
                remote_log_info(log_actor, f"initial_prompt: {initial_prompt}")
                new_individual = generate_utils.generate_and_evaluate_offspring(
                    prompt=initial_prompt,
                    config=self.config,
                    log_context=log_context,
                    niche_id=self.niche_id,
                    max_retries=max_retries,
                    metabbo_algorithm=self.metabbo_algorithm,
                    problem=self.problem,
                    llm_config=llm_config,
                    log_actor=log_actor,
                )
                
                if new_individual is not None and new_individual.fitness < self.baseline_fitness:
                    break
                else:
                    tmp_list_ind.append(new_individual)
                forced_retries += 1
                if new_individual:
                    remote_log_info(log_actor,
                        f"Individual {i} fitness {new_individual.fitness} not better than baseline {self.baseline_fitness}. Retrying ({forced_retries}/{max_forced_retries})."
                    )
                else:
                    remote_log_error(log_actor,
                        f"Failed to create a valid individual {i} in niche {self.metabbo_algorithm}. Retrying ({forced_retries}/{max_forced_retries})."
                    )

            if new_individual:
                remote_log_info(log_actor,
                    f"Individual {i} generated with fitness {new_individual.fitness} in niche {self.metabbo_algorithm}."
                )
                self.add_individual(new_individual)
                len_previous_ideas += 1
                previous_ideas = prompts_utils.concatenate_previous_ideas(
                    previous_ideas, new_individual.thought, new_individual.fitness, new_individual.reward_component_history, len_previous_ideas
                )
                remote_log_info(log_actor, f"Using {forced_retries} forced retries to get a valid individual better than baseline.")
            else:
                remote_log_error(log_actor,
                    f"Failed to create a valid individual {i} better than baseline after {max_forced_retries} attempts."
                )
                # 过滤掉 None，确保从有效的尝试中随机抽取
                valid_tmp_list = [ind for ind in tmp_list_ind if ind is not None]
                if valid_tmp_list:
                    random_ind = np.random.choice(valid_tmp_list)
                    self.add_individual(random_ind)
                    remote_log_info(log_actor, f"Added a valid but sub-baseline individual as fallback for slot {i}.")
                else:
                    remote_log_error(log_actor, f"No valid individuals generated at all for slot {i}. Skipping.")
                
                # 去掉 break，继续填充下一个 slot
        self.nich_fitness_collect()
        
        remote_log_success(log_actor,
            f"Niche {self.metabbo_algorithm} initialized with {len(self.individuals)} individuals."
        )

    def nich_fitness_collect(self):
        fitness_co = []
        # Collect all individual fitness values
        for individual in self.individuals:
            fitness_co.append(individual.fitness)
        
        if fitness_co:  # Ensure the list is not empty to avoid division by zero
            min_fitness =min(fitness_co)
        else:
            min_fitness = float('inf')   # Handle the case of an empty population
    # 
        # Store the calculated average fitness
        self.collect_fitness_all.append(min_fitness)
    
    def init_evaluation(self, evalfunction):
        """
        初始化评估函数。
        """
        pass

    def add_individual(self, individual: Individual):
        """向生态位添加个体并设置其niche_id。"""
        super().add_individual(individual)
        individual.niche_id = self.niche_id

    def remove_individual(self, individual: Individual):
        """从生态位移除个体并清除其niche_id。"""
        super().remove_individual(individual)
        individual.niche_id = None

    def __repr__(self):
        return f"Nich_Population(ID: {self.niche_id},Metabbo_algo:{self.metabbo_algorithm}, Size: {len(self)})"
    def get_representative_individual(self) :
        """
        从该生态位中获取代表性个体。
        """
        if not self.individuals:
            return []
        representative_individual = min(self.individuals, key=lambda ind: ind.fitness)
        return representative_individual
    # def selection(self, generated_pop: list[Individual]):
    #     select_prompt=prompts_utils.construct_select_prompt(self,)
    
    # def ranked_based_normalization_selection(
    def get_worst_individual(self):
        return super().get_worst_individual()
    
    
    def selection(
        self, generated_pop: list[Individual]
    ) -> tuple[list[Individual], list[Individual]]:
        """从新种群中选择个体，选择策略可通过 config 配置"""
        
        # 获取配置的选择策略，默认为 mild_prob_ranked
        selection_method = self.config.get("niche_selection_method", "mild_prob_ranked")
        num_to_select = len(self.individuals)

        if selection_method == "greedy":
            selected_individuals = greedy_selection(generated_pop, num_to_select)
        elif selection_method == "roulette":
            selected_individuals = non_replacement_roulette_wheel_selection(generated_pop, num_to_select)
        elif selection_method == "linear_ranked":
            selected_individuals = linear_prob_ranked_selection(generated_pop, num_to_select)
        elif selection_method == "tournament":
            # tournament_size 可以另外配置，这里简单默认 2 或者读参
            selected_individuals = tournament_selection(generated_pop, num_to_select)
        else:
            # mild_prob_ranked or default
            selected_individuals = mild_prob_ranked_selection(generated_pop, num_to_select)

        # 计算未被选择的个体
        unselected_individuals = [
            ind for ind in generated_pop if ind not in selected_individuals
        ]

        return selected_individuals, unselected_individuals
    
    
def linear_prob_ranked_selection(pop_list: list[Individual], num_to_select: int) -> list[Individual]:
    if not pop_list or num_to_select <= 0:
        return []

    valid_pop = [ind for ind in pop_list if np.isfinite(ind.fitness)]
    if len(valid_pop) <= num_to_select:
        return list(valid_pop)

    # 按适应度升序排序（适应度越小越好）
    sorted_pop = sorted(valid_pop, key=lambda ind: ind.fitness)

    # 计算排名概率分布
    n = len(sorted_pop)
    ranks = np.arange(1, n + 1)  # 从1到n的排名
    total_rank = np.sum(ranks)
    probs = (n - ranks + 1) / total_rank  # 适应度越好，概率越大

    # 选择个体
    selected_indices = np.random.choice(
        n, size=num_to_select, replace=False, p=probs
    )
    selected = [sorted_pop[i] for i in selected_indices]

    return selected

def mild_prob_ranked_selection(pop_list: list[Individual], num_to_select: int) -> list[Individual]:
    if not pop_list or num_to_select <= 0:
        return []

    valid_pop = [ind for ind in pop_list if np.isfinite(ind.fitness)]
    if len(valid_pop) <= num_to_select:
        return list(valid_pop)

    # 按适应度升序排序（适应度越小越好）
    sorted_pop = sorted(valid_pop, key=lambda ind: ind.fitness)

    # 计算排名概率分布 (非线性/调和排名)
    n = len(sorted_pop)
    # 使用 1 / (rank + n) 公式，rank 从 0 开始（0是第一名）
    ranks = np.arange(n) 
    weights = 1.0 / (ranks + n)
    probs = weights / np.sum(weights)

    # 选择个体
    selected_indices = np.random.choice(
        n, size=num_to_select, replace=False, p=probs
    )
    selected = [sorted_pop[i] for i in selected_indices]

    return selected

def non_replacement_roulette_wheel_selection(
    pop_list: list[Individual], num_to_select: int
) -> list[Individual]:
    if not pop_list or num_to_select <= 0:
        return []

    valid_pop = [ind for ind in pop_list if np.isfinite(ind.fitness)]
    if len(valid_pop) <= num_to_select:
        return list(valid_pop)

    current_pop = list(valid_pop)
    selected: list[Individual] = []

    for _ in range(num_to_select):
        if not current_pop:
            break

        fitnesses = np.array([ind.fitness for ind in current_pop], dtype=float)

        # logger.debug(f"Current fitnesses: {fitnesses}")
        
        total_fitness = np.sum(fitnesses)
        if not np.isfinite(total_fitness) or total_fitness == 0:
            probs = np.ones(len(current_pop), dtype=float)
        else:
            select_prob = fitnesses / total_fitness
            
            denom = len(current_pop) - 1
            if denom <= 0:
                probs = np.ones(len(current_pop), dtype=float)
            else:
                probs = (1.0 - select_prob) / denom

        probs_sum = np.sum(probs)
        if probs_sum <= 0 or not np.isfinite(probs_sum):
            probs = np.ones(len(current_pop), dtype=float) / len(current_pop)
        else:
            probs = probs / probs_sum

        wheel = np.cumsum(probs)
        r = np.random.random()
        pick_index = int(np.searchsorted(wheel, r, side="left"))
        pick_index = min(pick_index, len(current_pop) - 1)

        selected.append(current_pop.pop(pick_index))

    return selected


def greedy_selection(
    pop_list: list[Individual], num_to_select: int
) -> list[Individual]:
    """
    从种群中贪婪地选择适应度最好的前 num_to_select 个个体，并确保个体不重复。
    """
    if not pop_list or num_to_select <= 0:
        return []
    
    # 过滤掉无效的适应度
    valid_pop = [ind for ind in pop_list if np.isfinite(ind.fitness)]
    
    # 按适应度升序排序（适应度越小越好）
    sorted_pop = sorted(valid_pop, key=lambda ind: ind.fitness)
    
    # 去重：基于 thought 属性确保个体唯一，保留适应度更好的
    unique_individuals = []
    seen_thoughts = set()
    for ind in sorted_pop:
        if ind.thought not in seen_thoughts:
            unique_individuals.append(ind)
            seen_thoughts.add(ind.thought)
    
    return unique_individuals[:num_to_select]


def tournament_selection(
    pop_list: list[Individual], num_to_select: int, tournament_size: int = 2
) -> list[Individual]:
    """
    使用锦标赛选择算法从种群中选择个体。
    """
    if not pop_list or num_to_select <= 0:
        return []
    # 过滤掉无效的适应度
    valid_pop = [ind for ind in pop_list if np.isfinite(ind.fitness)]
    if not valid_pop:
        return []
    selected = []
    for _ in range(num_to_select):
        # 随机选择 tournament_size 个个体进行竞争
        indices = np.random.choice(
            len(valid_pop), 
            size=min(len(valid_pop), tournament_size), 
            replace=False
        )
        participants = [valid_pop[i] for i in indices]
        # 选择其中适应度最好的（适应度越小越好）
        best_ind = min(participants, key=lambda ind: ind.fitness)
        selected.append(best_ind)
        
    return selected