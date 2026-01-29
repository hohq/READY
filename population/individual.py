from loguru import logger
from typing import Dict
import numpy as np  # 在文件顶部导入
import uuid
from utils.log_utils import remote_log_warning

class Individual:
    """
    代表一个单独的个体，包含其思想、代码和适应度。
    """

    def __init__(
        self,
        thought: str = "",
        reward_code: str = "",
        hyperparameters="",
        metabbo_algorithm: str = None,
        problem: str = None,
        debug_info: str = None,
        niche_id: int = None,
        ancestors=None

    ):
        self.id = str(uuid.uuid4()) # 使用完整 UUID
        self.thought = thought
        self.reward_code = reward_code
        # 将适应度初始化为正无穷，表示尚未评估。
        self.fitness = float("inf")
        self.fitness_full=[]
        self.metabbo_algorithm = metabbo_algorithm
        self.problem = problem
        self.niche_id = niche_id  # 用于领域划分的标识符，默认为 None
        self.algorithm_func = None  # 缓存转换后的函数
        self.hyperparameters = {}
        self.train_model_path=None
        self.test_result_path=None
        # 新增：用于存储评估结果的属性
        self.final_best = float("inf")
        self.final_best_solution = None
        self.reward_sequence = []
        self.reward_component_history = []
        self.hyperparameters = hyperparameters
        self.full_cost = {}
        self.ancestors = ancestors if ancestors is not None else []

    def __repr__(self):
        """
        为个体提供一个简洁的字符串表示，方便调试。
        """
        return f"Individual(Fitness: {self.fitness:.4e}, Niche: {self.niche_id}),Metabbo_algo:{self.metabbo_algorithm}"

    def add_to_history(self, parent_ind):
        """在生成子代时调用此方法，继承父代的历史并加上父代本身"""
        new_history = parent_ind.ancestors.copy()
        if parent_ind.fitness is not None: # 确保父代已评估
            record = {
                "code": parent_ind.reward_code,
                "id": parent_ind.id,
                "fitness": parent_ind.fitness,
                "fitness_full": parent_ind.fitness_full,
                "thought": parent_ind.thought
            }
            new_history.append(record)
        
        if len(new_history) > 3:
            new_history = new_history[-3:]
            
        self.ancestors = new_history

    def cal_fitness(self, log_actor=None):
        """
        计算个体的适应度。
        
        采用归一化性能指标 (Normalized Performance Metric):
        Perf = (Y_final - Y_opt) / (Y_initial - Y_opt)
        
        该指标衡量从初始解到最终解的改进程度相对于总改进空间的比例。
        数值越小越好 (0表示达到最优，1表示无改进)。
        
        假设:
        1. full_cost 包含运行轨迹 (history) 以获取 Y_initial。
        2. 目标函数值为 Regret (即 f(x) - f(x*))，因此 Y_opt = 0。
        """
        if not self.full_cost:
            self.fitness = float("inf")
            if log_actor:
                remote_log_warning(log_actor, f"[CalFitness] Individual {self.metabbo_algorithm} (Niche: {self.niche_id}) fitness set to INF. Reason: full_cost is empty.")
            
            self.fitness_full = [] # 清空或初始化
            return

        fitness_list = []
        self.fitness_full = [] 

        for problem, algo_dict in self.full_cost.items():
            problem_perfs = []
            p_star = 0.0
            
            raw_costs_fallback = []

            for _, runs in algo_dict.items():
                if not runs:
                    continue
                
                first_elem = runs[0]
                
                if isinstance(first_elem, (list, np.ndarray)):
                    for run in runs:
                        if len(run) > 0:
                            y_init = run[0]
                            y_final = run[-1]
                            raw_costs_fallback.append(y_final)
                            
                            numerator = y_final - p_star
                            denominator = y_init - p_star
                            
                            
                            perf = numerator / (denominator+1e-20)  # 避免除零
                            
                            problem_perfs.append(perf)
                            
                else:
                    raw_costs_fallback.extend(runs)

            if problem_perfs:
                # 优先使用 Perf
                avg_perf = np.median(problem_perfs)
                fitness_list.append(avg_perf)
                self.fitness_full.append({
                    "problem": problem,
                    "normalized_fitness": avg_perf,
                })
        if fitness_list:
            self.fitness = np.mean(fitness_list)
            self.final_best = self.fitness
        else:
            self.fitness = float("inf")
            if log_actor:
                remote_log_warning(log_actor, f"[CalFitness] Individual {self.metabbo_algorithm} (Niche: {self.niche_id}) fitness set to INF. Reason: fitness_list is empty after processing full_cost. full_cost keys: {list(self.full_cost.keys())}")
