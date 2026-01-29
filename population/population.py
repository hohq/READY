from sklearn.cluster import KMeans
from loguru import logger
from tqdm import tqdm
import numpy as np # 导入 numpy
import concurrent.futures
import threading
import ray
# from feature import get_feature_vectors
from utils import prompts_utils, generate_utils
from utils.log_utils import remote_log, remote_log_success, remote_log_error, remote_log_info
from .base_population import BasePopulation  # 修改
from .individual import Individual  # 修改
from .nich import Nich_Population  # 修改


class Population(BasePopulation):
    """代表完整的全局种群，负责初始化和生态位构建。"""

    def __init__(
        self, config: dict, client, task_description_list: list[str], task_brief_description_list: list[str]
    ):
        super().__init__()
        # self.client = client
        self.config = config
        self.algs_to_opt=config["algs_to_opt"] # list[str]
        self.nich_nums = len(self.algs_to_opt)
        self.nich_size = config["Niche_size"]
        self.task_description_list = task_description_list
        self.task_brief_description_list=task_brief_description_list
        # self.evalfunction = evalfunction
        # self.metabbo_algorithm = config["metabbo_algorithm"]
        self.problem_description = config["problem_description"]
        self.nich_individual_map: dict[int, list[Individual]] = (
            {}
        )  # 用于存储每个生态位的个体
        self.population_size = self.config["Population_size_N"]
        self.niches: list[Nich_Population] = []
        self.population_list: list[Individual] = []
        self.archive = Archive(archive_size=self.config["archive_size_E"])
        
        # [新增] 初始化知识迁移历史记录列表
        self.kt_historical_info = [] 
        
        with open(
            "/root/autodl-tmp/partMetabbo/src/algorithm/READY/prompts/code_format.md",
            "r",
            encoding="utf-8",
        ) as f:
            self.code_format_prompt = f.read()

    def init_population(self, difference_rate: float,llm_runtime: dict = None,log_actor=None):
        # 这里进行nich的构筑,nich会进行个体的初始化
        logger.info("Initializing population with niches...")
        niche_id = 0
        niches_data = []  # 用于存储每个 niche 的数据
        print(self.algs_to_opt)
        print(len(self.task_description_list))
        print(self.nich_nums)
        remote_log_info(log_actor, f"Number of niches: {self.nich_nums}")
        remote_log_info(log_actor, f"Algorithms to optimize: {self.algs_to_opt}")
        remote_log_info(log_actor, f"Task descriptions len: {len(self.task_description_list)}")
        remote_log_info(log_actor, f"Niche nums: {self.nich_nums}")
        remote_log_info(log_actor, f"Niche size: {self.nich_size}")
        while niche_id < self.nich_nums:
            # print(niche_id,self.nich_nums)
            remote_log_info(log_actor, f"Preparing data for Niche {niche_id+1}/{self.nich_nums}...")
            
            metabbo_algorithm = self.algs_to_opt[niche_id]
            niche_id += 1
            
            niches_data.append({
                "niche_id": niche_id,
                "config": self.config,
                "nich_size": self.nich_size,
                "metabbo_algorithm": metabbo_algorithm,
                "task_description": self.task_description_list[niche_id - 1],
                "task_brief_description": self.task_brief_description_list[niche_id - 1],
                "problem": self.problem_description,
                "train_test_config": self.config,
                "llm_runtime":llm_runtime,
                "log_actor":log_actor,
                "llm_config":llm_runtime,
            })


        @ray.remote(num_cpus=30)
        def _init_niche_remote(data: dict):
            """
            注意：这里不再接收 self，也不再调用 self._init_niche，
            直接在 worker 里 new Nich_Population 并 init_niche。
            这样就不会序列化 Population 对象和它里面的 RLock 了。
            """
            log_actor=data["log_actor"]
            
            from utils.generate_utils import set_llm_config
            llm_rt=data["llm_runtime"]
            if llm_rt:
                from openai import OpenAI
                client = OpenAI(api_key=llm_rt["API_KEY"],base_url=llm_rt.get("BASE_URL", None))
                worker_llm_cfg = {
                    "API_KEY": llm_rt["API_KEY"],
                    "BASE_URL": llm_rt["BASE_URL"],
                    "model": llm_rt["model"],
                    "client": client,
                }
                set_llm_config(worker_llm_cfg)
            nich = Nich_Population(
                niche_id=data["niche_id"],
                config=data["config"],
                task_description=data["task_description"],
                nich_size=data["nich_size"],
                metabbo_algorithm=data["metabbo_algorithm"],
                problem=data["problem"],
                train_test_config=data["train_test_config"],
                
            )
            nich.init_niche(log_actor=log_actor,llm_config=data["llm_runtime"])
            return nich

        print("use ray to init niches, num_niches:", len(niches_data))
        # 注意：这里只传 data，不传 self
        futures = [_init_niche_remote.remote(data) for data in niches_data]
        niches = ray.get(futures)

        for niche in niches:
            self.niches.append(niche)
            self.population_list.extend(niche.individuals)
            logger.success(
                f"Niche {niche.niche_id} initialized with {len(niche.individuals)} individuals."
            )

        for niche in self.niches:
            logger.debug(
                f"Niche {niche.niche_id} has {len(niche.individuals)} individuals."
            )
            logger.debug(f"Niche {niche.metabbo_algorithm} init individuals ")
            i=0
            for individual in niche.individuals:
                logger.debug(i)
                i+=1
                logger.debug(f"individual: {individual.thought}")
                logger.debug(f"individual: {individual.reward_code}")
                logger.debug(f"individual: {individual.fitness}")
                
            

    def _init_niche(self, data):
        """初始化单个 niche 的辅助函数，用于并行处理。"""
        niche_id = data['niche_id']
        metabbo_algorithm = data['metabbo_algorithm']
        task_description = data['task_description']
        problem = data['problem']
        train_test_config = data['train_test_config']
        config= data['config']
        nich = Nich_Population(
            niche_id=niche_id,
            config=config,
            task_description=task_description,
            nich_size=self.nich_size,
            metabbo_algorithm=metabbo_algorithm,
            problem=problem,
            train_test_config=train_test_config,
        )
        nich.init_niche() 

        return nich
    def update_population(self, new_niches: list[Nich_Population]):
        """用新的生态位列表更新种群。"""
        self.niches = new_niches
        # 同时更新平铺的 population_list
        self.population_list = [ind for niche in self.niches for ind in niche.individuals]
        logger.info(" Population niches have been updated.")

    def get_global_best(self) -> Individual | None:
        """从所有生态位中找到全局最优个体。"""
        all_individuals = [ind for niche in self.niches for ind in niche.individuals]
        if not all_individuals:
            return None
        return min(all_individuals, key=lambda ind: ind.fitness)

    def get_niche_by_id(self, niche_id: int) -> Nich_Population | None:
        """根据 ID 获取生态位对象。"""
        for niche in self.niches:
            if niche.niche_id == niche_id:
                return niche
        return None

    def get_individual(self, id):
        """根据ID获取个体。"""
        for niche in self.niches:
            for individual in niche.individuals:
                if individual.id == id:
                    return individual
        logger.warning(f"Individual with ID {id} not found.")
        return None

    def get_niche(self, niche_id: int) -> Nich_Population | None:
        """根据niche_id获取生态位。"""
        for niche in self.niches:
            if niche.niche_id == niche_id:
                return niche
        logger.warning(f"Niche with ID {niche_id} not found.")
        return None

    def get_niche_for_individual(
        self, individual: Individual
    ) -> Nich_Population | None:
        """根据个体的niche_id查找其所在的生态位。"""
        if individual.niche_id is None:
            return None
        return self.get_niche(individual.niche_id)

    def update_archive(self):
        """更新外部存档，确保存储高质量个体。"""
        # todo: 这个archive更新策略是否正确？
        for niche in self.niches:
            for individual in niche.individuals:
                self.archive.add(individual)
        logger.info(f"Archive updated. Current size: {len(self.archive.individuals)}")


class Archive:
    """这是一个按性能排序的外部存档，用于存储高质量的个体。"""

    def __init__(self, archive_size: int):
        self.archive_size = archive_size
        self.summary = []
        self.previous_summary=[]
        self.individuals: list[Individual] = []

    def add(self, individual: Individual):
        """尝试将一个个体添加到存档中。"""
        if individual in self.individuals:
            return

        # 1. 确保列表是有序的（从小到大，[0]最好，[-1]最差）
        self.individuals.sort(key=lambda ind: ind.fitness, reverse=False)

        if len(self.individuals) < self.archive_size:
            self.individuals.append(individual)
        else:
            worst_in_archive = self.individuals[-1]
            # [Fix] 最小化问题：如果新个体的 fitness 小于（优于）最差个体的 fitness
            if individual.fitness < worst_in_archive.fitness:
                self.individuals.pop() # 移除最差的（最后一个）
                self.individuals.append(individual)

        # 再次排序保持有序
        self.individuals.sort(key=lambda ind: ind.fitness, reverse=False)
    def get_previous_summary(self):
        if len(self.previous_summary)==0:
            return "No previous summary available."
        else:
            pre_len=len(self.previous_summary)
            previous_summary_ind=np.random.randint(0,pre_len)
            return self.previous_summary[previous_summary_ind]
    
    def summary_collect(self,summary):
        self.summary.append(summary)

    def update_summary(self):
        self.previous_summary=self.summary.copy()
        self.summary=[]

    def update_archive(self):
        """更新存档，确保其大小不超过archive_size。"""
        # [Fix] 从小到大排序
        self.individuals.sort(key=lambda ind: ind.fitness, reverse=False)
        if len(self.individuals) > self.archive_size:
            self.individuals = self.individuals[: self.archive_size]
        self.update_summary()
        
        
    def get_best_individual(self) -> Individual | None:
        # [Fix] 排序后，第一个就是最小的（最好的）
        return self.individuals[0] if self.individuals else None

    def __repr__(self):
        best_fitness = self.get_best_individual().fitness if self.individuals else "N/A"
        return f"Archive(Size: {len(self.individuals)}/{self.archive_size}, Best Fitness: {best_fitness})"
