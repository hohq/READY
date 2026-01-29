import random
from loguru import logger
from .individual import Individual  # 修改：从 'individual' 改为 '.individual'


class BasePopulation:
    """
    管理个体集合的基类。
    封装了所有种群和生态位共享的通用功能。
    """

    def __init__(self):
        self.individuals: list[Individual] = []

    def add_individual(self, individual: Individual):
        """向集合中添加一个个体。"""
        self.individuals.append(individual)

    def remove_individual(self, individual: Individual):
        """从集合中移除一个个体。"""
        if individual in self.individuals:
            self.individuals.remove(individual)
        else:
            logger.warning("Individual not found in this population/niche.")

    def get_best_individual(self) -> Individual | None:

        if not self.individuals:
            return None
        return min(self.individuals, key=lambda ind: ind.fitness)

    def get_worst_individual(self) -> Individual | None:
        if not self.individuals:
            return None
        return max(self.individuals, key=lambda ind: ind.fitness)
    
    def sample(self, k: int) -> list[Individual]:
        """
        从集合中随机选择 k 个个体。
        """
        if k > len(self.individuals):
            # 用种群中的个体填充到k个
            return random.sample(self.individuals, len(self.individuals))
        if k == 0 or not self.individuals:
            return []
        return random.sample(self.individuals, k)
    
    def m_sample(self, m: int) -> list[Individual]:
        """
        从集合中选择 m 个父代，采用精英保留和概率选择相结合的策略。
        """
        if m > len(self.individuals):
            # 用种群中的个体填充到m个
            return random.sample(self.individuals, len(self.individuals))
        if m == 0 or not self.individuals:
            return []

        best_individual = self.get_best_individual()
        if m == 1:
            return [best_individual]

        remaining_individuals = [
            ind for ind in self.individuals if ind is not best_individual
        ]

        selected_parents = [best_individual]
        if remaining_individuals:
            selected_parents.extend(random.choices(remaining_individuals, k=m - 1))

        return selected_parents

    def __len__(self):
        return len(self.individuals)
