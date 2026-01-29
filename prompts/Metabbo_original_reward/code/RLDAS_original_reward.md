def reward(reward_hyperparameters: dict)-> tuple:
    """
    Args:
        reward_hyperparameters (dict): A dictionary containing hyperparameters for reward calculation.

    Returns:
        A tuple containing:
        - reward (float): The total reward.
        - reward_component (dict): A dictionary of each individual reward component, where each component key
            maps its own reward_value.
    """
    reward_component = {}
    reward = max((context["last_cost"] - context["current_gbest"]) / context["cost_scale_factor"], 0)
    
    return reward, reward_component