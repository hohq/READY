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
    reward_component={}
    if reward_hyperparameters['gbest_val'] < reward_hyperparameters['pre_gbest']:
        reward = 1
    else:
        reward = -1

    return reward, reward_component