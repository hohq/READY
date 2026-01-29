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

    survival = reward_hyperparameters['survival']
    pointer = reward_hyperparameters['pointer']
    for i in range(len(survival)):
        if i == pointer:
            if survival[i] == 1:
                reward += 1
        else:
            reward += 1/survival[i]
    reward= reward / len(survival)
    return reward, reward_component