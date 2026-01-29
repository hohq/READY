### The reward_hyperparameters could be used in QLPSO
    reward_hyperparameters = {
        # Information from Optimizer (Environment side) 
    
        "f_old": float,              # Fitness value of the individual before the update
        "f_new": float,              # Fitness value of the individual after the update
        "d_old": float,              # Population diversity before the update
        "d_new": float,              # Population diversity after the update
        "fes": int,                  # The current number of function evaluations (FEs)
        "population": np.ndarray,    # The current positions of the entire population (shape: [NP, dim])
        "pbest": np.ndarray,         # The personal best positions of all individuals (shape: [NP, dim])
        "gbest_cost": float,         # The current global best fitness value found
    
        # Information from Agent (Decision side)
    
        "agent_state": np.ndarray,         # The environment state observed by the Agent (shape: [batch_size,])
        "agent_learning_time": int,        # The number of learning steps the Agent has experienced
        "q_values": np.ndarray,            # The Agent's Q-value assessment for all actions in the current state (shape: [batch_size, n_actions])
        "action_probabilities": np.ndarray,# The probability distribution of the Agent for selecting each action (shape: [batch_size, n_actions])
        "last_td_error": np.ndarray,       # The TD error from the previous time step (shape: [batch_size,])
        "gamma": float,                    # The Agent's reward discount factor (e.g., 0.8)
        "learning_rate": float             # The Agent's current learning rate (e.g., 1.0)
    }