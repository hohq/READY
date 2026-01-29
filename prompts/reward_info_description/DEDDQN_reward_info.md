### The reward_hyperparameters could be used in DEDDQN

reward_hyperparameters = {
    # Information from Optimizer (DEDDQN_Optimizer side)
    "parent_cost": float,            # Cost of current target individual (before selection)
    "trial_cost": float,             # Cost of trial vector (after mutation+crossover)
    "gbest_cost": float,             # Global best cost in current population
    "prebest_cost": float,           # Previous best cost (before current generation)
    "median_cost": float,            # Median cost of current population

    "population": np.ndarray,        # Current population vectors X, shape [NP, dim]
    "costs": np.ndarray,             # Costs of population, shape [NP,]
    "FEs": int,                      # Current function evaluations
    "MaxFEs": int,                   # Maximum function evaluations
    "generation": int,               # Current generation index
    "pointer": int,                  # Index of the individual being updated
    "action": int,                   # Mutation strategy id in {0,1,2,3}
                                     #   0: 'rand/1'
                                     #   1: 'rand/2'
                                     #   2: 'rand-to-best/2'
                                     #   3: 'cur-to-rand/1'
    "problem": object,               # Problem instance (access lb/ub/dim/eval/optimum if needed)

    # Information from Agent (DDQN trainer side)
    "agent_state": np.ndarray,       # State batch sent to agent (parallel envs), as fed to Q-network
    "epsilon": float,                # Epsilon-greedy exploration rate
    "learning_rate": float,          # Optimizer learning rate of the Q-network
    "training_step": int,            # Global training step of DDQN
    "training_progress": float,      # [0,1], normalized progress = training_step / max_learning_step

    # Q statistics for current state batch
    "q_values": np.ndarray,          # Q(s,·), shape [n_env, n_act]
    "greedy_action": np.ndarray,     # argmax_a Q(s,a), shape [n_env,]
    "q_span": np.ndarray,            # max(Q)-min(Q) per env, shape [n_env,]
    "q_entropy": np.ndarray,         # Entropy of softmax(Q/τ), shape [n_env,]
    "softmax_temp": float,           # τ used to compute q_entropy

    # Replay buffer & training meta
    "replay_size": int,              # Current size of replay buffer
    "replay_occupancy": float,       # replay_size / memory_size
    "target_update_interval": int,   # Target network update interval
    "batch_size": int,               # Minibatch size for DDQN

    # Recent reward stats
    "recent_reward_mean": np.ndarray,# Mean of last-K rewards per env, shape [n_env,]
    "recent_reward_max": np.ndarray  # Max of last-K rewards per env, shape [n_env,]
}
