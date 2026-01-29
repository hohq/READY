### The reward_hyperparameters could be used in DEDQN

reward_hyperparameters = {
    # From Optimizer (DEDQN)
    "survival": np.ndarray,          # survival counts per individual (length NP)
    "pointer": int,                  # index of the individual being updated
    "population": np.ndarray,        # population array, shape [NP, dim]
    "costs": np.ndarray,             # population costs, shape [NP,]
    "parent_cost": float,            # cost of the pointer individual before generating trial
    "trial_cost": float,             # cost of the trial (after mutation/crossover)
    "gbest_cost": float,             # current global best cost
    "median_cost": float,            # median of population costs
    "mean_cost": float,              # mean of population costs
    "std_cost": float,               # std of population costs
    "diversity": float,              # mean std across dimensions (approx diversity)
    "FEs": int,                      # current number of function evaluations
    "MaxFEs": int,                   # maximum allowed function evaluations
    "progress": float,               # normalized progress = FEs / MaxFEs in [0,1]
    "action": int,                   # chosen mutation strategy id (e.g. 0,1,2)
    "generation": int,               # current generation index (approx FEs // NP)
    "accepted": int,                 # whether trial replaced parent (1) or not (0)
    "delta_cost": float,             # parent_cost - trial_cost (>0 means improvement)
    "gbest_improve": float,          # previous gbest_cost - current gbest_cost
    "pointer_age": float,            # survival age of the current pointer individual

    # From Agent (DQN) via action payload (agent_context)
    "q_values": np.ndarray,          # Q(s, ·), shape [n_env, n_act]
    "greedy_action": np.ndarray,     # argmax_a Q(s,a), shape [n_env,]
    "q_span": np.ndarray,            # per-env max(Q) - min(Q)
    "q_entropy": np.ndarray,         # per-env entropy of softmax(Q / tau)
    "recent_reward_mean": np.ndarray,# moving mean of last-K rewards per env
    "recent_reward_max": np.ndarray, # moving max of last-K rewards per env
    "training_step": int,            # RL training step counter
}

