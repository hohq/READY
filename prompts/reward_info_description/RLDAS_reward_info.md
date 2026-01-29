### The reward_hyperparameters could be used in RLDAS

reward_hyperparameters = {
    # Information from Optimizer 
    "last_cost": float,              # Global best cost before this step (population.gbest at step start)
    "current_gbest": float,          # Global best cost after this step (population.gbest at step end)
    "cost_scale_factor": float,      # Scale factor for costs (set to initial best cost at init)
    "FEs": int,                      # Current function evaluations used
    "MaxFEs": int,                   # Maximum function evaluations allowed
    "action": int,                   # Selected optimizer index in the pool (e.g., 0: NL_SHADE_RSP, 1: MadDE, 2: JDE21)
    "problem": object,               # Problem instance (access lb/ub/optimum/eval/func if needed)

    # Population handle (object) — access fields as needed:
    #   population.group:        np.ndarray, shape [NP, dim]
    #   population.cost:         np.ndarray, shape [NP,]
    #   population.gbest:        float
    #   population.gbest_solution: np.ndarray, shape [dim,]
    #   population.archive:      np.ndarray, shape [<= NA, dim]
    #   population.NP / NA / dim: ints
    "population": object,

    # Information from Agent (trainer side)
    "agent_state": np.ndarray,       # State observed by the agent (batch/env-dependent)
    "policy_entropy": np.ndarray,    # Policy entropy (encourages exploration), shape depends on agent
    "value_estimation": np.ndarray,  # Critic value estimation
    "log_probability": np.ndarray,   # Log prob of taken action
    "gamma": float,                  # Agent's discount factor
    "learning_rate": float,          # Agent's current learning rate


}

