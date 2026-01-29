### The reward_hyperparameters could be used in RLDEAFL

reward_hyperparameters = {
    # Information from Optimizer (DE side) 
    "pre_gbest": float,              # Global best fitness before the update
    "gbest_val": float,              # Global best fitness after the update
    "init_gbest": float,             # Initial global best fitness at the start of the run
    "fes": int,                      # The current number of function evaluations (FEs)
    "max_fes": int,                  # The maximum number of function evaluations
    "population": np.ndarray,        # The current population's solution vectors (shape: [NP, dim])
    "fitness": np.ndarray,           # The fitness values of the current population (shape: [NP,])
    
    #  Information from Agent (PPO side) 
    "agent_state": np.ndarray,       # The state observed by the Agent (shape: [batch_size, NP, dim+2])
    "policy_entropy": np.ndarray,    # Entropy of the policy, measures exploration (shape: [batch_size, NP, n_actions])
    "value_estimation": np.ndarray,  # The critic's value estimation for the current state (shape: [batch_size,])
    "log_probability": np.ndarray,   # Log probability of the taken composite action (shape: [batch_size,])
    "gamma": float,                  # The Agent's reward discount factor (e.g., 0.99)
    "learning_rate": float           # The Agent's current learning rate
}
