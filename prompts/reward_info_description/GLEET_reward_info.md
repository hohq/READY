
### The reward_hyperparameters could be used in GLEET

    reward_hyperparameters = {

        #  Information from Optimizer (Environment side) 
        "pre_gbest": float,                  # Global best fitness before the update
        "gbest_val": float,                  # Global best fitness after the update
        "max_cost": float,                   # Maximum cost encountered so far during the optimization
        "population": np.ndarray,            # The current positions of the entire population (shape: [NP, dim])
        "fes": int,                          # The current number of function evaluations (FEs)
        

        #  Information from Agent (Decision side) 
        "agent_state": np.ndarray,           # The state observed by the Agent (shape: [batch_size, ps, features])
        "policy_entropy": np.ndarray,        # Entropy of the policy, measures exploration (shape: [batch_size, ps, 1])
        "value_estimation": np.ndarray,      # The critic's value estimation for the current state (shape: [batch_size,])
        "log_probability": np.ndarray,       # Log probability of the taken action (shape: [batch_size,])
    }