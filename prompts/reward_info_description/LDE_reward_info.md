### The reward_hyperparameters could be used in LDE
reward_hyperparameters = {
    # Information from Optimizer (DE side) 
    "bsf": np.ndarray,               # Best-so-far fitness before the update (shape: [batch_size,])
    "bsf_next": np.ndarray,          # Best-so-far fitness after the update (shape: [batch_size,])
    "population": np.ndarray,        # The current population's solution vectors (shape: [batch_size, NP, dim])
    "fitness": np.ndarray,           # The fitness values of the current population (shape: [batch_size, NP])
    "fes": int,                      # The current number of function evaluations (FEs)

    # Information from Agent (REINFORCE / LSTM side) 
    "agent_state": np.ndarray,       # The state observed by the Agent (shape: [batch_size, NP + 2*BINS])
    "action_mean": np.ndarray,       # The mean of the action distribution from the policy network (shape: [1, batch_size, NP*2])
    "action_std": np.ndarray,        # The standard deviation of the action distribution (shape: [1, batch_size, NP*2])
    "lstm_hidden_state": np.ndarray, # The LSTM hidden state before the current step (shape: [num_layers, batch_size, cell_size])
    "gamma": float,                  # The Agent's reward discount factor (e.g., 0.99)
    "learning_rate": float           # The Agent's current learning rate
}