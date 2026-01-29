### The reward_hyperparameters could be used in RLEPSO

reward_hyperparameters = {
    # From Optimizer (RLEPSO_Optimizer / PSO process)

    "gbest_val": float,              # current global best objective value (the smaller the better)
    "pre_gbest": float,              # previous global best value before update (to check improvement)

    "fes": int,                      # current number of function evaluations (FEs)
    "maxFEs": int,                   # maximum allowed number of function evaluations (MaxFEs)
    "progress": float,               # normalized progress = fes / maxFEs, in [0, 1]

    "NP": int,                       # number of particles in the swarm (100 in RLEPSO)
    "dim": int,                      # dimensionality of the optimization problem

    "current_position": np.ndarray,  # current swarm positions, shape [NP, dim]
    "velocity": np.ndarray,          # current swarm velocities, shape [NP, dim]
    "c_cost": np.ndarray,            # current objective values of particles, shape [NP,]
    "pbest_position": np.ndarray,    # personal best positions of particles, shape [NP, dim]
    "pbest": np.ndarray,             # personal best values of particles, shape [NP,]
    "gbest_position": np.ndarray,    # global best position, shape [dim,]
    "gbest_index": int,              # index of the global best particle in the swarm

    "no_improve": int,               # number of consecutive iterations without global best improvement
    "per_no_improve": np.ndarray,    # per-particle stagnation counters, shape [NP,]

    "n_group": int,                  # number of sub-swarms (5 in RLEPSO)
    "pci": np.ndarray,               # CLPSO learning probability for each particle, shape [NP,]

    "log_index": int,                # current logging index (for cost curve)
    "log_interval": int,             # log every N FEs
    "cost_curve": list,              # history of gbest_val for plotting convergence

    # From RL Agent / Action (PPO Actor output)

    "action": np.ndarray,            # current PPO actor output action, shape [35,]
                                     # corresponds to 5 sub-swarms * 7 parameters per group:
                                     # (w, c_mutation, scale, c1, c2, c3, c4)

    "log_prob": np.ndarray | float,  # log-probability of the sampled action under current policy
    "entropy": np.ndarray | float,   # policy entropy for this step (for exploration measurement)
    "training_step": int,            # global RL training step (from agent)
    "training_progress": float,      # normalized training progress in [0,1]
    "learning_rate": float,          # current learning rate of the optimizer
    "clip_range": float,             # current PPO eps_clip (if exposed)
    "gamma": float,                  # discount factor used in PPO

    "mean_cost": float,              # mean cost of the current population
    "median_cost": float,            # median cost of the current population
    "std_cost": float,               # standard deviation of the population costs
    "diversity": float,              # population diversity approximated by std over positions
    "gbest_improve": float,          # previous gbest_val - current gbest_val (>0 means improvement)
}