GLEET (Generalizable Learning-based Exploration-Exploitation Tradeoff framework) primarily focuses on **autonomously configuring and adapting the exploration-exploitation tradeoff (EET) in Evolutionary Computation (EC) algorithms**. It aims to address the limitation of traditional EC algorithms where the EET is typically governed by manually designed rules or static hyper-parameters. By integrating a deep reinforcement learning mechanism, GLEET enables optimizers to dynamically adjust EET, thereby improving optimization performance and generalization ability across diverse problems.

### Algorithm Structure

GLEET adopts a **two-level architecture**:

- **Upper-level Agent**: This is a reinforcement learning-based agent, specifically employing the **T-step Proximal Policy Optimization (PPO)** algorithm. This agent is responsible for dynamically selecting the optimal hyper-parameters for each individual within the EC population during each iteration based on the current optimization state. The agent's policy network outputs the parameters for a normal distribution from which the hyper-parameters are sampled, and it is trained using a reward function that provides positive feedback for finding better solutions.
- **Lower-level Optimization Algorithm**: At the lower level, **a Particle Swarm Optimization (PSO) algorithm** —an instance of **Evolutionary Computation (EC)** —executes the optimization process. The EC optimizers perform the actual search process, with their exploration and exploitation behaviors dynamically influenced by the hyper-parameters configured by the upper-level DRL agent.

### Key Features of GLEET

- **Dynamic EET Adjustment**: By incorporating deep reinforcement learning, GLEET enables the EC algorithms to autonomously learn and adapt the most effective exploration-exploitation strategies throughout the optimization process, rather than relying on fixed or manually tuned parameters.
- **Generalizable Performance**: This adaptive mechanism aims to make EC algorithms more "problem-agnostic," capable of performing well across a wide range of black-box optimization problems, including various problem classes, dimensions, and population sizes, without requiring specific re-training for each new problem instance.
- **Novel Network Architecture**: GLEET introduces a Transformer-styled network architecture that includes a feature embedding module for comprehensive state feature extraction, a fully informed encoder for processing information among individuals, and an exploration-exploitation decoder for adjusting EET parameters. This design promotes generalization by achieving invariance to the ordering of population members and allowing adaptive attention.
- **Comprehensive MDP Design**: The algorithm formulates the EET tuning as a detailed Markov Decision Process (MDP) with specially designed state, action, and reward functions. The state incorporates information about individual particles, optimization progress, and current EET behavior, while the action space is continuous to allow for fine-grained control of hyper-parameters.


