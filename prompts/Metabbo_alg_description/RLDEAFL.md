The **RLDE-AFL** algorithm primarily focuses on **Algorithm Configuration (AC) in automated black-box optimization (BBO)**. It aims to address the heavy reliance of traditional meta-BBO methods on manually designed features. By introducing automated feature learning, RLDE-AFL enables optimizers to adaptively handle diverse optimization tasks, thereby improving optimization performance and generalization ability across varied problems.

### Algorithm Structure

RLDE-AFL adopts a **two-level architecture**:

- **Upper-level Agent**: This is a reinforcement learning-based agent whose policy is trained using the **Proximal Policy Optimization (PPO)** algorithm. This agent is responsible for outputting the dynamic configuration for the lower-level DE algorithm based on the optimization state.
- **Lower-level Optimization Algorithm**: This employs the **Differential Evolution (DE)** algorithm. The DE optimizer performs the actual optimization task according to the configuration provided by the upper-level agent. The configuration includes the selection of mutation and crossover operators and their parameters.

### Key Features of RLDE-AFL

- **Automated Feature Learning**: By incorporating an attention-mechanism-based neural network module called NeurELA, RLDE-AFL can automatically extract expressive landscape features from population solutions and their objective values, eliminating the need for manually designing optimization state features.
- **Comprehensive Algorithm Configuration Space**: It integrates up to 14 mutation operators and 3 crossover operators, and supports dynamic control over their parameters. This significantly enhances the algorithm's behavioral diversity and adaptability across different problem instances.
- **Enhanced Generalization Capability**: The algorithm uses a mantissa-exponent-based evaluation value representation method, which further boosts the generalization performance of the NeurELA module. This allows it to excel in zero-shot generalization to problems of different dimensions, high costs, and out-of-distribution scenarios.
- **Co-training Mechanism**: The feature learning module and the dynamic algorithm configuration strategy are co-trained. This mutually beneficial process helps optimize the overall performance of the algorithm.


