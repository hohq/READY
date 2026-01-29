**DE-DDQN** (Differential Evolution with Double Deep Q-Network) is an algorithm that focuses on **Adaptive Operator Selection (AOS)**. It is specifically designed to control the discrete parameters of Differential Evolution (DE), namely the **mutation strategies**. The algorithm uses a Deep Reinforcement Learning (DRL) method, Double Deep Q-Learning (DDQN), to predict which mutation strategy should be applied to each parent solution at each generation, based on the current state of the DE algorithm.

### Algorithm Framework

DE-DDQN uses **Double Deep Q-Learning (DDQN)**, a deep RL technique, as its core control mechanism. The algorithm's operation is divided into two separate phases:

1.  **Offline Training Phase**:

    - In this phase, two deep neural networks (a primary NN and a target NN) are trained.
    - Training is accomplished by running DE-DDQN multiple times on a set of benchmark functions and collecting "observations" (state, action, reward, next state) in a memory.
    - The agent uses an epsilon-greedy policy to select actions, balancing exploration (random selection) and exploitation (choosing the action with the max Q-value).
    - The primary network's weights are updated via gradient descent using mini-batches of observations sampled from the memory.
    - The target network's weights are periodically synchronized with the primary network's weights to stabilize learning.

2.  **Online (Deployment) Phase**:
    - Once training is complete, the weights of the primary neural network are frozen.
    - When DE-DDQN is applied to solve an unseen test problem, it uses this pre-trained network.
    - At each generation, for each parent solution in the population, the algorithm observes the current state and uses the network to select the mutation strategy with the highest predicted Q-value (a greedy policy).

### Key Features of DE-DDQN

- **DRL-based Operator Selection**: The task of choosing a mutation strategy is modeled as an RL problem:
  - **State**: A vector composed of **99 different features** describing the current DE state.
  - **Actions**: The set of available DE mutation strategies (e.g., "rand/1", "rand/2", "curr-to-rand/1", etc.) .
  - **Reward**: A value calculated after applying a mutation strategy to estimate its benefit. The paper analyzes three different reward definitions (R1, R2, and R3) to guide the learning process.
- **Offline Training**: Unlike many AOS methods that learn "online" within a single run, DE-DDQN's learning is performed offline. This allows it to learn from large amounts of data and use a more complex state representation.
- **Per-Individual Decision Making**: The framework makes a decision for **each parent** solution at **each generation**, rather than selecting one strategy for the entire population.
- **Complex State Representation**: The algorithm uses 99 features to define the state, a number significantly larger than typical RL-based AOS methods. These features include fitness statistics, population diversity in decision space, stagnation counters, and detailed historical performance metrics for each operator.
