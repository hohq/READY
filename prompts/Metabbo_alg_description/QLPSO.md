The **QLPSO** algorithm primarily focuses on **dynamically adjusting the communication topology in Particle Swarm Optimization (PSO)**. It aims to address the limitation of traditional PSO where the choice of communication topology heavily relies on the specific problem type (unimodal vs. multimodal). By integrating a reinforcement learning mechanism, QLPSO enables optimizers to adaptively select the optimal topology during the search process, thereby improving optimization performance and generalization ability across diverse problems.

### Algorithm Structure

QLPSO adopts a **two-level architecture**:

- **Upper-level Agent**: This is a reinforcement learning-based agent, specifically employing the **Q-learning (QL)** algorithm. Each PSO particle acts as an independent QL agent. This agent is responsible for dynamically selecting the optimal communication topology for its neighborhood during each iteration based on the current optimization state. The Q-table is updated using rewards derived from improvements in fitness and diversity.
- **Lower-level Optimization Algorithm**: This employs the **Particle Swarm Optimization (PSO)** algorithm. The PSO optimizer performs the actual search process, updating particle velocities and positions according to the communication topology selected by its corresponding upper-level QL agent.

### Key Features of QLPSO

- **Dynamic Topology Adjustment**: By incorporating Q-learning, QLPSO enables particles to autonomously learn and select the most effective communication topology (e.g., Lk ring topologies or Sk square topologies) throughout the optimization process, rather than relying on a fixed, predefined topology.
- **Problem-Free Optimization**: This adaptive mechanism aims to make PSO a "problem-free" algorithm, capable of performing well across a wide range of objective functions, including unimodal, multimodal, and composition problems, without requiring specific topological configurations for each.
- **Enhanced Exploration and Exploitation Balance**: The Q-learning framework, by dynamically adjusting the neighborhood size and structure, helps strike a better balance between exploring new regions of the search space and exploiting promising areas.
- **Reward-Driven Learning**: The algorithm utilizes a composite reward function based on both fitness improvement and population diversity, providing a comprehensive signal for the Q-learning agent to guide its topology selection effectively.

