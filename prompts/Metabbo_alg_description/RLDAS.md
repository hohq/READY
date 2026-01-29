### **RL-DAS (Deep Reinforcement Learning-based Dynamic Algorithm Selection)**

The **RL-DAS** framework primarily focuses on **Dynamic Algorithm Selection (DAS) in Black-Box Optimization (BBO)**. It aims to address the limitation that a single algorithm's effectiveness varies across different problems. It does this by leveraging the complementary strengths of a group of algorithms and dynamically scheduling them throughout the optimization process for a specific problem.

### Algorithm Framework
RL-DAS employs an architecture centered around a deep reinforcement learning agent that interacts with an optimization environment (which includes the problem, the population, and an algorithm pool).
* **RL Agent**: This is the core decision-maker, trained using a policy gradient method, specifically **Proximal Policy Optimization (PPO)**. The entire process is modeled as a **Markov Decision Process (MDP)**.
* **Algorithm Pool**: This contains a finite set of $L$ candidate algorithms. In the paper's proof-of-principle study, this pool consists of three advanced Differential Evolution (DE) algorithms: JDE21, MadDE, and NL-SHADE-RSP.
* **Optimization Process**: The optimization is divided into time intervals. At each interval (or decision step) $t$:
    1.  The framework extracts a **State Feature** from the current problem and population.
    2.  The RL agent receives this state and **Selects** an action $a_t$, which corresponds to choosing an algorithm from the pool.
    3.  The chosen algorithm is executed for a period, updating the population.
    4.  The framework observes a reward and transitions to the next state, repeating the process.

### Key Features & Mechanisms
* **Dynamic Algorithm Scheduling**: Unlike traditional (static) Algorithm Selection (AS) which picks one algorithm for the entire run, RL-DAS dynamically switches between algorithms during the optimization process, allowing it to achieve a comprehensively better performance than the best single algorithm in the pool.
* **Algorithm Context Restoration**: A critical mechanism that enables **smooth switching** between algorithms. It uses a "context memory" Gamma to save and restore the algorithm-specific internal states (like adaptive parameters, statistical measures, or archives). This allows an algorithm to be **warm-started** from where it left off, rather than reinitializing.
* **Generality and Generalization**: The framework is designed to be simple and generic, offering potential improvements for a broad spectrum of evolutionary algorithms (EC), not just DE. Experiments showed it has favorable generalization ability, achieving strong performance in **zero-shot** scenarios on unseen problem classes.