### **DEDQN (Differential Evolution with Deep Q-Network)**

The **DEDQN** algorithm primarily focuses on the **adaptive selection of mutation strategies in Differential Evolution (DE)**. It aims to solve the problem of selecting the most appropriate mutation strategy. The algorithm uses a Deep Q-Network (DQN) to manage a mixed mutation strategy pool during the evolution process.

### Algorithm Framework
DEDQN operates in two distinct phases: an offline training phase and an online prediction phase.
* **Offline Training Phase**:
    * In this stage, the DQN is **trained offline**.
    * It learns by collecting data from multiple DE runs on various training functions, establishing a relationship between the "fitness landscape" features (state) and the "benefit (reward)" of applying each mutation strategy (action).
    * The DQN acts as an agent, interacting with an environment composed of the DEDQN algorithm, the fitness function, and a module for calculating the fitness landscape.
* **Online Prediction Phase**:
    * After training, the DQN's neural network weights are fixed.
    * When the DEDQN algorithm is applied to solve a new (test) problem, it uses this trained DQN.
    * **At each generation**, the algorithm calculates the current fitness landscape features and feeds them to the DQN, which then **predicts** and selects the most suitable mutation strategy to be used.

### Key Features & Mechanisms
* **Mixed Mutation Strategy Pool (Action Space)**: The DEDQN's action space consists of three DE mutation strategies, each chosen for its different search characteristics:
    * **"DE/rand/1"** (for local search)
    * **"DE/current to rand/1"** (for global search)
    * **"DE/best/2"** (for rapid convergence)
* **Population Evolutionary Efficiency (Reward)**: The reward signal used to train the DQN is defined as the "**population evolutionary efficiency**". This metric measures the evolutionary ability of the population based on individual "survival" from one generation to the next.
* **Parameter Adaptation**: In addition to the DQN-based mutation strategy selection, DEDQN also employs a "**historical memory parameter adaptation mechanism**" (similar to that in SHADE) to adapt the $F$ and $Cr$ control parameters.