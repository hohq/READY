
In RL, the value function is used to guide the agent to make decisions according to the state information. That is, the agent measures whether its actions are reasonable according to the return value of the reward function. The higher the reward value, the more reasonable the agent’s actions in the previous state. 

**Evolutionary ability** is a concept in dynamic fitness landscape analysis, which refers to the ability of a population to produce better offspring. In this paper, **population evolutionary efficiency** is presented as a measure index of evolutionary ability, and is used as the reward function value of the agent.

Defining the live algebraic $survival_i$, which represents the individual $x_i$ from population $P$ survival from the first generation to the current generation, the $survival_i$ can be described as follow:

$$
survival_i = \begin{cases} 
1, & \text{if } f(u_i) \leq f(x_i) \\ 
survival_i + 1, & \text{otherwise} 
\end{cases} 
$$

And defining the **individual evolutionary efficiency** $e_i$, which can be expressed as:

$$
e_i = \begin{cases} 
survival_i^{-1}, & \text{if } f(u_i) \leq f(x_i) \\ 
0, & \text{otherwise} 
\end{cases} 
$$

Then the **evolutionary efficiency of the population** can be expressed as:

$$
ee_p(P) = \frac{\sum_{i=1}^{NP} e_i}{NP}
$$

where $NP$ represents the population size.