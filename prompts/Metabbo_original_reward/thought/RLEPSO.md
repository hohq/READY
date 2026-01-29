When the best value of PSO in the current environment changes, the reward is $1$. Otherwise, the reward is $-1$. This can be defined as:

$$
r_t = \begin{cases} 
1, & \text{if } gbest_t \neq gbest_{t-1} \\ 
-1, & \text{otherwise} 
\end{cases}
$$

where $gbest_t$ denotes the best value found by the PSO algorithm at generation $t$.