In order to guide the agent towards achieving a lower evaluation cost, the reward function should consider the absolute cost reduction at each time step $t$:

$$
adc_t = \frac{cost^*_{t-1} - cost^*_t}{cost^*_0}
$$

where $cost^*_t$ and $cost^*_0$ are the best cost until the $t$-th step and the best cost in the initial population, respectively (where $cost^*_0$ serves as a normalization factor). This measures the performance improvement brought in the $t$-th step optimization.

In addition, when employing EC algorithms for optimization, we usually pay attention not only to the descent of cost but also to the speed of convergence. The latter can be measured by the number of consumed FEs to the termination condition. Therefore, our reward function is defined as an adapted absolute descent of cost, by introducing the measurement of optimization speed:

$$
r_t = \frac{cost^*_{t-1} - cost^*_t}{cost^*_0} \times \frac{MaxFEs}{FEs_{end}}
$$

where $FEs_{end}$ is the number of consumed FEs in reaching the termination condition. The agent is encouraged to search for an optimal strategy capable of finding the solution with the lowest cost, while making the most efficient use of resources.