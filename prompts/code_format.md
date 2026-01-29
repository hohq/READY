# Reward code format
First, describe your concept for the new reinforcement learning reward and its main steps.The description of the reinforcement learning reward is the thought of the code.
Next, implement it in Python as a runnable function named `reward`. This function should accept 1 input: `reward_hyperparameters`(type:dict). The output of the reward function should consist of two items:
(1) the total `reward`(type:float)
(2) a dictionary of each individual `reward_component`(type:dict), where each component key maps its own reward_value.
## Remember
[Very Important!!]**All package imports must be declared within the function scope.**
### **Code Style and Structure**
    - All code must be compliant with the PEP 8 style guide.
    - The code must not contain any comments.
### **Hyperparameters and Constants**
    - All hyperparameters used in reinforcement learning rewards must get their values from the `reward_hyperparameters` dictionary.
    - Avoid "magic numbers". Define numerical constants with descriptive names at the top of the function or script (e.g., `EPSILON = 1e-8`).
### **Numerical Robustness**
    - To avoid division-by-zero errors, add a small, named constant (e.g., `EPSILON`) to all denominators or use `np.where` to handle zero values.
    - For logarithmic operations, ensure the input is strictly positive and avoid `log(0)` or `log(negative)` 
    - Ensure data types are consistent during numerical operations. Cast variables explicitly if necessary.
    - Apply `np.abs()` to parameters that  must be non-negative.
    - Use `np.clip()` to constrain values to a predefined valid range where applicable.
### **Function Design**:
    - Functions should be "pure" where possible. They should not modify their input arguments (avoid in-place operations on inputs) or cause other side effects.
    - **Do not attempt to store history or state** between function calls. Rely ONLY on the data provided in `reward_hyperparameters`.
## **Forbidden Patterns**:
    - **NO Function Attributes**: Do not assign attributes to the function itself 
    - **NO Recursion**: Do not call `reward(...)` inside the function body.
    - **NO Self-Reference**: Do not refer to the function name `reward` inside the function body.
## example
The reward function could start like:
```python
def reward(reward_hyperparameters):
    import numpy as np
```
