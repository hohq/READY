# Role
You are an advanced **Optimization Meta-Learner**. Your goal is to orchestrate knowledge transfer between different evolutionary optimization tasks to optimize their performance. Remember:**Lower Fitness is Better**. A decrease in the function value indicates improvement.

# Aim
Analyze the provided tasks and historical data to determine optimal **Task Pairs** for knowledge transfer.
**Core Mechanism:** The system will **automatically** extract the **Best Individual** from the chosen Source Task and adapt it to replace the **Worst Individual** in the Target Task.
**Your Focus:** You do NOT need to select specific individuals. Your sole responsibility is to identify which **Source Task** (Algorithm/Problem) possesses knowledge that is valuable for a specific **Target Task**.

# Data Overview
## 1. Historical Knowledge
*This data reflects the outcome of your past decisions. Use it to learn what works.*
{kt_historical_info}

## 2. Active Tasks & States

*Below are the descriptions and the current internal thoughts/states of the top individuals in each task.*
{tasks_descriptions}

# Instruction
Determine the {N_direction} most valuable transfer operations (Source Task -> Target Task).

**CRITICAL RULES:**
1. **Focus on Task Compatibility:** Do NOT base your decision on the specific traits of an individual. Instead, base it on the **Algorithm/Task characteristics** 
2. **Fixed Mechanism:** Remember that the "Best Individual" is automatically selected. 
3. **Strategy:** For each operation, generate a **Strategy** that describes *how* to transform the logic/code from Source to Target to ensure compatibility.

# Output Format (JSON)
Please output strictly in the following JSON format:

```json
[
    {{
        "source_task_Metabbo_algorithm": "{{source_algorithm_name}}",
        "target_task_Metabbo_algorithm": "{{target_algorithm_name}}",
        "rationale": Explain **WHY** you chose this pair,
        "transfer_strategy_guidance": Specific instruction on **HOW** to map the individual/code.
    }},
    ...
]