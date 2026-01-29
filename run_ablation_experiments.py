import subprocess
import time
import os
import sys

# Define the list of ablation experiments to run.
# Uncomment or modify the experiments you want to run.
experiments = [
    # {
    #     "exp_name": "Full_Run_Qwen1",
    #     "args": ["--llm", "qwen"] 
    # },
    # {
    #     "exp_name": "Full_Run_Qwen2",
    #     "args": ["--llm", "qwen"] 
    # },
    # {
    #     "exp_name": "Full_Run_Kimi",
    #     "args": ["--llm", "kimi"] 
    # },
    # {
    #     "exp_name":"FULL_DEEPSEEK_BACK",
    #     "args": ["--llm", "deepseek-chat"] 
        
    # },
    # {
    #     "exp_name":"gemini_flash",
    #     "args": ["--llm", "gemini-flash", "--epochs", "100"]
    # },
    # {
    #     "exp_name":"long",
    #     "args": ["--epochs", "1000"]
    # },
    # --- 2. Baseline (Full Algorithm) ---
    # {
    #     "exp_name": "Baseline_Full",
    #     "args": [] 
    # },
    
    # --- 2. Operator Ablations (Replace complex logic with vanLLM) ---
    # {
    #     "exp_name": "Ablation_No_CN_M3",
    #     "args": ["--replace_ops", "CN", "M3"]
    # },
    # {
    #     "exp_name": "Ablation_No_CN",
    #     "args": ["--replace_ops", "CN"]
    # },
    # {
    #     "exp_name": "Ablation_No_M3",
    #     "args": ["--replace_ops", "M3"]
    # },
    # 
    
    # {
    #     "exp_name": "Ablation_No_LGE",
    #     "args": ["--replace_ops", "LGE"]
    # },
    # {
    #     "exp_name": "Ablation_Vanilla_All", # Replaces ALL main operators
    #     "args": ["--replace_ops", "RE", "SE", "CN", "LGE", "M3", "M1"]
    # },
    # {
    #     "exp_name": "Ablation_No_M1",
    #     "args": ["--replace_ops", "M1"]
    # },
    # --- 3. Selection Strategy Ablations ---
    # {
    #     "exp_name": "Selection_Greedy",
    #     "args": ["--selection", "greedy"]
    # },
    # {
    #     "exp_name": "Selection_Tournament",
    #     "args": ["--selection", "tournament"]
    # },

    # --- 4. Knowledge Transfer Ablation ---
    # {
    #     "exp_name": "Ablation_No_KT",
    #     "args": ["--no_kt"]
    # },
    
    
    
    
]

script_path = os.path.join(os.path.dirname(__file__), "main.py")

def run_experiment(exp_config):
    exp_name = exp_config["exp_name"]
    args = exp_config["args"]
    
    print(f"\n{'='*60}")
    print(f"Starting Experiment: {exp_name}")
    print(f"Arguments: {args}")
    print(f"{'='*60}\n")
    
    # Construct command
    cmd = [sys.executable, script_path, "--exp_name", exp_name] + args
    
    start_time = time.time()
    try:
        # Run the experiment provided in cmd
        # working directory should be the same as where READY.py expects to run (usually src/algorithm/READY)
        cwd = os.path.dirname(script_path)
        subprocess.run(cmd, check=True, cwd=cwd)
        
        duration = time.time() - start_time
        print(f"\n[SUCCESS] Experiment '{exp_name}' completed in {duration/60:.2f} minutes.")
        
    except subprocess.CalledProcessError as e:
        print(f"\n[FAILURE] Experiment '{exp_name}' failed with exit code {e.returncode}.")
    except Exception as e:
        print(f"\n[ERROR] An unexpected error occurred: {e}")

if __name__ == "__main__":
    if not os.path.exists(script_path):
        print(f"Error: {script_path} not found.")
        sys.exit(1)

    print(f"Scheduled {len(experiments)} experiments.")
    
    for i, exp in enumerate(experiments):
        print(f"\n>>> Progress: Running {i+1}/{len(experiments)}")
        run_experiment(exp)
        
        # Optional: Cool down / cleanup check pause
        time.sleep(5)
        
    print("\nAll scheduled experiments finished.")
