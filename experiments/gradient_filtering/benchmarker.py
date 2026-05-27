import json
import os
import typing

import optuna
import torch

from optimizers import optimizers
from problems import problems
from problems.base_problem import ModelTarget, ModelBenchmark
from utils import Recorder
from config import DEVICE

TRACE_FILE = "results/benchmark_trace.json"
RESULT_FILE = "results/benchmark_results.json"
NUM_TRIALS = 300

def run_trial(
    problem,
    config,
    optimizer,
    hp: dict[str, typing.Any],
    device: torch.device,
    recorder: Recorder
) -> float:
    model = config.model().to(device)
    
    optim = optimizer.get_optim(hp, model)
    
    problem.init_model(model)
    train_gen = problem.train(model, optim, recorder)
    
    steps = 0

    # if isinstance(config, ModelTarget):
    #     max_steps = config.max_steps
    #     target_loss = config.target_loss
    #     for loss in train_gen:
    #         steps += 1
    #         if steps >= max_steps:
    #             break
    #         if loss.item() <= target_loss:
    #             break
    if isinstance(config, ModelBenchmark):
        max_steps = config.epoches
        for _ in train_gen:
            steps += 1
            if steps >= max_steps:
                break
    
    test_loss = problem.test(model, recorder)
    return test_loss.item()

def main():
    if os.path.exists(TRACE_FILE):
        with open(TRACE_FILE, "r") as f:
            try:
                results_list = json.load(f)
            except json.JSONDecodeError:
                results_list = []
    else:
        results_list = []

    if os.path.exists(RESULT_FILE):
        with open(RESULT_FILE, "r") as f:
            try:
                final_results = json.load(f)
            except json.JSONDecodeError:
                final_results = []
    else:
        final_results = []

    for problem in problems:
        print(f"Processing problem: {problem.__class__.__name__}")
        problem.load()
        
        ref_models = problem.get_models()
        
        for i, config in enumerate(ref_models):
            model_name = config.name
            config_type = "ModelTarget" if isinstance(config, ModelTarget) else "ModelBenchmark"
            
            for optimizer in optimizers:
                optimizer_name = optimizer.__class__.__name__
                task_key = (str(problem), model_name, config_type, optimizer_name)
                
                exists = False
                for res in final_results:
                    if (res.get("problem") == str(problem) and
                        res.get("model") == model_name and
                        res.get("config_type") == config_type and
                        res.get("optimizer") == optimizer_name):
                        exists = True
                        break
                
                if exists:
                    print(f"  Skipping Task: {task_key} (Already exists)")
                    continue

                print(f"  Task: {task_key}")
                
                def objective(trial):
                    hp = optimizer.hyperparameters(trial)
                    recorder = Recorder()
                    
                    try:
                        final_loss = run_trial(problem, config, optimizer, hp, DEVICE, recorder)
                    except Exception as e:
                        print(f"    Trial failed: {e}")
                        return float("inf")
                    
                    result_entry = {
                        "problem": str(problem),
                        "model": model_name,
                        "config_type": config_type,
                        "optimizer": optimizer_name,
                        "hyperparameters": hp,
                        "final_loss": final_loss,
                        "trial_number": trial.number
                    }
                    results_list.append(result_entry)
                    
                    with open(TRACE_FILE, "w") as f:
                        json.dump(results_list, f, indent=4)
                        
                    return final_loss

                study = optuna.create_study(direction="minimize")
                study.optimize(objective, n_trials=NUM_TRIALS)
                
                best_trial = study.best_trial
                
                final_entry = {
                    "problem": str(problem),
                    "model": model_name,
                    "config_type": config_type,
                    "optimizer": optimizer_name,
                    "best_hyperparameters": best_trial.params,
                    "best_loss": best_trial.value
                }
                final_results.append(final_entry)
                
                with open(RESULT_FILE, "w") as f:
                    json.dump(final_results, f, indent=4)

        problem.unload()

if __name__ == "__main__":
    main()
