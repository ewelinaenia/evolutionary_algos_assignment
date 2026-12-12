from typing import List
import numpy as np
import GA as ga_module
from GA import studentnumber1_studentnumber2_GA
# you need to install this package `ioh`. Please see documentations here:
# https://iohprofiler.github.io/IOHexp/ and
# https://pypi.org/project/ioh/
from ioh import get_problem, ProblemClass
 
budget = 100_000
base_seed = 42
eta = 3
round_budgets = [600, 1800, 5000]
 
# Hyperparameters to tune, e.g.
hyperparameter_space = {
    "population_size": [50, 100, 200],
    "mutation_rate": [0.01, 0.05, 0.1],
    "crossover_rate": [0.5, 0.7, 0.9],
}
 
 
def average_ranks(values: np.ndarray) -> np.ndarray:
    ranks = np.empty(values.size)
    ranks[np.argsort(-values, kind="stable")] = np.arange(values.size)
    _, inverse = np.unique(values, return_inverse=True)
    return np.bincount(inverse, weights=ranks)[inverse] / np.bincount(inverse)[inverse]
 
 
# Hyperparameter tuning function
def tune_hyperparameters() -> List:
    problems = [get_problem(18, dimension=50, instance=1, problem_class=ProblemClass.PBO),
                get_problem(23, dimension=49, instance=1, problem_class=ProblemClass.PBO)]
    configs = [(pop_size, mutation_rate, crossover_rate)
               for pop_size in hyperparameter_space["population_size"]
               for mutation_rate in hyperparameter_space["mutation_rate"]
               for crossover_rate in hyperparameter_space["crossover_rate"]]
    sizes = [max(1, len(configs) // eta ** rnd) for rnd in range(len(round_budgets))]
    assert len(problems) * np.dot(sizes, round_budgets) <= budget
    assert min(round_budgets) >= max(hyperparameter_space["population_size"])
    default_budget, used = ga_module.budget, 0
    prior = np.zeros(len(configs))
    for rnd, run_budget in enumerate(round_budgets):
        fitness = np.zeros((len(configs), len(problems)))
        for c, (pop_size, mutation_rate, crossover_rate) in enumerate(configs):
            ga_module.budget = run_budget // pop_size * pop_size
            for j, problem in enumerate(problems):
                studentnumber1_studentnumber2_GA(problem, population_size=pop_size, mutation_rate=mutation_rate,
                                                 crossover_rate=crossover_rate, seed=base_seed + 1000 * (j + 1) + rnd)
                used += problem.state.evaluations
                fitness[c, j] = problem.state.current_best.y
                problem.reset()
        score = np.mean([average_ranks(f) for f in fitness.T], axis=0) / max(1, len(configs) - 1)
        survivors = np.lexsort((prior, score))[:max(1, len(configs) // eta)]
        configs, prior = [configs[i] for i in survivors], prior[survivors] + score[survivors]
        print(f"round {rnd}: {len(fitness)} configs, {run_budget} evaluations per run, "
              f"{used}/{budget} evaluations used, survivors {configs}")
    ga_module.budget = default_budget
    return list(configs[0])
 
 
if __name__ == "__main__":
    # Hyperparameter tuning to determine the best parameters for both problems
    population_size, mutation_rate, crossover_rate = tune_hyperparameters()
    print(population_size)
    print(mutation_rate)
    print(crossover_rate)
 
