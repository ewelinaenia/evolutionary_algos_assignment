import numpy as np
# you need to install this package `ioh`. Please see documentations here: 
# https://iohprofiler.github.io/IOHexp/ and
# https://pypi.org/project/ioh/
from ioh import get_problem, logger, ProblemClass
 
budget = 50000
dimension = 10
 
# To make your results reproducible (not required by the assignment), you could set the random seed by
# `np.random.seed(some integer, e.g., 42)`
np.random.seed(42)
 
def s5007216_s3981282_ES(problem):
    n = problem.meta_data.n_variables
    lb, ub = np.asarray(problem.bounds.lb, dtype=float), np.asarray(problem.bounds.ub, dtype=float)
    span = ub - lb
    lambda_0 = 4 + int(3 * np.log(n))
    restart = 0
    while problem.state.evaluations < budget and not problem.state.optimum_found:
        lam = lambda_0 * 2 ** restart
        mu = lam // 2
        weights = np.log((lam + 1) / 2) - np.log(np.arange(1, mu + 1))
        weights /= weights.sum()
        mu_eff = 1 / np.sum(weights ** 2)
        c_c = (4 + mu_eff / n) / (n + 4 + 2 * mu_eff / n)
        c_s = (mu_eff + 2) / (n + mu_eff + 5)
        c_1 = 2 / ((n + 1.3) ** 2 + mu_eff)
        c_mu = min(1 - c_1, 2 * (mu_eff - 2 + 1 / mu_eff) / ((n + 2) ** 2 + mu_eff))
        d_s = 1 + 2 * max(0.0, np.sqrt((mu_eff - 1) / (n + 1)) - 1) + c_s
        chi_n = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
        eigen_interval = max(1, int(lam / (10 * n * (c_1 + c_mu))))
        tol_window = 10 + int(np.ceil(30 * n / lam))
        mean = lb + span * np.random.rand(n)
        sigma = 0.2 * np.max(span)
        C, B, D = np.eye(n), np.eye(n), np.ones(n)
        p_c, p_s = np.zeros(n), np.zeros(n)
        best_history = []
        generation = 0
        while True:
            z = np.random.randn(lam, n)
            x = mean + sigma * (z * D) @ B.T
            offset = np.mod(x - lb, 2 * span)
            x = lb + span - np.abs(offset - span)
            y = (x - mean) / sigma
            fitness = np.empty(lam)
            for k in range(lam):
                if problem.state.evaluations >= budget or problem.state.optimum_found:
                    return
                fitness[k] = problem(x[k])
            order = np.argsort(fitness)
            y_sel = y[order[:mu]]
            y_w = weights @ y_sel
            mean = mean + sigma * y_w
            generation += 1
            p_s = (1 - c_s) * p_s + np.sqrt(c_s * (2 - c_s) * mu_eff) * B @ ((B.T @ y_w) / D)
            h_s = np.linalg.norm(p_s) / np.sqrt(1 - (1 - c_s) ** (2 * generation)) / chi_n < 1.4 + 2 / (n + 1)
            p_c = (1 - c_c) * p_c + h_s * np.sqrt(c_c * (2 - c_c) * mu_eff) * y_w
            C = (1 - c_1 - c_mu + (1 - h_s) * c_1 * c_c * (2 - c_c)) * C + c_1 * np.outer(p_c, p_c) + c_mu * (y_sel.T * weights) @ y_sel
            sigma *= np.exp(min(1.0, c_s / d_s * (np.linalg.norm(p_s) / chi_n - 1)))
            if generation % eigen_interval == 0:
                C = np.triu(C) + np.triu(C, 1).T
                eigenvalues, B = np.linalg.eigh(C)
                D = np.sqrt(np.maximum(eigenvalues, 1e-20))
            best_history.append(fitness[order[0]])
            recent = best_history[-tol_window:]
            stagnated = len(best_history) >= tol_window and max(recent) - min(recent) < 1e-12
            if stagnated or sigma * np.max(D) < 1e-12 or sigma * np.max(D) > 1e3 * np.max(span) or np.max(D) > 1e7 * np.min(D):
                break
        restart += 1
 
 
def create_problem(fid: int):
    # Declaration of problems to be tested.
    problem = get_problem(fid, dimension=dimension, instance=1, problem_class=ProblemClass.BBOB)
 
    # Create default logger compatible with IOHanalyzer
    # `root` indicates where the output files are stored.
    # `folder_name` is the name of the folder containing all output. You should compress the folder 'run' and upload it to IOHanalyzer.
    l = logger.Analyzer(
        root="data",  # the working directory in which a folder named `folder_name` (the next argument) will be created to store data
        folder_name="run",  # the folder name to which the raw performance data will be stored
        algorithm_name="evolution strategy",  # name of your algorithm
        algorithm_info="Practical assignment part2 of the EA course",
    )
    # attach the logger to the problem
    problem.attach_logger(l)
    return problem, l
 
 
if __name__ == "__main__":
    # this how you run your algorithm with 20 repetitions/independent run
    F23, _logger = create_problem(23)
    for run in range(20): 
        s5007216_s3981282_ES(F23)
        F23.reset() # it is necessary to reset the problem after each independent run
    _logger.close() # after all runs, it is necessary to close the logger to make sure all data are written to the folder
    np.random.seed(42)
    l = logger.Analyzer(
        root="data",
        folder_name="bbob",
        algorithm_name="evolution strategy",
        algorithm_info="Practical assignment part2 of the EA course",
    )
    for dimension in [2, 5, 20]:
        budget = 10000 * dimension
        for fid in range(1, 25):
            for instance in range(1, 26):
                problem = get_problem(fid, dimension=dimension, instance=instance, problem_class=ProblemClass.BBOB)
                problem.attach_logger(l)
                s5007216_s3981282_ES(problem)
                problem.reset()
                problem.detach_logger()
            print(f"F{fid} {dimension}D done")
    l.close()
 
