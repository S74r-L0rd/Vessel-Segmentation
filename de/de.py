"""
Differential Evolution (DE)

For each target vector x_i in the population:
  1. Mutation:  pick 3 distinct random members a, b, c (none == i)
                mutant = clip(a + F*(b - c),  lb, ub)
  2. Crossover: binomial — for each dimension j:
                    trial[j] = mutant[j]  if rand() < CR  or  j == j_rand
                               x_i[j]    otherwise
                (j_rand guarantees at least one gene from mutant)
  3. Selection: greedy — trial replaces x_i if  fitness(trial) >= fitness(x_i)

Repeat for max_iter generations. MAXIMISE fitness.

Reference:
    Storn, R. & Price, K. (1997). Differential Evolution — A Simple and
    Efficient Heuristic for Global Optimization over Continuous Spaces.
    J. Global Optimization, 11(4), 341-359.
"""

import numpy as np
import concurrent.futures

class DE:
    """
    Differential Evolution — maximises fitness_fn.

    Parameters
    ----------
    fitness_fn      : callable(theta) -> float   higher = better
    bounds          : list of (lb, ub) per dimension
    population_size : number of candidate solutions
    max_iter        : number of generations
    F               : mutation factor in [0, 2]
    CR              : crossover rate  in [0, 1]
    seed            : random seed for reproducibility
    """

    def __init__(self, fitness_fn, bounds, population_size=30, max_iter=100,
                 F=0.8, CR=0.9, seed=None):
        self.fitness_fn      = fitness_fn
        self.bounds          = np.array(bounds, dtype=float)
        self.population_size = population_size
        self.max_iter        = max_iter
        self.F  = F
        self.CR = CR
        self.rng = np.random.default_rng(seed)

    def optimise(self):
        """
        Run DE and return the best solution found.

        Returns
        -------
        best_theta   : 1-D array — best parameter vector found
        best_fitness : float     — fitness of best_theta
        history      : list of global-best fitness per generation
                       (length = max_iter + 1, first entry = initial best)

        Implementation steps:
        1. Extract lb, ub, n_dim from self.bounds
        2. Initialise population uniformly in [lb, ub]
        3. Evaluate fitness for all members
        4. Track best member; record in history
        5. For each generation:
            for each target vector x_i (index i):
                a. Choose 3 distinct random indices a, b, c  (all != i)
                b. Mutant   = clip(pop[a] + F*(pop[b] - pop[c]),  lb, ub)
                c. j_rand   = random integer in [0, n_dim)
                d. Trial    = mutant[j] if rand[j] < CR or j==j_rand
                              else x_i[j]
                e. Evaluate trial_fitness
                f. If trial_fitness >= fitness[i]: replace x_i with trial
            Append current best to history
        6. Return best, best_fitness, history
        """
        lb, ub, n_dim = self.bounds[:, 0], self.bounds[:,1], len(self.bounds)
        population = self.rng.uniform(lb, ub, size=(self.population_size, n_dim))

        fitness = np.zeros(self.population_size)
        for i in range(self.population_size):
            fitness[i] = self.fitness_fn(population[i])

        best_index = np.argmax(fitness)
        best_theta = population[best_index].copy()
        best_fitness = fitness[best_index]
        history = [best_fitness]

        for _ in range(self.max_iter):
            # --- 1. INSTANT MUTATION & CROSSOVER ---
            indices = np.zeros((self.population_size, 3), dtype=int)
            for i in range(self.population_size):
                while True:
                    abc = self.rng.choice(self.population_size, size=3, replace=False)
                    if i not in abc:
                        indices[i] = abc
                        break
                        
            a, b, c = indices[:, 0], indices[:, 1], indices[:, 2]

            mutants = np.clip(population[a] + self.F * (population[b] - population[c]), lb, ub)
            
            crossover_masks = self.rng.random((self.population_size, n_dim)) < self.CR
            j_rands = self.rng.integers(0, n_dim, size=self.population_size)
            crossover_masks[np.arange(self.population_size), j_rands] = True

            trials = np.where(crossover_masks, mutants, population)

            # --- 2. PARALLEL FITNESS EVALUATION ---
            # This evaluates your entire population at the exact same time
            # Adjust max_workers to match your CPU cores or GPU VRAM limits
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
                # list() forces the executor to resolve all threads, returning an array of scores
                trial_fitnesses = np.array(list(executor.map(self.fitness_fn, trials)))

            # --- 3. VECTORIZED POPULATION UPDATE ---
            better_mask = trial_fitnesses >= fitness
            
            population[better_mask] = trials[better_mask]
            fitness[better_mask] = trial_fitnesses[better_mask]

            best_idx = np.argmax(fitness)
            if fitness[best_idx] > best_fitness:
                best_fitness = fitness[best_idx]
                best_theta = population[best_idx].copy()

            history.append(best_fitness)
        return best_theta, best_fitness, history


    @property
    def n_evals(self):
        return self.population_size * (self.max_iter + 1)