import numpy as np

# Import classes from other files
from encoding import Encoder
from decoding import Decoder
from evolutionary_operators import InitialPopulation, Selector
from genetic_operators import Crossover, Mutator

# Import all parameters from the config loader
from config import (n, p, dag, predecessors, W, C, 
                    pop_size, elite_size, iterations, mutation_rate)


def calculate_fitness(chromosome, dag, predecessors, W, C, n, p):
    """
    Helper function to calculate the makespan (fitness) of a single chromosome.
    Lower makespan is better fitness.
    """
    decoder = Decoder(dag, predecessors, W, C, n, p)
    schedule = decoder.decode(chromosome)
    
    actual_finish_times = {}
    unit_available_times = np.zeros(p)

    processed_count = 0
    processed_tasks = set()

    while processed_count < n:
        for task_id in list(schedule.keys()):
            if task_id in processed_tasks:
                continue

            if all(p_id in processed_tasks for p_id in predecessors[task_id]):
                unit_id = schedule[task_id]
                
                start_time = unit_available_times[unit_id]
                
                max_parent_finish_time = 0
                if predecessors[task_id]:
                    for parent_id in predecessors[task_id]:
                        parent_unit = schedule[parent_id]
                        parent_finish_time = actual_finish_times[parent_id]
                        
                        communication_time = 0
                        if parent_unit != unit_id:
                            communication_time = C[parent_id, task_id]
                        
                        ready_time = parent_finish_time + communication_time
                        if ready_time > max_parent_finish_time:
                            max_parent_finish_time = ready_time
                
                start_time = max(start_time, max_parent_finish_time)
                
                computation_time = W[task_id, unit_id]
                finish_time = start_time + computation_time
                
                actual_finish_times[task_id] = finish_time
                unit_available_times[unit_id] = finish_time
                
                processed_tasks.add(task_id)
                processed_count += 1
    
    return max(actual_finish_times.values())


def main():
    """
    Main function to run the R2GA algorithm using parameters from config.
    """
    # INSTANTIATE ALGORITHM CLASSES
    encoder = Encoder(n)
    initializer = InitialPopulation(pop_size, n, p, W, C, dag, predecessors, encoder)
    selector = Selector(elite_size)
    crossover_op = Crossover(n)
    mutator = Mutator(n, mutation_rate)

    # MAIN R2GA LOOP
    print("Initializing population...")
    population = initializer.initialize_population()
    
    print(f"Running R2GA for {iterations} iterations...")
    for i in range(iterations):
        fitness_scores = [calculate_fitness(chrom, dag, predecessors, W, C, n, p) for chrom in population]
        elites, non_elites = selector.select(population, fitness_scores)
        offspring = crossover_op.crossover_population(non_elites)
        mutated_offspring = mutator.mutate_population(offspring)
        population = elites + mutated_offspring

        if (i + 1) % 20 == 0:
            best_fitness = min(fitness_scores)
            print(f"Iteration {i+1}/{iterations}, Best Makespan: {best_fitness:.2f}")

    # FINAL RESULT
    final_fitness_scores = [calculate_fitness(chrom, dag, predecessors, W, C, n, p) for chrom in population]
    best_chromosome_index = np.argmin(final_fitness_scores)
    best_chromosome = population[best_chromosome_index]
    best_makespan = final_fitness_scores[best_chromosome_index]
    
    decoder = Decoder(dag, predecessors, W, C, n, p)
    best_schedule = decoder.decode(best_chromosome)

    print("\n--- R2GA Finished ---")
    print(f"Best Makespan Found: {best_makespan}")
    print("Best Schedule (Task -> Unit):")
    formatted_schedule = {f"t{task_id}": f"u{unit_id + 1}" for task_id, unit_id in best_schedule.items()}
    print(formatted_schedule)


if __name__ == "__main__":
    main()