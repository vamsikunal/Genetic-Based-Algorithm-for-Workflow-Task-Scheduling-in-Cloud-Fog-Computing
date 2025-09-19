import numpy as np

# Import the algorithm classes from their correct files.
from encoding import Encoder
from decoding import Decoder
from evolutionary_operators import InitialPopulation, Selector
from genetic_operators import Crossover, Mutator


def calculate_fitness(chromosome, dag, predecessors, W, C, n, p):
    """
    Helper function to calculate the makespan (fitness) of a single chromosome.
    Lower makespan is better fitness.
    """
    decoder = Decoder(dag, predecessors, W, C, n, p)
    schedule = decoder.decode(chromosome)
    
    # Simulation logic to calculate makespan from the schedule
    actual_finish_times = {}
    unit_available_times = np.zeros(p)

    # We need to process tasks in a valid topological order for simulation
    scheduled_tasks = list(schedule.keys())
    
    # A simple way to get a topological order is to process tasks whose predecessors are met
    processed_count = 0
    processed_tasks = set()

    while processed_count < n:
        for task_id in scheduled_tasks:
            if task_id in processed_tasks:
                continue

            # Check if all predecessors have been processed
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
    Main function to run the R2GA algorithm.
    """
    # [cite_start]1. PROBLEM DEFINITION (Based on the paper's example [cite: 734, 756, 758])
    # Number of tasks and processing units
    n = 8  # 8 tasks (t0 to t7) [cite: 755]
    p = 3  # 3 units (u1, u2, u3) [cite: 758]

    # [cite_start]DAG structure: {task_id: [successor_ids]} [cite: 755]
    dag = {
        0: [1, 2, 3, 4], 1: [5], 2: [5], 3: [5, 6], 
        4: [6], 5: [7], 6: [7], 7: []
    }
    
    # Predecessor list: {task_id: [predecessor_ids]}
    predecessors = {
        0: [], 1: [0], 2: [0], 3: [0], 4: [0], 
        5: [1, 2, 3], 6: [3, 4], 7: [5, 6]
    }

    # [cite_start]Computation time matrix W (rows: tasks, cols: units) [cite: 758]
    W = np.array([
        [11, 13, 9], [10, 15, 11], [9, 12, 14], [11, 16, 10],
        [15, 11, 19], [12, 9, 5], [10, 14, 13], [11, 15, 10]
    ])

    # [cite_start]Communication time matrix C (edge weights from Fig. 1) [cite: 734]
    C = np.zeros((n, n))
    C[0, 1], C[0, 2], C[0, 3], C[0, 4] = 11, 17, 14, 11
    C[1, 5], C[2, 5], C[3, 6], C[4, 6] = 13, 10, 13, 27
    C[5, 7], C[3, 5], C[6, 7] = 21, 19, 13

    # 2. GA PARAMETERS
    pop_size = 50
    elite_size = 5
    iterations = 200
    mutation_rate = 0.1 

    # 3. INSTANTIATE ALGORITHM CLASSES
    encoder = Encoder(n)
    # NEW CORRECT LINE
    initializer = InitialPopulation(pop_size, n, p, W, C, dag, predecessors, encoder)
    selector = Selector(elite_size)
    crossover_op = Crossover(n)
    mutator = Mutator(n, mutation_rate)

    # 4. MAIN R2GA LOOP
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

    # 5. FINAL RESULT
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