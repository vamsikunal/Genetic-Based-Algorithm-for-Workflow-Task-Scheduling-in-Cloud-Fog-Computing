import numpy as np
from typing import List, Tuple
from encoding import Encoder
import functools


class InitialPopulation:
    """
    Implements Algorithm 3: Initial Population.
    Creates the first generation of chromosomes, including a mix of random
    solutions and one high-quality seed solution from the HEFT algorithm.
    """
    def __init__(self, pop_size: int, n: int, p: int, W: np.ndarray, C: np.ndarray, 
                 dag: dict, predecessors: dict, encoder: Encoder):
        """
        Initializes the population generator.
        
        Args:
            pop_size (int): The total size of the population.
            n (int): The number of tasks.
            p (int): The number of processing units.
            W (np.ndarray): Computation cost matrix.
            C (np.ndarray): Communication cost matrix.
            dag (Dict): DAG successor structure.
            predecessors (Dict): DAG predecessor structure.
            encoder (Encoder): An instance of the Encoder class.
        """
        self.pop_size = pop_size
        self.n = n
        self.p = p
        self.W = W
        self.C = C
        self.dag = dag
        self.predecessors = predecessors
        self.encoder = encoder

    def _create_heft_seed(self) -> np.ndarray:
        """
        Creates a high-quality seed chromosome using the HEFT algorithm.
        The process involves:
        1. Running HEFT to get a static schedule (task order and unit mapping).
        2. Reverse-engineering a chromosome that would produce this schedule.
        """
        # --- Part 1: HEFT Algorithm ---

        # 1a. Calculate upward ranks for all tasks
        avg_W = np.mean(self.W, axis=1)
        
        @functools.lru_cache(maxsize=None)
        def calculate_rank(task_id):
            successors = self.dag[task_id]
            if not successors:
                return avg_W[task_id]
            
            max_succ_rank = 0
            for succ_id in successors:
                # Note: HEFT typically uses average communication cost.
                # Since C can be sparse, we use the defined value if it exists.
                avg_comm = self.C[task_id, succ_id] if self.C[task_id, succ_id] > 0 else 0
                rank = avg_comm + calculate_rank(succ_id)
                if rank > max_succ_rank:
                    max_succ_rank = rank
            
            return avg_W[task_id] + max_succ_rank

        ranks = [calculate_rank(i) for i in range(self.n)]
        task_priority_list = np.argsort(ranks)[::-1] # Sort descending by rank

        # 1b. Schedule tasks based on priority, assigning to unit with min EFT
        heft_schedule = {}
        heft_task_order = []
        actual_finish_times = {}
        unit_available_times = np.zeros(self.p)

        for task_id in task_priority_list:
            min_eft = float('inf')
            best_unit = -1

            for unit_id in range(self.p):
                # Calculate EST on this unit
                est = unit_available_times[unit_id]
                max_parent_finish_time = 0
                for parent_id in self.predecessors[task_id]:
                    parent_unit = heft_schedule[parent_id]
                    comm_time = 0 if parent_unit == unit_id else self.C[parent_id, task_id]
                    ready_time = actual_finish_times[parent_id] + comm_time
                    if ready_time > max_parent_finish_time:
                        max_parent_finish_time = ready_time
                
                est = max(est, max_parent_finish_time)
                eft = est + self.W[task_id, unit_id]
                
                if eft < min_eft:
                    min_eft = eft
                    best_unit = unit_id
            
            heft_schedule[task_id] = best_unit
            heft_task_order.append(task_id)
            actual_finish_times[task_id] = min_eft
            unit_available_times[best_unit] = min_eft
            
        # --- Part 2: Reverse-Encode HEFT schedule into a Chromosome ---
        heft_task_genes = np.zeros(self.n)
        heft_unit_genes = np.zeros(self.n)
        
        # Simulate R2GA decoding to find genes that produce the HEFT task order
        entry_tasks = {t for t, p in self.predecessors.items() if not p}
        cts = set(entry_tasks)
        temp_schedule_check = {}

        for i, task_id in enumerate(heft_task_order):
            sorted_cts = sorted(list(cts))
            task_index_in_cts = sorted_cts.index(task_id)
            
            # Find a gene that would select this index
            gene_val = (task_index_in_cts + 0.5) / len(sorted_cts)
            heft_task_genes[i] = gene_val
            
            # Update CTS for next iteration
            cts.remove(task_id)
            temp_schedule_check[task_id] = True
            for succ_id in self.dag[task_id]:
                if all(p in temp_schedule_check for p in self.predecessors[succ_id]):
                    cts.add(succ_id)

        # Find genes for the unit assignments
        for i, task_id in enumerate(heft_task_order):
            unit_id = heft_schedule[task_id]
            heft_unit_genes[i] = (unit_id + 0.5) / self.p
            
        return np.concatenate([heft_task_genes, heft_unit_genes])


    def initialize_population(self) -> List[np.ndarray]:
        """
        Generates the initial population of chromosomes.
        """
        population = []
        
        # 1. Generate (pop_size - 1) random chromosomes
        for _ in range(self.pop_size - 1):
            population.append(self.encoder.encode_chromosome())
            
        # 2. Add the HEFT-seeded chromosome
        heft_seed = self._create_heft_seed()
        population.append(heft_seed)
        
        return population

class Selector:
    """
    Implements Algorithm 4: Selection Operator.
    Uses an elite strategy to select the best-performing chromosomes
    from the current population to carry over to the next generation.
    """
    def __init__(self, elite_size: int):
        """
        Initializes the selection operator.
        
        Args:
            elite_size (int): The number of top chromosomes to select as elites.
        """
        if elite_size < 1:
            raise ValueError("Elite size must be at least 1.")
        self.elite_size = elite_size

    def select(self, population: List[np.ndarray], fitness_scores: List[float]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Selects elites from the population based on their fitness scores.
        
        Args:
            population (List[np.ndarray]): The current population of chromosomes.
            fitness_scores (List[float]): A list of makespan values for each chromosome.
                                         Lower is better.
                                         
        Returns:
            Tuple[List[np.ndarray], List[np.ndarray]]: A tuple containing two lists:
                                                       the elite chromosomes and the non-elite chromosomes.
        """
        if len(population) <= self.elite_size:
            raise ValueError("Population size cannot be less than or equal to elite size.")

        # Get the indices that would sort the fitness_scores in ascending order
        sorted_indices = np.argsort(fitness_scores)
        
        # Arrange the population according to the sorted indices
        sorted_population = [population[i] for i in sorted_indices]
        
        # Split the sorted population into elites and non-elites
        elites = sorted_population[:self.elite_size]
        non_elites = sorted_population[self.elite_size:]
        
        return elites, non_elites


if __name__ == '__main__':
    # --- Example Usage ---
    # This block demonstrates how to use both classes in this file.
    
    # --- 1. InitialPopulation Demonstration ---
    pop_size_demo = 10
    num_tasks_demo = 8
    encoder_demo = Encoder(n=num_tasks_demo)
    
    initializer = InitialPopulation(pop_size_demo, num_tasks_demo, encoder_demo)
    initial_pop = initializer.initialize_population()
    
    print(f"--- InitialPopulation Class Demonstration ---")
    print(f"Successfully generated an initial population of size: {len(initial_pop)}")
    print("First chromosome in population:")
    print(initial_pop[0])
    
    # --- 2. Selector Demonstration ---
    elite_size_demo = 2
    
    # Generate dummy fitness scores (e.g., random makespans) for the demo population
    dummy_fitness = np.random.uniform(50, 150, size=pop_size_demo).tolist()
    
    selector = Selector(elite_size=elite_size_demo)
    selected_elites, selected_non_elites = selector.select(initial_pop, dummy_fitness)
    
    print(f"\n--- Selector Class Demonstration ---")
    print(f"Population Size: {len(initial_pop)}, Elite Size: {elite_size_demo}")
    print(f"Selected {len(selected_elites)} elites and {len(selected_non_elites)} non-elites.")
    
    # Verify the selection was correct
    sorted_dummy_fitness = sorted(dummy_fitness)
    print("\nOriginal Dummy Fitness Scores (sorted):")
    print(np.round(sorted_dummy_fitness, 2))
    
    # We can't directly check the elites against the fitness values without the full
    # fitness calculation, but we can confirm the counts are correct.
    print(f"\nNumber of elites returned: {len(selected_elites)}")
    assert len(selected_elites) == elite_size_demo
    assert len(selected_non_elites) == pop_size_demo - elite_size_demo
    print("Selection successful.")