import numpy as np
import random
from typing import List, Tuple

class Crossover:
    """
    Implements Algorithm 5: Crossover Operator.
    Creates new offspring by combining pairs of parent chromosomes.
    """
    def __init__(self, n: int):
        """
        Initializes the crossover operator.
        
        Args:
            n (int): The number of tasks.
        """
        self.n = n
        self.chromosome_length = 2 * n

    def crossover_pair(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Performs two-point crossover on a single pair of parents.
        
        A continuous segment of genes is swapped between the two parents.
        
        Args:
            parent1 (np.ndarray): The first parent chromosome.
            parent2 (np.ndarray): The second parent chromosome.
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Two new offspring chromosomes.
        """
        # Create copies to avoid modifying the original parents
        offspring1 = parent1.copy()
        offspring2 = parent2.copy()
        
        # Select two random crossover points, ensuring p1 < p2
        p1 = random.randint(0, self.chromosome_length - 2)
        p2 = random.randint(p1 + 1, self.chromosome_length - 1)
        
        # Swap the segment between the two points
        segment1 = offspring1[p1:p2]
        segment2 = offspring2[p1:p2]
        
        offspring1[p1:p2] = segment2
        offspring2[p1:p2] = segment1
        
        return offspring1, offspring2

    def crossover_population(self, non_elites: List[np.ndarray]) -> List[np.ndarray]:
        """
        Applies crossover to the entire non-elite population.
        
        Args:
            non_elites (List[np.ndarray]): The list of non-elite parent chromosomes.
            
        Returns:
            List[np.ndarray]: A new list of offspring chromosomes.
        """
        offspring = []
        
        # Shuffle non-elites to create random parent pairings
        random.shuffle(non_elites)
        
        for i in range(0, len(non_elites), 2):
            parent1 = non_elites[i]
            # If there's an odd number of parents, the last one might not have a pair
            if i + 1 < len(non_elites):
                parent2 = non_elites[i+1]
                offspring1, offspring2 = self.crossover_pair(parent1, parent2)
                offspring.extend([offspring1, offspring2])
            else:
                # Pass the last single parent through without crossover
                offspring.append(parent1)
                
        return offspring


class Mutator:
    """
    Implements Algorithm 6: Mutation Operator.
    Introduces random changes into chromosomes to maintain genetic diversity.
    """
    def __init__(self, n: int, mutation_rate: float):
        """
        Initializes the mutation operator.
        
        Args:
            n (int): The number of tasks.
            mutation_rate (float): The probability (0.0 to 1.0) that a chromosome will be mutated.
        """
        self.n = n
        self.mutation_rate = mutation_rate

    def mutate_chromosome(self, chromosome: np.ndarray) -> np.ndarray:
        """
        Performs two-point mutation on a single chromosome.
        
        One gene in the task part and one in the unit part are replaced
        with new random numbers.
        
        Args:
            chromosome (np.ndarray): The chromosome to mutate.
            
        Returns:
            np.ndarray: The mutated chromosome.
        """
        mutated_chromosome = chromosome.copy()
        
        # 1. Select a random mutation point in the task sequence part
        task_mutation_point = random.randint(0, self.n - 1)
        
        # 2. Select a random mutation point in the unit sequence part
        unit_mutation_point = random.randint(self.n, 2 * self.n - 1)
        
        # 3. Replace the genes at these points with new random numbers
        mutated_chromosome[task_mutation_point] = random.random()
        mutated_chromosome[unit_mutation_point] = random.random()
        
        return mutated_chromosome

    def mutate_population(self, offspring: List[np.ndarray]) -> List[np.ndarray]:
        """
        Applies mutation to a population of offspring chromosomes.
        
        Args:
            offspring (List[np.ndarray]): A list of chromosomes to potentially mutate.
            
        Returns:
            List[np.ndarray]: The population after mutation has been applied.
        """
        mutated_population = []
        for chromosome in offspring:
            if random.random() < self.mutation_rate:
                mutated_population.append(self.mutate_chromosome(chromosome))
            else:
                mutated_population.append(chromosome)
        return mutated_population


if __name__ == '__main__':
    # --- Example Usage ---
    
    num_tasks_demo = 8
    
    # --- 1. Crossover Demonstration ---
    parent_a = np.round(np.random.rand(16), 2)
    parent_b = np.round(np.random.rand(16), 2)
    
    crossover_op_demo = Crossover(n=num_tasks_demo)
    offspring_a, offspring_b = crossover_op_demo.crossover_pair(parent_a, parent_b)
    
    print(f"--- Crossover Class Demonstration ---")
    print(f"Parent A:    {parent_a}")
    print(f"Parent B:    {parent_b}")
    print(f"Offspring A: {offspring_a}")
    print(f"Offspring B: {offspring_b}")

    # --- 2. Mutator Demonstration ---
    chromosome_to_mutate = np.round(np.random.rand(16), 2)
    
    # Using a high mutation rate for demonstration purposes
    mutator_op_demo = Mutator(n=num_tasks_demo, mutation_rate=1.0)
    mutated_chrom = mutator_op_demo.mutate_chromosome(chromosome_to_mutate)

    print(f"\n--- Mutator Class Demonstration ---")
    print(f"Original Chromosome:  {chromosome_to_mutate}")
    print(f"Mutated Chromosome:   {mutated_chrom}")
    
    # Find the indices where the values are different to prove mutation occurred
    diff_indices = np.where(chromosome_to_mutate != mutated_chrom)[0]
    print(f"Mutation occurred at indices: {diff_indices.tolist()}")