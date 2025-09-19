import numpy as np

class Encoder:
    """
    Implements Algorithm 1: Encoding.
    Creates a chromosome representing a potential solution.
    A chromosome is a 2n-length array of random real numbers between 0 and 1.
    """
    def __init__(self, n: int):
        """
        Initializes the Encoder with the number of tasks.
        
        Args:
            n (int): The total number of tasks in the workflow.
        """
        if n <= 0:
            raise ValueError("Number of tasks (n) must be positive.")
        self.n = n
        self.chromosome_length = 2 * n

    def encode_chromosome(self) -> np.ndarray:
        """
        Generates a single random chromosome.
        
        The first half of the chromosome is for the task sequence,
        and the second half is for the unit sequence.
        
        Returns:
            np.ndarray: A 1D NumPy array of length 2n with random floats [0, 1).
        """
        # Generate 2n random real numbers uniformly distributed in [0, 1)
        chromosome = np.random.rand(self.chromosome_length)
        return chromosome


if __name__ == '__main__':
    # --- Example Usage ---
    # This block will only run if you execute this file directly.
    # It demonstrates how to use the Encoder class.
    
    num_tasks = 8
    
    # 1. Create an instance of the Encoder
    encoder = Encoder(n=num_tasks)
    
    # 2. Generate a single chromosome
    new_chromosome = encoder.encode_chromosome()
    
    print(f"--- Encoder Class Demonstration (for n={num_tasks}) ---")
    print(f"Generated Chromosome (Length: {len(new_chromosome)}):")
    print(new_chromosome)
    
    task_part = new_chromosome[:num_tasks]
    unit_part = new_chromosome[num_tasks:]
    
    print("\nTask Sequence Part:")
    print(task_part)
    
    print("\nUnit Sequence Part:")
    print(unit_part)