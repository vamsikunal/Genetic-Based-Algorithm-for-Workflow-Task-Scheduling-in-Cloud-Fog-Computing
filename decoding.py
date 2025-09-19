import numpy as np
from typing import Dict, List, Set

class Decoder:
    """
    Implements Algorithm 2: Decoding.
    Translates a chromosome into a valid schedule (task-to-unit mapping)
    by respecting the workflow's precedence constraints (DAG).
    """
    def __init__(self, dag: Dict[int, List[int]], predecessors: Dict[int, List[int]], 
                 W: np.ndarray, C: np.ndarray, n: int, p: int):
        """
        Initializes the Decoder with the static workflow and system information.
        
        Args:
            dag (Dict): Adjacency list for the DAG (successors).
            predecessors (Dict): List of parent tasks for each task.
            W (np.ndarray): Computation cost matrix.
            C (np.ndarray): Communication cost matrix.
            n (int): Number of tasks.
            p (int): Number of processing units.
        """
        self.dag = dag
        self.predecessors = predecessors
        self.W = W
        self.C = C
        self.n = n
        self.p = p
        
        # Find entry tasks (those with no predecessors)
        self.entry_tasks = [task for task, parents in self.predecessors.items() if not parents]

    def decode(self, chromosome: np.ndarray) -> Dict[int, int]:
        """
        Decodes a single chromosome into a task schedule.
        
        Args:
            chromosome (np.ndarray): The chromosome to decode.
            
        Returns:
            Dict[int, int]: A dictionary mapping each task_id to a unit_id.
        """
        schedule: Dict[int, int] = {}
        
        # Initialize the Candidate Task Set (CTS) with all entry tasks
        candidate_tasks: Set[int] = set(self.entry_tasks)
        
        task_genes = chromosome[:self.n]
        unit_genes = chromosome[self.n:]
        
        for i in range(self.n):
            # Sort CTS to ensure a deterministic order for selection
            sorted_candidates = sorted(list(candidate_tasks))
            
            # --- 1. Select a Task from CTS ---
            task_gene = task_genes[i]
            selection_index = int(task_gene * len(sorted_candidates))
            selected_task = sorted_candidates[selection_index]
            
            # --- 2. Assign a Unit to the Task ---
            unit_gene = unit_genes[i]
            unit_index = int(unit_gene * self.p)
            selected_unit = unit_index
            
            # --- 3. Record the assignment ---
            schedule[selected_task] = selected_unit
            
            # --- 4. Update the CTS ---
            # Remove the scheduled task
            candidate_tasks.remove(selected_task)
            
            # Add new ready tasks (successors whose parents are all scheduled)
            successors = self.dag.get(selected_task, [])
            for successor in successors:
                # Check if all parents of this successor are now in the schedule
                is_ready = all(p in schedule for p in self.predecessors[successor])
                if is_ready:
                    candidate_tasks.add(successor)
                    
        return schedule


if __name__ == '__main__':
    # --- Example Usage ---
    # This block will only run if you execute this file directly.
    # It demonstrates how to use the Decoder class.
    
    # Define a simple problem instance (same as in main.py)
    num_tasks = 8
    num_units = 3
    dag_structure = {0: [1, 2, 3, 4], 1: [5], 2: [5], 3: [6], 4: [6], 5: [7], 6: [7], 7: []}
    predecessor_structure = {0: [], 1: [0], 2: [0], 3: [0], 4: [0], 5: [1, 2], 6: [3, 4], 7: [5, 6]}
    W_matrix = np.random.rand(num_tasks, num_units) # Dummy data for demonstration
    C_matrix = np.random.rand(num_tasks, num_tasks) # Dummy data for demonstration

    # 1. Create a random chromosome to decode
    random_chromosome = np.random.rand(2 * num_tasks)
    
    # 2. Instantiate the Decoder
    decoder = Decoder(
        dag=dag_structure,
        predecessors=predecessor_structure,
        W=W_matrix,
        C=C_matrix,
        n=num_tasks,
        p=num_units
    )
    
    # 3. Decode the chromosome
    final_schedule = decoder.decode(random_chromosome)
    
    print(f"--- Decoder Class Demonstration (for n={num_tasks}) ---")
    print("\nRandom Chromosome:")
    print(random_chromosome)
    
    print("\nDecoded Schedule (Task ID -> Unit ID):")
    # Sort for consistent output
    sorted_schedule = {k: v for k, v in sorted(final_schedule.items())}
    print(sorted_schedule)
    print(f"\nSuccessfully created a schedule for all {len(final_schedule)} tasks.")