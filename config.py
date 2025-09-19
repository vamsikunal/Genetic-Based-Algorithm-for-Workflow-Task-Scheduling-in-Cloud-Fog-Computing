import json
import numpy as np

def load_config(config_path='config.json'):
    """
    Loads configuration from a JSON file, processes it, and returns parameters.
    """
    with open(config_path, 'r') as f:
        config = json.load(f)

    # --- Load Workflow Parameters ---
    wp = config['workflow_params']
    n = wp['n']
    p = wp['p']
    # JSON keys are strings, convert them back to integers for DAG and predecessors
    dag = {int(k): v for k, v in wp['dag'].items()}
    predecessors = {int(k): v for k, v in wp['predecessors'].items()}
    # Convert lists from JSON back to NumPy arrays
    W = np.array(wp['W'])
    C = np.array(wp['C'])
    
    # --- Load GA Parameters ---
    gp = config['ga_params']
    pop_size = gp['pop_size']
    elite_size = gp['elite_size']
    iterations = gp['iterations']
    mutation_rate = gp['mutation_rate']

    return (n, p, dag, predecessors, W, C, 
            pop_size, elite_size, iterations, mutation_rate)

# Load the configuration when this module is imported
(n, p, dag, predecessors, W, C, 
 pop_size, elite_size, iterations, mutation_rate) = load_config()