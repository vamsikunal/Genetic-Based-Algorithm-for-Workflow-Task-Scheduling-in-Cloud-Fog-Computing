# R²GA: Python Implementation for Workflow Scheduling

This repository contains a Python implementation of the **Real Relative Encoding Genetic Algorithm (R²GA)** for solving the workflow scheduling problem in heterogeneous systems, based on the paper by Jiang et al.

---

## About the Algorithm 🤖

The R²GA is a novel meta-heuristic that uses a genetic algorithm to find near-optimal schedules for workflows represented as **Directed Acyclic Graphs (DAGs)**. Its key innovation is a unique encoding and decoding mechanism that ensures all task dependencies are respected.

-   **Encoding**: A potential solution (chromosome) is represented as a simple array of random real numbers.
-   **Decoding**: An intelligent decoder translates this chromosome into a valid schedule by using a dynamic **Candidate Task Set (CTS)**, which contains all tasks currently available for execution.

This approach simplifies the genetic operators (crossover and mutation) and allows for an efficient and robust exploration of the solution space.

---

## Key Features ✨

-   Full Python implementation of all 6 core algorithms described in the paper.
-   Includes the **HEFT (Heterogeneous Earliest-Finish-Time)** algorithm to create a high-quality seed for the initial population.
-   Uses the sample workflow (8 tasks, 3 units) from the paper for direct demonstration and validation.
-   Modular, class-based structure for clarity and extensibility.

---

## File Structure 📂

The project is organized into five Python files:

-   `main.py`: The main entry point. Defines the problem, sets GA parameters, and runs the evolutionary loop.
-   `encoding.py`: Contains the `Encoder` class (**Algorithm 1**) for creating chromosomes.
-   `decoding.py`: Contains the `Decoder` class (**Algorithm 2**) for translating chromosomes into valid schedules.
-   `evolutionary_operators.py`: Contains the `InitialPopulation` (**Algorithm 3**) and `Selector` (**Algorithm 4**) classes.
-   `genetic_operators.py`: Contains the `Crossover` (**Algorithm 5**) and `Mutator` (**Algorithm 6**) classes.

---

## How to Run 🚀

1.  **Prerequisites**: Ensure you have Python 3 and NumPy installed.
    ```sh
    pip install numpy
    ```

2.  **Execution**: Place all `.py` files in the same directory and run the main script from your terminal.
    ```sh
    python main.py
    ```
    The script will print the progress of the optimization and output the best schedule and its makespan upon completion.

---

## Based On

This implementation is based on the following research paper:

> J. Jiang, Z. Sun, R. Lu, L. Pan, and Z. Peng, "Real Relative Encoding Genetic Algorithm for Workflow Scheduling in Heterogeneous Distributed Computing Systems," in *IEEE Transactions on Parallel and Distributed Systems*, vol. 36, no. 1, pp. 1-14, Jan. 2025, doi: 10.1109/TPDS.2024.3492210.