# Task Scheduling Optimization

This repository contains the implementation of a quantum-inspired tensor network approach for task scheduling optimization in industrial plants, as described in the paper ["Task Scheduling Optimization from a Tensor Network Perspective"](https://arxiv.org/abs/2311.10433). There is an interactive version at Streamlit [https://task-scheduler-with-tensor-networks.streamlit.app/](https://task-scheduler-with-tensor-networks.streamlit.app/).

## Overview

The project implements a novel method for optimizing task scheduling using quantum-inspired tensor network technology. It finds optimal combinations of tasks on a set of machines while satisfying given constraints, without evaluating all possible combinations. The method simulates a quantum system, performs imaginary time evolution, and applies projections to satisfy constraints.

## Project Structure

- `app.py` - Main Streamlit application for running the optimization
- `optimizer.py` - Core implementation of the tensor network optimization algorithm
- `genetic_algorithm.py` - Implementation of the genetic algorithm for improved scalability
- `auxiliar_functions.py` - Helper functions used across the project
- `rule_process.py` - Implementation of constraint processing and rule handling
- `task_scheduling_tests.ipynb` - Jupyter notebook with tests and examples
- `figures/` - Directory containing performance and scaling plots
- `results/` - Directory storing optimization results in NumPy format

## Key Features

- Quantum-inspired tensor network optimization
- Improved scalability through:
  - Condensation methods
  - Iterative algorithm
  - Genetic algorithm integration
- Direct constraint handling
- Performance visualization and analysis

## Installation and first use

This repository is frozen during manuscript review; see [maintenance](MAINTENANCE.md).
The following procedures clarify the existing implementation without changing
the algorithm, dependencies, notebooks or historical results.

[Install the application](#install-the-application) · [Local demo](#local-demo) · [Research notebook](#research-notebook) · [Readiness checks](#readiness-checks).

### Install the application

Use Git and Python 3.12 (the existing CI matrix version). Start from a parent
directory for a fresh checkout. The application's dependency declaration is
`requirements.txt`; do not replace it with an older list or upgrade the repository
as part of reproduction.

Windows PowerShell:

```powershell
git clone https://github.com/DOKOS-TAYOS/Task_Scheduler_with_Tensor_Networks.git
cd Task_Scheduler_with_Tensor_Networks
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Linux/Bash:

```bash
git clone https://github.com/DOKOS-TAYOS/Task_Scheduler_with_Tensor_Networks.git
cd Task_Scheduler_with_Tensor_Networks
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
```

Stop if installation or dependency checks fail. The following instructions
assume the checkout root. The manifest includes Streamlit, NumPy, TensorNetwork, pandas and Matplotlib.
The linked hosted demo has not been independently checked for availability.

### Local demo

With the application environment installed, launch Streamlit from the root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

```bash
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

Open the local address printed by Streamlit (normally http://localhost:8501).
Choose a small synthetic example, with four machines and four tasks per machine. Generate Random Instance Times, review the times, keep constraints empty for an initial check or enter a small valid set, then press Optimize. Inspect the displayed schedule and constraint-satisfaction status. A failed heuristic does not establish infeasibility.
Do not treat this demonstration as proof of the paper's scaling results.
Stop the server with Ctrl+C.

### Research notebook

The notebook and the application are distinct entry points. From the
checkout root, prepare a separate notebook environment; it need not share
the application's dependencies. Use the existing project requirements plus Jupyter.
These are candidate reproduction commands, not a fully locked historical
environment.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv-notebook
.\.venv-notebook\Scripts\python.exe -m pip install -r requirements.txt notebook
.\.venv-notebook\Scripts\python.exe -m pip check
.\.venv-notebook\Scripts\python.exe -m notebook task_scheduling_tests.ipynb
```

Linux/Bash:

```bash
python3.12 -m venv .venv-notebook
.venv-notebook/bin/python -m pip install -r requirements.txt notebook
.venv-notebook/bin/python -m pip check
.venv-notebook/bin/python -m notebook task_scheduling_tests.ipynb
```

Select the notebook environment's kernel and review the cells in order.
Start with a small example rather than a full benchmark. Preserve the
versioned notebooks, figures and results; save any new measurements in a
separate copy and fresh output location. Record the source revision, resolved
versions, inputs, parameters and seeds. Stop Jupyter with Ctrl+C.

### Readiness checks

For developers, install the existing development requirements into the
application environment and run the repository's tests:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

The instructions were checked against paths, dependency declarations, app
controls and CI configuration. A fresh installation, interactive test and
full notebook reproduction have not been independently executed for this
documentation change.

## Results

The `figures/` directory contains various performance plots:
- Scaling analysis with different parameters
- Success rate evaluations
- Performance comparisons
- Constraint satisfaction metrics

Raw numerical results are stored in the `results/` directory as NumPy arrays.

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{ali2024taskschedulingoptimizationtensor,
      title={Task Scheduling Optimization from a Tensor Network Perspective}, 
      author={Alejandro Mata Ali and Iñigo Perez Delgado and Beatriz García Markaida and Aitor Moreno Fdez. de Leceta},
      year={2024},
      eprint={2311.10433},
      archivePrefix={arXiv},
      primaryClass={quant-ph},
      url={https://arxiv.org/abs/2311.10433}, 
}
```

## License

**Software / source code** in this repository is released under the
[MIT License](LICENSE).

**Paper / preprint PDF** bundled in this repository
(`Task_Scheduling_Optimization_with_Direct_Constraints_from_a_Tensor_Network_Perspective.pdf`,
[arXiv:2311.10433](https://arxiv.org/abs/2311.10433)) is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), not MIT.

See [NOTICE](NOTICE) for the full license-scope statement and funding
acknowledgment, [THIRD_PARTY.md](THIRD_PARTY.md) for third-party
dependency notices, and [CITATION.cff](CITATION.cff) for citation metadata.