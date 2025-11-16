# CLAUDE.md - AI Assistant Guide for Iris Codebase

**Version:** 1.0
**Last Updated:** November 16, 2025
**Target:** AI assistants (Claude, GPT, etc.) working with the Iris repository

---

## Table of Contents

1. [Quick Reference](#1-quick-reference)
2. [Codebase Architecture](#2-codebase-architecture)
3. [Core Concepts](#3-core-concepts)
4. [Development Workflows](#4-development-workflows)
5. [Code Conventions](#5-code-conventions)
6. [Testing Guidelines](#6-testing-guidelines)
7. [Common Tasks](#7-common-tasks)
8. [Troubleshooting](#8-troubleshooting)
9. [File Location Guide](#9-file-location-guide)
10. [Dependencies](#10-dependencies)

---

## 1. Quick Reference

### What is Iris?

Iris is a **distributed blackbox optimization library** from Google DeepMind. It enables:
- Training neural networks without gradients (evolutionary methods)
- Large-scale reinforcement learning with 100+ parallel workers
- Neural architecture search
- Meta-learning and quality diversity optimization

### Key Statistics
- **Language:** Python 3.10+
- **Files:** 107 Python files
- **Tests:** 42 test files
- **Version:** 0.0.1.alpha
- **License:** Apache 2.0

### Essential Commands

```bash
# Install core package
pip install -e .

# Install with RL dependencies
pip install -e .[rl]

# Install all optional dependencies
pip install -e .[all]

# Run tests
pytest -n auto iris/coordinator_test.py
pytest -n auto iris/coordinator_rl_test.py

# Run specific test file
pytest iris/algorithms/ars_algorithm_test.py

# Launch optimization
python3 -m launch \
  --lp_launch_type=local_mp \
  --experiment_name=iris_example \
  --config=configs/simple_example_config.py \
  --logdir=/tmp/bblog \
  --num_workers=16 \
  --num_eval_workers=10 \
  --alsologtostderr
```

### Repository Structure (High-Level)

```
iris/
├── coordinator.py           # Central orchestrator
├── launch.py                # Distributed system launcher
├── algorithms/              # 10+ optimization algorithms
├── workers/                 # 8+ evaluation worker types
├── policies/                # 15+ neural network architectures
├── configs/                 # Example configurations
└── [utils]/                 # buffer, normalizer, logger, checkpoint
```

---

## 2. Codebase Architecture

### 2.1 System Overview

Iris uses a **distributed master-worker architecture**:

```
┌─────────────────────────────────────────────────────┐
│                   Coordinator                        │
│  - Orchestrates optimization loop                   │
│  - Manages checkpointing                            │
│  - Handles async communication                      │
└────────────┬────────────────────────────────────────┘
             │
             ├──────────────┬──────────────┐
             ▼              ▼              ▼
        ┌─────────┐    ┌─────────┐   ┌─────────┐
        │Algorithm│    │Algorithm│   │Algorithm│
        │  Node   │    │  Node   │   │  Node   │
        └────┬────┘    └────┬────┘   └────┬────┘
             │              │              │
    Generates param    suggestions        │
             │              │              │
             ▼              ▼              ▼
    ┌──────────────────────────────────────────┐
    │         Worker Pool (Distributed)        │
    │  ┌────────┐  ┌────────┐  ┌────────┐     │
    │  │Worker 1│  │Worker 2│  │Worker N│     │
    │  └────────┘  └────────┘  └────────┘     │
    │  Evaluate params and return results      │
    └──────────────────────────────────────────┘
             │
             ▼
    Results fed back to Algorithm
```

### 2.2 Three-Tier Architecture

#### **Tier 1: Coordinator** (`coordinator.py`)
- **Role:** Orchestrates the entire optimization process
- **Responsibilities:**
  - Initialize algorithm and workers
  - Request parameter suggestions from algorithm
  - Distribute evaluation requests to workers
  - Collect results and feed back to algorithm
  - Handle checkpointing and evaluation
- **Key Methods:**
  - `step()`: Single optimization iteration
  - `run()`: Run full optimization loop
  - `evaluate()`: Evaluate current best parameters
  - `save()` / `restore()`: Checkpointing

#### **Tier 2: Algorithm** (`algorithms/`)
- **Role:** Generate and refine parameter suggestions
- **Base Class:** `BlackboxAlgorithm`
- **Key Methods:**
  - `initialize(state)`: Setup from initial worker state
  - `get_param_suggestions()`: Generate candidates to evaluate
  - `process_evaluations(results)`: Update algorithm with results
- **Implementations:** ARS, CMA-ES, PES, RBO, PI-ARS, ES-ENAS, PyGlove, PyRibs, etc.

#### **Tier 3: Worker** (`workers/`)
- **Role:** Evaluate parameter suggestions
- **Base Class:** `Worker`
- **Key Method:**
  - `work(params)`: Evaluate params, return `EvaluationResult`
- **Types:**
  - `SimpleWorker`: Arbitrary blackbox functions
  - `RLWorker`: RL policy evaluation
  - `MAMLWorker`: Meta-learning adaptation
  - `PyGloveWorker`: NAS evaluation
  - `MultiAgentRLWorker`: Multi-agent scenarios

### 2.3 Supporting Components

#### **Policies** (`policies/`)
- Neural network architectures for RL/NAS
- Abstract base: `BasePolicy`
- Methods: `get_action()`, `get_params()`, `set_params()`
- 15+ implementations (linear, CNN, hierarchical, JAX, etc.)

#### **Utilities**
- `buffer.py`: Online statistics (Welford's algorithm)
- `normalizer.py`: Observation/action normalization
- `logger.py`: Terminal logging
- `checkpoint_util.py`: Save/load with pickle
- `video_recorder.py`: Record policy rollouts

#### **Launch System** (`launch.py`)
- Based on DeepMind's Launchpad
- Creates distributed program topology
- Supports local multiprocessing (`local_mp`) and distributed execution
- Uses Courier for RPC communication

---

## 3. Core Concepts

### 3.1 Blackbox Optimization

**Definition:** Optimize a function without access to gradients

```python
# Traditional gradient-based
params = params - learning_rate * gradient(loss)

# Blackbox (zero-order)
# 1. Generate candidate params
candidates = [params + noise for noise in perturbations]

# 2. Evaluate candidates
scores = [blackbox_function(c) for c in candidates]

# 3. Update based on scores (no gradients!)
params = update_rule(candidates, scores)
```

**When to use:**
- Function is not differentiable
- Gradient computation is too expensive
- Sim-to-real transfer (robotics)
- Architecture search
- Robust to noise/non-stationarity

### 3.2 Distributed Evaluation

**Key Insight:** Function evaluations can be parallelized

```python
# Sequential (slow)
for params in candidates:
    result = evaluate(params)  # Expensive!

# Parallel with Iris (fast)
coordinator.request_evaluations(candidates)
# Workers evaluate in parallel
results = coordinator.collect_results()
```

**Scale:** Iris supports 100+ parallel workers

### 3.3 Configuration System

Uses `ml-collections` ConfigDict for hierarchical configs:

```python
def get_config():
    return config_dict.ConfigDict(dict(
        coordinator=dict(
            save_rate=10,
            eval_rate=1,
            num_iterations=400,
        ),
        worker=dict(
            worker_class=SimpleWorker,
            worker_args={...},
        ),
        algo=dict(
            algorithm_class=AugmentedRandomSearch,
            algorithm_args={...},
        ),
    ))
```

**Three sections:**
1. `coordinator`: Orchestration settings
2. `worker`: What to evaluate and how
3. `algo`: Which optimization algorithm and its hyperparameters

### 3.4 Checkpointing

**Philosophy:** All state should be checkpointable

- **Coordinator:** Saves algorithm state + iteration count
- **Algorithm:** Must implement serializable state
- **Worker:** Initial state captured for restoration
- **Format:** Pickle (may migrate to better format)

**Usage:**
```python
coordinator.save(logdir, iteration)
coordinator.restore(checkpoint_path)
```

---

## 4. Development Workflows

### 4.1 Adding a New Algorithm

**Steps:**

1. **Create algorithm file** in `iris/algorithms/`
   ```python
   # iris/algorithms/my_algorithm.py
   from iris.algorithms import blackbox_algorithm

   class MyAlgorithm(blackbox_algorithm.BlackboxAlgorithm):
       def __init__(self, num_suggestions, **kwargs):
           self.num_suggestions = num_suggestions
           # ... initialize state

       def initialize(self, state):
           """Called with initial worker state."""
           self.state = state
           # Extract parameter shape, etc.

       def get_param_suggestions(self):
           """Generate candidates to evaluate."""
           suggestions = []
           for i in range(self.num_suggestions):
               # Generate candidate parameters
               params = ...
               suggestions.append((i, params))
           return suggestions

       def process_evaluations(self, results):
           """Update algorithm with evaluation results."""
           for eval_id, result in results:
               # Update algorithm state
               # result.value contains the objective value
               ...
   ```

2. **Create test file** in `iris/algorithms/my_algorithm_test.py`
   ```python
   from iris.algorithms import my_algorithm
   from iris.workers import simple_worker
   import numpy as np

   def test_my_algorithm():
       worker = simple_worker.SimpleWorker(
           initial_params=np.zeros(10),
           blackbox_function=lambda x: -np.sum(x**2)
       )

       algo = my_algorithm.MyAlgorithm(num_suggestions=4)

       # Test initialization
       state = worker.get_state()
       algo.initialize(state)

       # Test suggestion generation
       suggestions = algo.get_param_suggestions()
       assert len(suggestions) == 4

       # Test evaluation processing
       results = [(i, worker.work(params)) for i, params in suggestions]
       algo.process_evaluations(results)
   ```

3. **Create example config** in `iris/configs/my_algorithm_config.py`

4. **Run tests**
   ```bash
   pytest iris/algorithms/my_algorithm_test.py
   ```

### 4.2 Adding a New Worker

**Steps:**

1. **Create worker file** in `iris/workers/`
   ```python
   # iris/workers/my_worker.py
   from iris.workers import worker
   from iris import worker_util

   class MyWorker(worker.Worker):
       def __init__(self, my_param, **kwargs):
           self.my_param = my_param
           # Initialize worker-specific state

       def get_state(self):
           """Return initial state for algorithm."""
           return worker_util.WorkerState(
               params=self.initial_params,
               value=0.0,
               info={}
           )

       def work(self, params):
           """Evaluate params and return result."""
           # Evaluate the parameters
           value = self._evaluate(params)

           return worker_util.EvaluationResult(
               value=value,
               info={'custom_metric': ...}
           )
   ```

2. **Create test file** in `iris/workers/my_worker_test.py`

3. **Add to example config**

### 4.3 Adding a New Policy

**Steps:**

1. **Create policy file** in `iris/policies/`
   ```python
   # iris/policies/my_policy.py
   from iris.policies import base_policy

   class MyPolicy(base_policy.BasePolicy):
       def __init__(self, obs_dim, action_dim, **kwargs):
           # Initialize network
           pass

       def get_action(self, observation):
           """Compute action from observation."""
           return action

       def get_params(self):
           """Return flattened parameter vector."""
           return np.concatenate([w.flatten() for w in self.weights])

       def set_params(self, params):
           """Set parameters from flattened vector."""
           # Reshape and assign to network weights
           pass
   ```

2. **Create test file** in `iris/policies/my_policy_test.py`

3. **Use in RLWorker config**

### 4.4 Git Workflow

#### **Branch Naming**
- Feature branches: `claude/<description>-<session-id>`
- Always develop on designated branch
- Never push to main directly

#### **Commit Messages**
- Descriptive and concise
- Focus on "why" not "what"
- Example: "Remove unneeded test requirements and add __init__ for version"

#### **Push Command**
```bash
# Always use -u for tracking
git push -u origin <branch-name>

# Branch must start with 'claude/' and end with session ID
# Example: claude/document-repo-status-01LuU7UVm6Vbkqy85uvjmULd
```

#### **Network Failures**
- Retry up to 4 times with exponential backoff (2s, 4s, 8s, 16s)
- Applies to: push, fetch, pull

---

## 5. Code Conventions

### 5.1 Python Style

#### **General**
- Python 3.10+ features allowed
- Type hints encouraged but not required
- Docstrings: Google style

#### **Imports**
```python
# Standard library
import os
import sys

# Third-party
import numpy as np
from absl import logging

# Local imports
from iris.algorithms import blackbox_algorithm
from iris.workers import worker_util
```

#### **Class Structure**
```python
class MyClass:
    """One-line summary.

    Detailed description if needed.

    Attributes:
        attr1: Description
        attr2: Description
    """

    def __init__(self, param1, param2):
        """Initialize MyClass.

        Args:
            param1: Description
            param2: Description
        """
        self.attr1 = param1
        self.attr2 = param2

    def public_method(self, arg):
        """Public method description.

        Args:
            arg: Description

        Returns:
            Description of return value
        """
        return self._private_method(arg)

    def _private_method(self, arg):
        """Private method (leading underscore)."""
        return arg
```

### 5.2 Naming Conventions

#### **Files**
- Snake case: `my_algorithm.py`, `simple_worker.py`
- Tests: `my_algorithm_test.py`

#### **Classes**
- Pascal case: `AugmentedRandomSearch`, `SimpleWorker`, `KerasNNPolicy`

#### **Functions/Methods**
- Snake case: `get_param_suggestions()`, `process_evaluations()`

#### **Variables**
- Snake case: `num_suggestions`, `step_size`, `eval_results`
- Constants: `MAX_ITERATIONS`, `DEFAULT_LEARNING_RATE`

#### **Private**
- Leading underscore: `_internal_method()`, `_cache`

### 5.3 Configuration Conventions

#### **Config Files**
- Location: `iris/configs/`
- Name: `<use_case>_config.py`
- Must have `get_config()` function returning ConfigDict

#### **Config Structure**
```python
def get_config():
    return config_dict.ConfigDict(dict(
        coordinator=get_coordinator_config(),
        worker=get_worker_config(),
        algo=get_algo_config(),
    ))

def get_coordinator_config():
    return config_dict.ConfigDict(dict(
        save_rate=10,          # Checkpoint every N iterations
        eval_rate=1,           # Evaluate every N iterations
        num_iterations=400,    # Total iterations
        num_evals_per_suggestion=1,  # Evaluations per param
    ))

def get_worker_config():
    return config_dict.ConfigDict(dict(
        worker_class=WorkerClass,
        worker_args={...},
    ))

def get_algo_config():
    return config_dict.ConfigDict(dict(
        algorithm_class=AlgorithmClass,
        algorithm_args={...},
    ))
```

### 5.4 Error Handling

#### **Prefer explicit errors**
```python
# Good
if params.shape[0] != expected_dim:
    raise ValueError(f"Expected {expected_dim} params, got {params.shape[0]}")

# Avoid silent failures
if params.shape[0] != expected_dim:
    params = params[:expected_dim]  # Dangerous!
```

#### **Use absl.logging**
```python
from absl import logging

logging.info("Starting optimization with %d workers", num_workers)
logging.warning("Worker %d failed, retrying...", worker_id)
logging.error("Critical failure: %s", error_msg)
```

---

## 6. Testing Guidelines

### 6.1 Test Structure

#### **File Organization**
- Test file: `<module>_test.py` next to `<module>.py`
- Example: `ars_algorithm.py` → `ars_algorithm_test.py`

#### **Test Functions**
```python
def test_<specific_behavior>():
    """Test that <specific behavior> works correctly."""
    # Arrange
    worker = simple_worker.SimpleWorker(...)
    algo = ars_algorithm.AugmentedRandomSearch(...)

    # Act
    algo.initialize(worker.get_state())
    suggestions = algo.get_param_suggestions()

    # Assert
    assert len(suggestions) == expected_count
    assert all(isinstance(s, tuple) for s in suggestions)
```

### 6.2 Testing Algorithms

**Minimum tests for an algorithm:**

```python
def test_initialization():
    """Test algorithm initializes correctly."""

def test_get_param_suggestions():
    """Test algorithm generates valid suggestions."""

def test_process_evaluations():
    """Test algorithm processes results correctly."""

def test_optimization_improves():
    """Test algorithm improves on simple function."""
    # Run several iterations on quadratic function
    # Assert final value is better than initial
```

### 6.3 Testing Workers

**Minimum tests for a worker:**

```python
def test_get_state():
    """Test worker returns valid initial state."""

def test_work():
    """Test worker evaluates parameters correctly."""

def test_determinism():
    """Test worker gives same result for same params."""
```

### 6.4 Testing Policies

**Minimum tests for a policy:**

```python
def test_initialization():
    """Test policy initializes with correct shapes."""

def test_get_action():
    """Test policy computes actions correctly."""

def test_get_set_params():
    """Test parameter get/set round-trip."""
    # Get params, modify, set, get again
    # Assert they match
```

### 6.5 Running Tests

```bash
# Single test file
pytest iris/algorithms/ars_algorithm_test.py

# All tests in directory
pytest iris/algorithms/

# Parallel execution
pytest -n auto iris/

# With output
pytest -v iris/algorithms/ars_algorithm_test.py

# Specific test function
pytest iris/algorithms/ars_algorithm_test.py::test_initialization
```

### 6.6 CI Testing

**Current CI:**
- Runs on push/PR to main
- Tests: `coordinator_test.py` and `coordinator_rl_test.py`
- Platform: Ubuntu latest, Python 3.10

**To add test to CI:**
- Edit `.github/workflows/core_test.yml`
- Add pytest command for your test file

---

## 7. Common Tasks

### 7.1 Run a Simple Optimization

```bash
# Use provided example
python3 -m launch \
  --lp_launch_type=local_mp \
  --experiment_name=simple_test \
  --config=configs/simple_example_config.py \
  --logdir=/tmp/iris_logs \
  --num_workers=8 \
  --alsologtostderr
```

### 7.2 Run RL Training

```bash
# Install RL dependencies first
pip install -e .[rl]

# Run RL example
python3 -m launch \
  --lp_launch_type=local_mp \
  --experiment_name=rl_test \
  --config=configs/rl_example_config.py \
  --logdir=/tmp/iris_rl_logs \
  --num_workers=4 \
  --alsologtostderr
```

### 7.3 Resume from Checkpoint

```bash
# Checkpoint is automatically saved every save_rate iterations
# To resume, point to the same logdir
python3 -m launch \
  --lp_launch_type=local_mp \
  --experiment_name=simple_test \
  --config=configs/simple_example_config.py \
  --logdir=/tmp/iris_logs \
  --num_workers=8 \
  --alsologtostderr

# Coordinator will automatically detect and load latest checkpoint
```

### 7.4 Evaluate Best Parameters

```python
# After training, evaluate best params
import pickle

# Load checkpoint
with open('/tmp/iris_logs/checkpoint_0400.pkl', 'rb') as f:
    checkpoint = pickle.load(f)

best_params = checkpoint['best_params']

# Evaluate with worker
worker = SimpleWorker(...)
result = worker.work(best_params)
print(f"Best value: {result.value}")
```

### 7.5 Create Custom Config

```python
# iris/configs/my_config.py
from iris.algorithms import ars_algorithm
from iris.workers import rl_worker
from iris.policies import keras_nn_policy
import gym
from ml_collections import config_dict

def get_config():
    return config_dict.ConfigDict(dict(
        coordinator=dict(
            save_rate=50,
            eval_rate=10,
            num_iterations=1000,
            num_evals_per_suggestion=1,
        ),
        worker=dict(
            worker_class=rl_worker.RLWorker,
            worker_args=dict(
                env=gym.make,
                env_args=dict(id="HalfCheetah-v4"),
                policy=keras_nn_policy.KerasNNPolicy,
                policy_args=dict(
                    hidden_layer_sizes=[64, 64],
                    activation="relu",
                ),
                rollout_length=1000,
            ),
        ),
        algo=dict(
            algorithm_class=ars_algorithm.AugmentedRandomSearch,
            algorithm_args=dict(
                num_suggestions=32,
                num_evals=32,
                top_percentage=0.1,
                std=0.02,
                step_size=0.01,
                random_seed=42,
            ),
        ),
    ))
```

### 7.6 Debug Worker Issues

```python
# Test worker in isolation
from iris.workers import simple_worker
import numpy as np

worker = simple_worker.SimpleWorker(
    initial_params=np.zeros(10),
    blackbox_function=lambda x: -np.sum(x**2),
)

# Test get_state
state = worker.get_state()
print(f"Initial state: {state}")

# Test work
params = np.random.randn(10)
result = worker.work(params)
print(f"Result: {result}")
```

### 7.7 Profile Performance

```python
import time
from iris import coordinator

# Add timing to coordinator
start_time = time.time()
coord = coordinator.Coordinator(config)
coord.run()
elapsed = time.time() - start_time

print(f"Total time: {elapsed:.2f}s")
print(f"Time per iteration: {elapsed / config.coordinator.num_iterations:.2f}s")
```

---

## 8. Troubleshooting

### 8.1 Common Issues

#### **Import Error: No module named 'iris'**
```bash
# Solution: Install package in editable mode
pip install -e .
```

#### **Import Error: No module named 'gym'**
```bash
# Solution: Install RL dependencies
pip install -e .[rl]
```

#### **Launchpad Serialization Error**
```bash
# Recent fix: Now using pickle (commit 5fc4db6)
# If you see serialization errors, update to latest main
git pull origin main
```

#### **Worker Hangs / No Progress**
- Check worker logs for errors
- Verify blackbox function doesn't hang
- Ensure num_workers > num_suggestions
- Check for deadlocks in distributed setup

#### **Checkpoint Load Failure**
```python
# Checkpoints are pickle files
# If corrupt, you may need to restart
# Verify checkpoint file exists and is readable
import pickle
with open('checkpoint.pkl', 'rb') as f:
    data = pickle.load(f)
```

#### **Out of Memory**
- Reduce num_workers
- Reduce policy size
- Reduce rollout_length (for RL)
- Use smaller batch sizes

### 8.2 Debugging Strategies

#### **Enable Verbose Logging**
```bash
# Add --alsologtostderr to see all logs
python3 -m launch ... --alsologtostderr
```

#### **Test Components Individually**
```python
# Test worker
worker = MyWorker(...)
result = worker.work(params)

# Test algorithm
algo = MyAlgorithm(...)
algo.initialize(worker.get_state())
suggestions = algo.get_param_suggestions()

# Test policy
policy = MyPolicy(...)
action = policy.get_action(obs)
```

#### **Check Config**
```python
# Print config to verify
config = my_config.get_config()
print(config)
```

#### **Use Debugger**
```python
# Add breakpoint in code
import pdb; pdb.set_trace()

# Or use pytest with pdb
pytest --pdb iris/algorithms/my_algorithm_test.py
```

### 8.3 Known Limitations

1. **No controller checkpointing** (NEAT, HillClimb, PolicyGradient)
   - Workaround: Use other controllers (Random, RegularizedEvolution)

2. **Pickle serialization** may be slow for large models
   - Consider manual parameter saving if needed

3. **No distributed execution tests in CI**
   - Thoroughly test locally before large-scale runs

4. **Limited error handling** in workers
   - Add try/except in custom workers

---

## 9. File Location Guide

### 9.1 Where to Find Things

#### **Algorithm Implementations**
- Location: `iris/algorithms/`
- Base class: `iris/algorithms/blackbox_algorithm.py`
- Examples: `ars_algorithm.py`, `cma_algorithm.py`, `pes_algorithm.py`

#### **Worker Implementations**
- Location: `iris/workers/`
- Base class: `iris/workers/worker.py`
- Examples: `simple_worker.py`, `rl_worker.py`, `maml_worker.py`

#### **Policy Implementations**
- Location: `iris/policies/`
- Base class: `iris/policies/base_policy.py`
- Examples: `keras_nn_policy.py`, `jax_policy.py`, `hierarchical_policy.py`

#### **Custom Layers**
- Location: `iris/policies/layers/`
- Examples: `keras_image_encoder_layer.py`, `keras_trans_attention_layer.py`

#### **Example Configs**
- Location: `iris/configs/`
- Examples: `simple_example_config.py`, `rl_example_config.py`

#### **Tests**
- Location: Co-located with source files
- Pattern: `<module>_test.py` next to `<module>.py`

#### **Utilities**
- Normalization: `iris/normalizer.py`
- Statistics: `iris/buffer.py`
- Logging: `iris/logger.py`
- Checkpointing: `iris/checkpoint_util.py`
- Video: `iris/video_recorder.py`

### 9.2 Quick File Lookup

| Need | File |
|------|------|
| Add algorithm | `iris/algorithms/<name>_algorithm.py` |
| Add worker | `iris/workers/<name>_worker.py` |
| Add policy | `iris/policies/<name>_policy.py` |
| Add config | `iris/configs/<name>_config.py` |
| Add test | `iris/<module>/<name>_test.py` |
| Modify CI | `.github/workflows/core_test.yml` |
| Update version | `iris/__init__.py` |
| Add dependency | `requirements.txt` (or `-rl.txt`, `-extras.txt`) |

---

## 10. Dependencies

### 10.1 Core Dependencies (requirements.txt)

```
typing                    # Python version dependent
absl-py>=1.0.0           # Google utilities (logging, flags)
numpy>=1.21.5,<2.0.0     # Numerical computing
scipy>=1.15.2            # Scientific computing
dm-launchpad[tensorflow] # Distributed computing (includes TF ~2.8.0)
ml-collections>=0.1.1    # Configuration management
```

### 10.2 RL Dependencies (requirements-rl.txt)

```
gym                      # RL environments (Gymnasium also supported)
```

### 10.3 Extras Dependencies (requirements-extras.txt)

```
pyglove                  # Evolutionary algorithms & NAS
ribs                     # Quality Diversity (PyRibs)
```

### 10.4 Implicit Dependencies

**From dm-launchpad[tensorflow]:**
- tensorflow~=2.8.0 (for serialization compatibility)
- courier (RPC communication)
- reverb (replay buffers - not directly used)

**From TensorFlow:**
- keras (used for neural network policies)

### 10.5 Development Dependencies

```bash
# Testing
pip install pytest pytest-xdist

# Formatting (recommended but not required)
pip install black isort

# Type checking (recommended but not required)
pip install mypy

# Linting (recommended but not required)
pip install pylint flake8
```

### 10.6 Python Version

- **Required:** Python 3.10+
- **Tested:** Python 3.10 (in CI)

---

## 11. Best Practices for AI Assistants

### 11.1 When Helping with Code

1. **Understand the three-tier architecture** (Coordinator → Algorithm → Worker)
2. **Follow existing patterns** - look at similar implementations
3. **Always write tests** - every new component needs tests
4. **Use type hints** - makes code more maintainable
5. **Add docstrings** - Google style, explain parameters and returns
6. **Check for TODOs** - grep for existing TODOs before adding new ones

### 11.2 When Helping with Debugging

1. **Test in isolation** - worker, then algorithm, then coordinator
2. **Check logs** - use `--alsologtostderr` flag
3. **Verify config** - print the ConfigDict to see actual values
4. **Run tests** - pytest on specific test file
5. **Use simple examples** - start with `simple_example_config.py`

### 11.3 When Helping with Documentation

1. **Follow existing format** - see README.md style
2. **Include code examples** - show how to use, not just what it is
3. **Link to papers** - when referencing algorithms from publications
4. **Update UPDATES.md** - track major changes
5. **Update this file (CLAUDE.md)** - keep AI assistant guide current

### 11.4 When Helping with Git

1. **Use correct branch naming** - `claude/<description>-<session-id>`
2. **Write clear commits** - focus on why, not what
3. **Test before committing** - run relevant tests
4. **Update version if needed** - in `iris/__init__.py`
5. **Update CI if needed** - add new tests to workflow

### 11.5 Communication Style

1. **Be precise** - reference exact file paths and line numbers
2. **Show examples** - demonstrate with code snippets
3. **Explain architecture** - help user understand how pieces fit
4. **Acknowledge limitations** - point out known issues from TODOs
5. **Suggest next steps** - what to do after current task

---

## 12. Quick Start Checklist

For AI assistants starting work on Iris:

- [ ] Read this CLAUDE.md file completely
- [ ] Read UPDATES.md for current status
- [ ] Understand three-tier architecture (Coordinator/Algorithm/Worker)
- [ ] Know where to find things (Section 9)
- [ ] Review code conventions (Section 5)
- [ ] Understand testing guidelines (Section 6)
- [ ] Install dependencies: `pip install -e .[all]`
- [ ] Run tests: `pytest -n auto iris/coordinator_test.py`
- [ ] Try example: `python3 -m launch --config=configs/simple_example_config.py --lp_launch_type=local_mp --logdir=/tmp/test --num_workers=4 --alsologtostderr`
- [ ] Review recent commits: `git log --oneline -10`
- [ ] Check for TODOs: `grep -r "TODO" iris/`

---

## 13. Glossary

**Blackbox Optimization:** Optimizing a function without access to gradients

**Zeroth-Order Optimization:** Optimization using only function values (not derivatives)

**Evolutionary Methods:** Optimization inspired by biological evolution (selection, mutation)

**Worker:** Process that evaluates parameter candidates

**Coordinator:** Central orchestrator managing optimization loop

**Algorithm:** Strategy for generating and refining parameter suggestions

**Policy:** Neural network that maps observations to actions

**ARS:** Augmented Random Search - gradient-free RL algorithm

**CMA-ES:** Covariance Matrix Adaptation Evolution Strategy

**ES-MAML:** Evolutionary Strategy version of Model-Agnostic Meta-Learning

**ES-ENAS:** Evolutionary Strategy for Efficient Neural Architecture Search

**NAS:** Neural Architecture Search

**Quality Diversity:** Finding diverse high-performing solutions (not just one best)

**Launchpad:** DeepMind's framework for distributed ML programs

**ml-collections:** Library for managing hierarchical configurations

**ConfigDict:** Configuration object from ml-collections

**Courier:** RPC communication system used by Launchpad

---

## Appendix A: Example Workflow

### Full Example: Adding a New Algorithm

```bash
# 1. Create algorithm file
cat > iris/algorithms/my_evo_algorithm.py << 'EOF'
"""My evolutionary algorithm."""
from iris.algorithms import blackbox_algorithm
import numpy as np

class MyEvoAlgorithm(blackbox_algorithm.BlackboxAlgorithm):
    def __init__(self, population_size=10, mutation_rate=0.1):
        self.population_size = population_size
        self.mutation_rate = mutation_rate
        self.population = []
        self.fitnesses = []

    def initialize(self, state):
        # Start with initial params
        self.current_params = state.params
        self.param_dim = len(state.params)

    def get_param_suggestions(self):
        suggestions = []
        for i in range(self.population_size):
            # Mutate current best
            noise = np.random.randn(self.param_dim) * self.mutation_rate
            candidate = self.current_params + noise
            suggestions.append((i, candidate))
        return suggestions

    def process_evaluations(self, results):
        # Select best from population
        best_idx = max(range(len(results)),
                      key=lambda i: results[i][1].value)
        _, best_result = results[best_idx]
        self.current_params = best_result.params
EOF

# 2. Create test file
cat > iris/algorithms/my_evo_algorithm_test.py << 'EOF'
"""Tests for my evolutionary algorithm."""
from iris.algorithms import my_evo_algorithm
from iris.workers import simple_worker
import numpy as np

def test_initialization():
    worker = simple_worker.SimpleWorker(
        initial_params=np.zeros(5),
        blackbox_function=lambda x: -np.sum(x**2)
    )
    algo = my_evo_algorithm.MyEvoAlgorithm(population_size=4)
    algo.initialize(worker.get_state())
    assert algo.param_dim == 5

def test_optimization():
    worker = simple_worker.SimpleWorker(
        initial_params=np.ones(5),
        blackbox_function=lambda x: -np.sum(x**2)
    )
    algo = my_evo_algorithm.MyEvoAlgorithm(population_size=8)
    algo.initialize(worker.get_state())

    # Run a few iterations
    for _ in range(10):
        suggestions = algo.get_param_suggestions()
        results = [(i, worker.work(p)) for i, p in suggestions]
        algo.process_evaluations(results)

    # Should improve (get closer to zero)
    final_value = worker.work(algo.current_params).value
    assert final_value > -5.0  # Initial was -5.0
EOF

# 3. Run tests
pytest iris/algorithms/my_evo_algorithm_test.py

# 4. Create config
cat > iris/configs/my_evo_config.py << 'EOF'
"""Config for my evolutionary algorithm."""
from iris.algorithms import my_evo_algorithm
from iris.workers import simple_worker
from ml_collections import config_dict
import numpy as np

def get_config():
    return config_dict.ConfigDict(dict(
        coordinator=dict(
            save_rate=10,
            eval_rate=5,
            num_iterations=100,
            num_evals_per_suggestion=1,
        ),
        worker=dict(
            worker_class=simple_worker.SimpleWorker,
            worker_args=dict(
                initial_params=np.ones(10),
                blackbox_function=lambda x: -np.sum(x**2),
            ),
        ),
        algo=dict(
            algorithm_class=my_evo_algorithm.MyEvoAlgorithm,
            algorithm_args=dict(
                population_size=16,
                mutation_rate=0.1,
            ),
        ),
    ))
EOF

# 5. Test launch
python3 -m launch \
  --lp_launch_type=local_mp \
  --experiment_name=my_evo_test \
  --config=configs/my_evo_config.py \
  --logdir=/tmp/my_evo_logs \
  --num_workers=8 \
  --alsologtostderr

# 6. Commit changes
git add iris/algorithms/my_evo_algorithm.py \
        iris/algorithms/my_evo_algorithm_test.py \
        iris/configs/my_evo_config.py
git commit -m "Add MyEvoAlgorithm: simple evolutionary optimization"
git push -u origin claude/add-my-evo-algorithm-<session-id>
```

---

**End of CLAUDE.md**

**Remember:** This is a living document. Update it as the codebase evolves!
