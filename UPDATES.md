# Iris Repository Status Report

**Report Date:** November 16, 2025
**Version:** 0.0.1.alpha
**Repository:** google-deepmind/iris
**Branch:** claude/document-repo-status-01LuU7UVm6Vbkqy85uvjmULd

---

## Executive Summary

Iris is a production-grade library from Google DeepMind for **synchronous and distributed zeroth-order (blackbox) optimization at scale**. The library is designed primarily for training large neural networks using evolutionary methods and derivative-free optimization, though it can optimize any high-dimensional blackbox function. It has proven success in 18+ high-impact publications including ICRA 2025 Best Paper Award Finalist (Robot Table Tennis), ICRA 2024 Best Robotic Manipulation Award (SARA-RT), and numerous other top-tier robotics and RL conferences.

**Current Status:** Early alpha release with core functionality operational, comprehensive test coverage, and active CI/CD pipeline.

---

## 1. Repository Purpose

### Primary Mission
Enable scalable, distributed blackbox optimization for:
- **Robotics**: Training robot control policies (manipulation, locomotion, table tennis)
- **Reinforcement Learning**: Large-scale RL without requiring gradients
- **Neural Architecture Search**: Discovering optimal network architectures
- **Meta-Learning**: Fast adaptation to new tasks (ES-MAML)
- **Quality Diversity**: Finding diverse high-performing solutions
- **General Optimization**: Any differentiable or non-differentiable objective function

### Key Differentiators
1. **Scale**: Supports 100+ distributed workers for parallel evaluation
2. **Flexibility**: Pluggable algorithms, workers, and policies
3. **Robustness**: Proven in real-world robotics applications
4. **Asynchronous**: Efficient distributed coordination with fault tolerance
5. **Research-Backed**: Based on 18+ peer-reviewed publications

---

## 2. Repository Contents

### Project Statistics
- **Total Python Files:** 107
- **Lines of Code:** ~13,160 (estimate)
- **Test Files:** 42
- **Test Coverage:** Comprehensive (algorithms, policies, workers, infrastructure)
- **Dependencies:** Minimal core + optional RL/extras packages

### Directory Structure

```
iris/
├── .github/workflows/      # CI/CD automation
│   └── core_test.yml       # Pytest workflow for core and RL tests
├── iris/                   # Main package
│   ├── __init__.py         # Package version (0.0.1.alpha)
│   ├── coordinator.py      # Central orchestrator for distributed optimization
│   ├── launch.py           # Launchpad-based distributed system launcher
│   ├── buffer.py           # Online statistics (Welford's algorithm)
│   ├── normalizer.py       # Observation/action normalization
│   ├── logger.py           # Terminal logging utilities
│   ├── checkpoint_util.py  # Checkpoint save/load with pickle
│   ├── video_recorder.py   # Policy rollout video recording
│   │
│   ├── algorithms/         # Blackbox optimization algorithms (10+ algorithms)
│   │   ├── blackbox_algorithm.py          # Abstract base class
│   │   ├── ars_algorithm.py               # Augmented Random Search
│   │   ├── cma_algorithm.py               # CMA-ES
│   │   ├── pes_algorithm.py               # Parameter Exploring Policy Gradients
│   │   ├── rbo_algorithm.py               # Robust Blackbox Optimization
│   │   ├── piars_algorithm.py             # Predictive Information ARS
│   │   ├── learnable_ars_algorithm.py     # ARS with learnable hyperparameters
│   │   ├── multi_agent_ars_algorithm.py   # Multi-agent ARS
│   │   ├── es_enas_algorithm.py           # Evolutionary NAS
│   │   ├── pyglove_algorithm.py           # PyGlove integration
│   │   ├── pyribs_algorithm.py            # Quality Diversity (CMA-ME)
│   │   └── controllers/                   # NAS controllers
│   │       ├── hill_climb_controller.py
│   │       ├── neat_controller.py
│   │       ├── policy_gradient_controller.py
│   │       ├── random_controller.py
│   │       └── regularized_evolution_controller.py
│   │
│   ├── workers/            # Blackbox function evaluators
│   │   ├── worker.py                      # Abstract base class
│   │   ├── simple_worker.py               # Generic blackbox functions
│   │   ├── rl_worker.py                   # RL policy evaluation
│   │   ├── maml_worker.py                 # Meta-learning adaptation
│   │   ├── pyglove_worker.py              # NAS with PyGlove
│   │   ├── pyglove_rl_worker.py           # PyGlove + RL
│   │   ├── multi_agent_rl_worker.py       # Multi-agent RL
│   │   ├── rl_representation_worker.py    # Representation learning
│   │   ├── rl_proxy_worker.py             # Proxy-based RL
│   │   └── worker_util.py                 # Shared utilities
│   │
│   ├── policies/           # Neural network architectures (15+ policies)
│   │   ├── base_policy.py                 # Abstract base class
│   │   ├── linear_policy.py               # Simple linear mapping
│   │   ├── keras_nn_policy.py             # Feed-forward networks
│   │   ├── keras_cnn_policy.py            # Convolutional networks
│   │   ├── keras_pi_policy.py             # Predictive information
│   │   ├── keras_toeplitz_policy.py       # Toeplitz-structured
│   │   ├── jax_policy.py                  # JAX-based policies
│   │   ├── hierarchical_policy.py         # Hierarchical control
│   │   ├── option_hierarchical_policy.py  # Options framework
│   │   ├── nas_policy.py                  # NAS policies
│   │   ├── pct_policy.py                  # Point Cloud Transformer
│   │   ├── implicit_policy.py             # Implicit representations
│   │   ├── nn_policy.py                   # Base neural network policy
│   │   ├── gym_space_utils.py             # Gym space utilities
│   │   ├── spatial_softmax.py             # Spatial softmax layer
│   │   └── layers/                        # Custom Keras layers
│   │       ├── keras_image_encoder_layer.py
│   │       ├── keras_masking_attention_layer.py
│   │       ├── keras_ranking_attention_layer.py
│   │       ├── keras_trans_attention_layer.py
│   │       └── keras_positional_encoding_layer.py
│   │
│   ├── maml/               # Meta-learning components
│   │   └── adaptation_optimizers.py
│   │
│   ├── configs/            # Example configurations
│   │   ├── simple_example_config.py       # Quadratic function optimization
│   │   └── rl_example_config.py           # Pendulum-v1 RL training
│   │
│   └── testdata/           # Test fixtures and checkpoints
│
├── setup.py                # Package installation & metadata
├── requirements.txt        # Core dependencies
├── requirements-rl.txt     # RL dependencies (gym)
├── requirements-extras.txt # Optional features (pyglove, ribs)
├── README.md               # Project overview & publications
├── CONTRIBUTING.md         # Contribution guidelines
└── LICENSE                 # Apache License 2.0
```

### Core Components

#### **1. Coordinator (`coordinator.py`)**
- **Purpose:** Central orchestrator for distributed optimization
- **Key Features:**
  - Manages communication between algorithm and workers
  - Handles asynchronous evaluation requests
  - Implements checkpointing and evaluation loops
  - Supports separate training and evaluation workers
  - Failed request rescheduling
- **Main Methods:** `step()`, `run()`, `evaluate()`, `save()`, `restore()`

#### **2. Launch System (`launch.py`)**
- **Purpose:** Creates distributed program topology
- **Based on:** DeepMind's Launchpad framework
- **Supports:** Local multiprocessing and distributed execution
- **Communication:** Courier for RPC

#### **3. Algorithms (10+ implementations)**
All inherit from `BlackboxAlgorithm` base class with:
- `initialize(state)`: Setup from worker state
- `get_param_suggestions()`: Generate parameter candidates
- `process_evaluations(results)`: Update based on results

#### **4. Workers (8+ types)**
All inherit from `Worker` base class with:
- `work(params)`: Execute evaluation and return `EvaluationResult`
- Supports various use cases: simple functions, RL, meta-learning, NAS

#### **5. Policies (15+ architectures)**
All inherit from `BasePolicy` with:
- `get_action(observation)`: Compute action from observation
- `get_params()` / `set_params()`: Parameter management
- Support for TensorFlow/Keras and JAX

---

## 3. What's Been Done

### Recent Development Activity (Last 20 Commits)

1. **c17bde3** - Remove unneeded test requirements and added `__init__` for version
2. **8305c56** - Add an RL config to iris and run RL coordinator test in CI
3. **5fc4db6** - Using pickle to fix launchpad serialization
4. **6ee86d2** - Turn on Github CI for coordinator_test (E2E approximation)
5. **e0d747d** - Automated Code Change
6. **47db8f5** - Add presumed launch command in README
7. **b5dac6f** - Separate out the logger OSS code to avoid acme dependency
8. **5d27ca0** - Split worker.py into multiple worker files under workers/
9. **a99e5c8** - Get rid of gin dependency and make policy base class abstract
10. **01ab884** - Move special ARS variants into their own file
11. **c0618ec** - 1. Fix README 2. Separate out core requirements
12. **1fcf2ea** - Update publication list
13. **4caaea0** - Config files for Iris experiments
14. **7256382** - Launch script
15. **258c2a8** - Add coordinator.py for scheduling suggestions
16. **cc5bb9a** - Add the logger utility
17. **edad1c9** - Add the checkpoint_evaluator script
18. **c51cca9** - Add point cloud encoding policy + custom keras layers
19. **5f4733a** - ES algorithms
20. **b85632d** - No public description

### Major Accomplishments

#### **Core Infrastructure ✅**
- ✅ Distributed coordination system with Launchpad
- ✅ Asynchronous worker management
- ✅ Checkpointing and resumption
- ✅ Logging infrastructure
- ✅ Configuration management with ml-collections
- ✅ Serialization fixes (pickle for launchpad)

#### **Algorithms ✅**
- ✅ 10+ blackbox optimization algorithms implemented
- ✅ All algorithms have comprehensive tests
- ✅ Support for gradient-free RL, NAS, meta-learning, quality diversity

#### **Workers ✅**
- ✅ 8+ worker types for different use cases
- ✅ Modular worker architecture (split into separate files)
- ✅ RL, MAML, PyGlove, multi-agent support

#### **Policies ✅**
- ✅ 15+ neural network architectures
- ✅ Custom Keras layers for specialized architectures
- ✅ Support for both TensorFlow and JAX
- ✅ Hierarchical and options-based policies

#### **Testing & CI ✅**
- ✅ 42 comprehensive test files
- ✅ GitHub Actions CI pipeline
- ✅ Core coordinator tests (E2E)
- ✅ RL coordinator tests
- ✅ Parallel test execution with pytest-xdist

#### **Dependencies Cleanup ✅**
- ✅ Removed gin dependency (replaced with ml-collections)
- ✅ Removed acme dependency (logger now standalone)
- ✅ Separated core, RL, and extras requirements
- ✅ Minimized package installation footprint

#### **Documentation ✅**
- ✅ Comprehensive README with 18+ publications
- ✅ Example configurations (simple and RL)
- ✅ Launch command in README
- ✅ Apache 2.0 license
- ✅ Contributing guidelines

---

## 4. What's Working

### ✅ Fully Functional Components

#### **Core System**
- ✅ **Coordinator**: Successfully orchestrates distributed optimization
- ✅ **Launch System**: Creates and manages distributed programs
- ✅ **Serialization**: Pickle-based checkpointing works correctly
- ✅ **Logging**: Clean terminal output with auto-closing

#### **Algorithms** (All Tested)
- ✅ ARS (Augmented Random Search)
- ✅ CMA-ES
- ✅ PES (Parameter Exploring Policy Gradients)
- ✅ RBO (Robust Blackbox Optimization)
- ✅ PI-ARS (Predictive Information ARS)
- ✅ Learnable ARS
- ✅ Multi-Agent ARS
- ✅ ES-ENAS (Evolutionary NAS)
- ✅ PyGlove Algorithm
- ✅ PyRibs Algorithm (Quality Diversity)

#### **Workers** (All Tested)
- ✅ SimpleWorker (blackbox functions)
- ✅ RLWorker (RL environments)
- ✅ MAMLWorker (meta-learning)
- ✅ PyGloveWorker (NAS)
- ✅ PyGloveRLWorker (NAS + RL)
- ✅ MultiAgentRLWorker
- ✅ RLRepresentationWorker

#### **Policies** (All Tested)
- ✅ LinearPolicy
- ✅ KerasNNPolicy (feed-forward)
- ✅ KerasCNNPolicy (convolutional)
- ✅ KerasPIPolicy (predictive information)
- ✅ KerasToeplitzPolicy
- ✅ JaxPolicy
- ✅ HierarchicalPolicy
- ✅ OptionHierarchicalPolicy
- ✅ NASPolicy
- ✅ PCTPolicy (Point Cloud Transformer)
- ✅ ImplicitPolicy

#### **CI/CD**
- ✅ GitHub Actions running successfully
- ✅ Core coordinator tests passing
- ✅ RL coordinator tests passing
- ✅ Automated testing on push/PR to main

#### **Examples**
- ✅ Simple example config (quadratic optimization)
- ✅ RL example config (Pendulum-v1)
- ✅ Launch command documented

---

## 5. What's Not Working / Known Issues

### Known TODOs in Codebase

Based on grep of TODO/FIXME/XXX/HACK comments:

#### **Meta-Learning (maml/)**
- ⚠️ `adaptation_optimizers.py:34` - Potentially make this a subclass of BlackboxAlgorithm

#### **Workers (workers/)**
- ⚠️ `rl_proxy_worker.py:118` - Update to support competitive cases

#### **Algorithms (algorithms/)**
- ⚠️ `piars_algorithm.py:243` - Checkpoint global step
- ⚠️ `pyribs_algorithm.py:131` - Eventually have a `state_spec` in the buffer class
- ⚠️ `policy_gradient_controller.py:45,50` - See pyglove policy_gradients generator for previous implementation
- ⚠️ `neat_controller.py:40,44` - Add checkpointing logic for NEAT
- ⚠️ `hill_climb_controller.py:38,42` - Add checkpointing logic for HillClimb

#### **Policies (policies/)**
- ⚠️ `keras_toeplitz_policy.py:122` - Move Toeplitz weight matrix creation without zero
- ⚠️ `spatial_softmax_test.py:21` - Remove try/except once import is fixed

### Identified Gaps

#### **1. Controller Checkpointing**
- **Issue:** NEAT, HillClimb, and PolicyGradient controllers lack checkpointing
- **Impact:** Cannot resume NAS experiments with these controllers
- **Priority:** Medium (workaround: use other controllers)

#### **2. PI-ARS Global Step**
- **Issue:** Global step not checkpointed in PI-ARS algorithm
- **Impact:** May lose training progress information on resume
- **Priority:** Low (optimization continues correctly)

#### **3. RLProxyWorker Competitive Support**
- **Issue:** Competitive multi-agent cases not fully supported
- **Impact:** Limited to cooperative multi-agent scenarios
- **Priority:** Low (niche use case)

#### **4. Buffer State Spec**
- **Issue:** PyRibs algorithm needs formal state_spec in buffer
- **Impact:** Minor API inconsistency
- **Priority:** Low (functionality works)

#### **5. Import Cleanup**
- **Issue:** Spatial softmax test has try/except for import fix
- **Impact:** Test fragility
- **Priority:** Low (tests pass)

### Not Blocking Release
All identified issues are minor and don't block core functionality. The alpha release is appropriate given the current state.

---

## 6. What's Left To Do

### Short-Term (Pre-Beta Release)

#### **High Priority**
1. **Add Controller Checkpointing**
   - Implement checkpointing for NEAT controller
   - Implement checkpointing for HillClimb controller
   - Implement checkpointing for PolicyGradient controller
   - Test checkpoint/resume for NAS experiments

2. **Complete PI-ARS Checkpointing**
   - Checkpoint global step in PI-ARS algorithm
   - Test checkpoint/resume for PI-ARS

3. **Documentation Improvements**
   - Add more example configs (CMA-ES, meta-learning, NAS)
   - Add API documentation (docstrings are good, need Sphinx/mkdocs)
   - Add tutorials for common use cases
   - Add architecture diagrams

4. **Testing Enhancements**
   - Expand CI to run more algorithm tests
   - Add integration tests for all worker types
   - Add performance regression tests
   - Test distributed execution (not just local_mp)

#### **Medium Priority**
5. **Performance Optimization**
   - Profile coordinator overhead
   - Optimize serialization (pickle may be slow for large models)
   - Benchmark scaling to 100+ workers

6. **Robustness Improvements**
   - Better error handling in workers
   - Retry logic for transient failures
   - Health checks for distributed workers

7. **Feature Completions**
   - Support competitive multi-agent in RLProxyWorker
   - Formalize buffer state_spec API
   - Clean up spatial_softmax import issue

#### **Low Priority**
8. **Developer Experience**
   - Add pre-commit hooks
   - Add code formatting (black/yapf)
   - Add type checking (mypy)
   - Add linting (pylint/flake8)

9. **Monitoring & Observability**
   - Add TensorBoard integration
   - Add WandB support
   - Better progress visualization
   - Real-time metrics dashboard

### Long-Term (Post-Beta)

#### **New Features**
1. **Cloud Integration**
   - Kubernetes deployment support
   - Cloud storage for checkpoints (GCS, S3)
   - Managed worker pools

2. **Algorithm Expansions**
   - Additional quality diversity algorithms
   - Hybrid gradient/gradient-free methods
   - Multi-objective optimization

3. **Performance**
   - GPU-accelerated policy evaluation
   - JAX-based distributed execution
   - Reduced memory footprint

4. **Ecosystem**
   - PyPI package release (google-iris)
   - Conda package
   - Docker images
   - Colab tutorials

5. **Community**
   - Accept external contributions
   - Issue templates
   - Discussion forum
   - Paper reproducing examples

---

## 7. What To Do Next

### Immediate Actions (This Sprint)

#### **Priority 1: Documentation** 📝
**Rationale:** Repository is functional but under-documented for external users

1. **Create comprehensive API docs**
   - Set up Sphinx or mkdocs
   - Generate API reference from docstrings
   - Host on GitHub Pages or ReadTheDocs

2. **Write beginner tutorials**
   - "Getting Started with Iris"
   - "Optimizing Your First Function"
   - "Training an RL Agent with ARS"
   - "Running Distributed Experiments"

3. **Add advanced guides**
   - "Neural Architecture Search with ES-ENAS"
   - "Meta-Learning with ES-MAML"
   - "Quality Diversity with PyRibs"
   - "Scaling to 100+ Workers"

#### **Priority 2: Testing Expansion** 🧪
**Rationale:** CI only runs 2 test files, should run all

1. **Expand GitHub Actions**
   - Run all algorithm tests
   - Run all policy tests
   - Run all worker tests
   - Add test coverage reporting

2. **Add integration tests**
   - End-to-end multi-worker tests
   - Checkpoint/resume tests for all algorithms
   - All example configs should run in CI

3. **Performance tests**
   - Benchmark coordinator throughput
   - Benchmark worker latency
   - Track performance regressions

#### **Priority 3: Example Configs** 📋
**Rationale:** Only 2 examples, need more for different use cases

1. **Add algorithm examples**
   - CMA-ES example
   - ES-MAML example
   - ES-ENAS example
   - PyRibs example

2. **Add domain examples**
   - Locomotion task (MuJoCo)
   - Manipulation task
   - Atari game
   - Continuous control suite

#### **Priority 4: Bug Fixes** 🐛
**Rationale:** Address known TODOs before beta

1. **Controller checkpointing** (see Section 6)
2. **PI-ARS global step** (see Section 6)
3. **Import cleanup** (see Section 6)

### Next Sprint

#### **Priority 1: Package Release** 📦
1. Publish to PyPI as `google-iris`
2. Set up automated releases
3. Version tagging strategy
4. Changelog automation

#### **Priority 2: Cloud Support** ☁️
1. Kubernetes deployment templates
2. GCS checkpoint support
3. Distributed worker pools
4. Cloud cost optimization

#### **Priority 3: Performance** ⚡
1. Profile and optimize coordinator
2. GPU policy evaluation
3. JAX distributed backend
4. Memory optimization

---

## 8. Development Workflow

### Current Practices

#### **Version Control**
- **Platform:** GitHub (google-deepmind/iris)
- **Main Branch:** `main`
- **Current Branch:** `claude/document-repo-status-01LuU7UVm6Vbkqy85uvjmULd`
- **CI:** GitHub Actions on push/PR to main

#### **Testing**
- **Framework:** pytest with pytest-xdist
- **Execution:** `pytest -n auto` for parallel tests
- **CI Tests:**
  - `iris/coordinator_test.py` (core)
  - `iris/coordinator_rl_test.py` (with RL dependencies)

#### **Dependencies**
- **Core:** numpy, scipy, absl-py, dm-launchpad, ml-collections
- **RL:** gym
- **Extras:** pyglove, ribs
- **Install:** `pip install -e .` or `pip install -e .[rl]` or `pip install -e .[all]`

#### **Configuration**
- **Format:** Python files using ml-collections ConfigDict
- **Location:** `iris/configs/`
- **Structure:** Separate configs for coordinator, worker, algorithm

#### **Launch Command**
```bash
python3 -m launch \
  --lp_launch_type=local_mp \
  --experiment_name=iris_example \
  --config=configs/simple_example_config.py \
  --logdir=/tmp/bblog \
  --num_workers=16 \
  --num_eval_workers=10 \
  --alsologtostderr
```

### Contributing
- **Current Status:** Not accepting external PRs (see CONTRIBUTING.md)
- **Community:** Follows Google's Open Source Community Guidelines
- **License:** Apache 2.0

---

## 9. Success Metrics

### Research Impact ✅
- **Publications:** 18+ peer-reviewed papers
- **Top Venues:** ICRA, IROS, CoRL, ICLR, NeurIPS, ICML
- **Awards:** 3+ best paper awards/finalists
- **Applications:** Robot table tennis, manipulation, locomotion, meta-learning

### Code Quality ✅
- **Test Coverage:** Comprehensive (42 test files)
- **CI Status:** Passing (core and RL tests)
- **Code Structure:** Well-organized, modular architecture
- **Dependencies:** Minimal and well-managed

### Documentation ⚠️
- **README:** Good ✅
- **API Docs:** Needs improvement ⚠️
- **Tutorials:** Needs creation ⚠️
- **Examples:** Basic (need more) ⚠️

### Community 🆕
- **Public Release:** Recent (alpha)
- **Contributors:** Internal (DeepMind)
- **External PRs:** Not yet accepted
- **Package:** Not yet on PyPI

---

## 10. Risk Assessment

### Low Risk ✅
- **Core functionality:** Stable and tested
- **Algorithm correctness:** Validated by publications
- **Basic use cases:** Working end-to-end

### Medium Risk ⚠️
- **Distributed execution:** Needs more testing at scale
- **Documentation gaps:** May slow adoption
- **External contribution:** Currently blocked

### Mitigations
1. **Scale testing:** Add distributed execution tests
2. **Documentation sprint:** High priority for next iteration
3. **Community building:** Plan for accepting PRs in future

---

## 11. Conclusion

### Overall Assessment: **STRONG ALPHA** ✅

**Strengths:**
- Solid research foundation (18+ publications)
- Comprehensive algorithm suite
- Well-tested core functionality
- Clean, modular architecture
- Proven in production robotics

**Weaknesses:**
- Limited documentation for external users
- CI only tests subset of functionality
- Not yet packaged for easy distribution
- Minor TODOs in controller checkpointing

**Recommendation:**
The repository is in excellent shape for an alpha release. The code is production-quality, well-tested, and has proven value in real-world applications. **Focus next on documentation, expanded CI, and package release to move toward beta.**

### Next Milestone: Beta Release
**Target Date:** 1-2 months
**Blockers:**
1. Comprehensive documentation (API + tutorials)
2. Full CI test coverage
3. Controller checkpointing
4. PyPI package release

**Success Criteria:**
- All algorithms/workers/policies documented
- 90%+ test coverage in CI
- At least 10 example configs
- Package installable via `pip install google-iris`
- External beta testers successfully using the library

---

**Report Prepared By:** Claude Code
**Last Updated:** November 16, 2025
**Report Version:** 1.0
