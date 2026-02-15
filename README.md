# Habitat Agent Benchmarking

> Evaluate embodied AI agent performance on standard navigation tasks with reproducible metrics using Facebook Research's Habitat platform.

## Overview

### What is this?

This workflow provides a structured framework for benchmarking embodied AI agents in simulated 3D environments. It runs agents through navigation episodes in photorealistic indoor scenes and measures how well they reach their goals using standard metrics like Success Rate and SPL (Success weighted by Path Length).

### Why use this?

Comparing agent performance across different approaches requires a consistent evaluation protocol. Without standardized benchmarking, researchers end up with ad-hoc evaluation scripts that are difficult to reproduce and compare. This workflow wraps the [Habitat Benchmark framework](https://github.com/facebookresearch/habitat-lab) into a clean, well-documented package with ready-to-use baseline agents and comparison utilities.

### When to use this?

Use this workflow when you need to:

- Measure how well a trained navigation policy performs on standard tasks
- Compare multiple agent strategies side by side with the same evaluation protocol
- Establish baseline numbers before developing a new agent architecture
- Prepare submissions for the [Habitat Challenge](https://aihabitat.org/challenge/)

**Example use cases:**
- Benchmarking a new PointNav policy against random and goal-follower baselines
- Evaluating a trained PPO checkpoint on Gibson or MP3D validation episodes
- Recording evaluation videos to visualize agent behavior and failure modes

---

## Quick Start

### Prerequisites

- Python 3.10+
- [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) installed with headless rendering support
- [Habitat-Lab](https://github.com/facebookresearch/habitat-lab) installed
- Test scene data (downloaded automatically or via `habitat-sim --headless --download-test-scenes`)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-facebookresearch-habitat-lab-agent-benchmarking.git
cd workflow-facebookresearch-habitat-lab-agent-benchmarking
pip install -r requirements.txt
```

### Basic Usage

```bash
# Evaluate the goal-follower baseline on test scenes (10 episodes)
python scripts/run_benchmark.py \
    --agent goal_follower \
    --config benchmark/nav/pointnav/pointnav_habitat_test.yaml \
    --num-episodes 10

# Compare all baseline agents side by side
python scripts/compare_agents.py \
    --agents random forward_only goal_follower \
    --num-episodes 10
```

---

## Project Structure

```
workflow-facebookresearch-habitat-lab-agent-benchmarking/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── tasks/                      # Task-specific benchmark configs
│   │   ├── pointnav_test.yaml      # PointNav on small test scenes
│   │   └── pointnav_gibson.yaml    # PointNav on Gibson val split
│   └── experiments/                # Multi-agent experiment configs
│       └── compare_baselines.yaml  # Baseline comparison setup
├── src/
│   ├── __init__.py
│   ├── agents/                     # Agent implementations
│   │   ├── __init__.py
│   │   ├── base.py                 # Abstract agent interface
│   │   ├── simple_agents.py        # Baseline agents (random, forward, goal-follower)
│   │   └── ppo_agent.py            # Trained PPO policy wrapper
│   ├── benchmark/                  # Evaluation framework
│   │   ├── __init__.py
│   │   ├── runner.py               # Core evaluation loop
│   │   └── metrics.py              # Metric aggregation and formatting
│   └── visualization/              # Result visualization
│       ├── __init__.py
│       ├── video.py                # Episode video generation
│       └── reporting.py            # JSON/CSV result export
├── scripts/                        # Entry points
│   ├── run_benchmark.py            # Evaluate a single agent
│   ├── compare_agents.py           # Compare multiple agents
│   └── record_video.py             # Record evaluation videos
└── tests/                          # Unit tests
    ├── __init__.py
    ├── test_agents.py              # Agent behavior tests
    └── test_metrics.py             # Metric utility tests
```

**Why this structure?** This is an evaluation/benchmarking workflow, so the repository separates concerns into three layers: **agents** (what gets evaluated), **benchmark** (how evaluation runs), and **visualization** (how results are reported). Config files are split between task definitions and experiment setups, and entry-point scripts in `scripts/` provide the command-line interface.

---

## Configuration

### Task Configs

Task configs (in `config/tasks/`) reference Habitat's built-in benchmark YAML files. They define the environment, observation space, action space, and success criteria.

| Config File | Task | Dataset | Notes |
|---|---|---|---|
| `pointnav_test.yaml` | PointNav | Habitat test scenes | Quick validation, small dataset |
| `pointnav_gibson.yaml` | PointNav | Gibson (val split) | Standard benchmark dataset |

### Experiment Configs

Experiment configs (in `config/experiments/`) define multi-agent comparison runs.

| Parameter | Description | Default |
|---|---|---|
| `task_config` | Path to the task benchmark config | `benchmark/nav/pointnav/pointnav_habitat_test.yaml` |
| `num_episodes` | Episodes to evaluate per agent | `10` |
| `agents` | List of agents with name, type, and params | See YAML file |
| `output_dir` | Where to save results | `results/` |

---

## Detailed Usage

### Step 1: Agent Implementation

The framework provides four built-in baseline agents:

| Agent | Strategy | Typical Success Rate |
|---|---|---|
| `random` | Random actions, stops near goal | ~1-3% |
| `forward_only` | Always moves forward, stops near goal | ~1-5% |
| `random_forward` | 80% forward, 20% random turns | ~2-5% |
| `goal_follower` | Turns toward goal bearing, then moves forward | ~40-60% |

To evaluate a **trained PPO policy**:

```bash
python scripts/run_benchmark.py \
    --agent ppo \
    --model-path checkpoints/pointnav_rgb.pth \
    --input-type rgb \
    --config benchmark/nav/pointnav/pointnav_gibson.yaml
```

To create a **custom agent**, subclass `AgentBase`:

```python
from src.agents.base import AgentBase

class MyAgent(AgentBase):
    def reset(self):
        pass  # Initialize episode state

    def act(self, observations):
        # Your policy logic here
        return {"action": 1}  # move forward
```

### Step 2: Task and Dataset Selection

Pass the appropriate config to `--config`:

```bash
# Quick test with small dataset
python scripts/run_benchmark.py --config benchmark/nav/pointnav/pointnav_habitat_test.yaml

# Full evaluation on Gibson
python scripts/run_benchmark.py --config benchmark/nav/pointnav/pointnav_gibson.yaml
```

### Step 3: Running Evaluation

```bash
# Single agent
python scripts/run_benchmark.py --agent goal_follower --num-episodes 50

# Multiple agents with comparison table
python scripts/compare_agents.py \
    --agents random forward_only goal_follower \
    --num-episodes 50 \
    --output-dir results/
```

### Step 4: Viewing Results

Results are saved as JSON and CSV in the output directory:

```bash
cat results/comparison.json    # Structured results with metadata
cat results/comparison.csv     # Spreadsheet-friendly format
```

### Step 5: Recording Videos

```bash
python scripts/record_video.py \
    --agent goal_follower \
    --num-episodes 3 \
    --output-dir videos/ \
    --fps 10
```

### Metrics Reference

| Metric | Description | Range |
|---|---|---|
| `distance_to_goal` | Final distance to goal (meters) | [0, inf) |
| `success` | 1 if agent stopped within success radius | {0, 1} |
| `spl` | Success weighted by Path Length | [0, 1] |
| `soft_spl` | Continuous SPL (rewards partial progress) | [0, 1] |

---

## Development

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run only agent tests
pytest tests/test_agents.py -v
```

### Adding a New Agent

1. Create a new file in `src/agents/`
2. Subclass `AgentBase` and implement `reset()` and `act()`
3. Register it in the `get_agent_by_name` factory if it should be available from the CLI
4. Add tests in `tests/`

---

## References

- [Habitat-Lab Repository](https://github.com/facebookresearch/habitat-lab) - Source implementation
- [Habitat-Sim Repository](https://github.com/facebookresearch/habitat-sim) - 3D simulator
- [Habitat Challenge](https://aihabitat.org/challenge/) - Annual embodied AI competition
- [Habitat 1.0 Paper](https://arxiv.org/abs/1904.01201) - Original research paper
- [Habitat Platform Documentation](https://aihabitat.org/docs/habitat-lab/) - Official docs

---

## License

This project is provided under the MIT License. The original Habitat-Lab code is licensed under the MIT License by Meta Platforms, Inc.
