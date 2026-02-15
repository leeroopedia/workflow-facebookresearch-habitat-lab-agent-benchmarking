#!/usr/bin/env python3
"""
Compare multiple agents on the same Habitat task.

Evaluates several baseline agents on the same task and dataset, then
produces a side-by-side comparison table and saves results to JSON and CSV.

Usage:
    # Compare all baselines using experiment config
    python scripts/compare_agents.py \\
        --experiment-config config/experiments/compare_baselines.yaml

    # Quick comparison of two agents on test scenes
    python scripts/compare_agents.py \\
        --agents random goal_follower \\
        --config benchmark/nav/pointnav/pointnav_habitat_test.yaml \\
        --num-episodes 5

    # Show all options
    python scripts/compare_agents.py --help
"""

import argparse
import logging
import os
import sys

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.agents.simple_agents import get_agent_by_name
from src.benchmark.metrics import print_metrics_table
from src.visualization.reporting import save_results_csv, save_results_json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--agents",
        nargs="+",
        default=["random", "forward_only", "goal_follower"],
        choices=["random", "forward_only", "random_forward", "goal_follower"],
        help="Agents to evaluate and compare. Default: random forward_only goal_follower",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="benchmark/nav/pointnav/pointnav_habitat_test.yaml",
        help="Habitat benchmark config YAML path.",
    )
    parser.add_argument(
        "--experiment-config",
        type=str,
        default=None,
        help="Path to YAML experiment config (overrides --agents and --config).",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=None,
        help="Number of episodes per agent (default: all in dataset).",
    )
    parser.add_argument(
        "--success-distance",
        type=float,
        default=0.2,
        help="Distance threshold (meters) for goal success. Default: 0.2",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory for output files. Default: results/",
    )

    return parser.parse_args()


def load_experiment_config(path: str) -> dict:
    """Load experiment configuration from a YAML file."""
    import yaml

    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    args = parse_args()

    agent_names = args.agents
    task_config = args.config
    num_episodes = args.num_episodes

    # Override from experiment config if provided
    if args.experiment_config:
        exp = load_experiment_config(args.experiment_config)
        task_config = exp.get("task_config", task_config)
        num_episodes = exp.get("num_episodes", num_episodes)
        agent_names = [a["name"] for a in exp.get("agents", [])]
        if not agent_names:
            agent_names = args.agents
        logger.info("Loaded experiment config from %s", args.experiment_config)

    # --- Evaluate each agent ---
    import habitat

    all_results = {}
    for agent_name in agent_names:
        logger.info("Evaluating agent: %s", agent_name)
        agent = get_agent_by_name(
            agent_name, success_distance=args.success_distance
        )

        benchmark = habitat.Benchmark(config_paths=task_config)
        metrics = benchmark.evaluate(agent, num_episodes=num_episodes)
        all_results[agent_name] = metrics

        logger.info(
            "%s - success: %.4f, spl: %.4f",
            agent_name,
            metrics.get("success", 0.0),
            metrics.get("spl", 0.0),
        )

    # --- Print comparison table ---
    print("\n" + "=" * 60)
    print("AGENT COMPARISON")
    print("=" * 60)
    print(f"Config:   {task_config}")
    print(f"Episodes: {num_episodes or 'all'}")
    print("-" * 60)
    print(print_metrics_table(all_results))
    print("=" * 60)

    # --- Save results ---
    os.makedirs(args.output_dir, exist_ok=True)

    save_results_json(
        results=all_results,
        output_path=os.path.join(args.output_dir, "comparison.json"),
        metadata={
            "agents": agent_names,
            "config": task_config,
            "num_episodes": num_episodes,
        },
    )
    save_results_csv(
        results=all_results,
        output_path=os.path.join(args.output_dir, "comparison.csv"),
    )

    logger.info("Results saved to %s/", args.output_dir)


if __name__ == "__main__":
    main()
