#!/usr/bin/env python3
"""
Evaluate a single agent on a Habitat navigation task.

Runs one of the built-in baseline agents (or a trained PPO policy) through
the Habitat Benchmark evaluation loop and reports standard metrics.

Usage:
    # Evaluate the goal-follower agent on test scenes (10 episodes)
    python scripts/run_benchmark.py \\
        --agent goal_follower \\
        --config benchmark/nav/pointnav/pointnav_habitat_test.yaml \\
        --num-episodes 10

    # Evaluate a trained PPO model
    python scripts/run_benchmark.py \\
        --agent ppo \\
        --model-path checkpoints/pointnav_rgb.pth \\
        --input-type rgb \\
        --config benchmark/nav/pointnav/pointnav_gibson.yaml

    # Show all options
    python scripts/run_benchmark.py --help
"""

import argparse
import json
import logging
import os
import sys

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.agents.simple_agents import get_agent_by_name
from src.benchmark.metrics import format_metrics
from src.visualization.reporting import save_results_json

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
        "--agent",
        type=str,
        default="goal_follower",
        choices=["random", "forward_only", "random_forward", "goal_follower", "ppo"],
        help="Agent to evaluate. Default: goal_follower",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="benchmark/nav/pointnav/pointnav_habitat_test.yaml",
        help="Habitat benchmark config YAML path.",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=None,
        help="Number of episodes to evaluate (default: all in dataset).",
    )
    parser.add_argument(
        "--success-distance",
        type=float,
        default=0.2,
        help="Distance threshold (meters) for goal success. Default: 0.2",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save results as JSON. Default: results/<agent>.json",
    )

    # PPO-specific arguments
    ppo_group = parser.add_argument_group("PPO Agent Options")
    ppo_group.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to the PPO model checkpoint (.pth).",
    )
    ppo_group.add_argument(
        "--input-type",
        type=str,
        default="rgb",
        choices=["blind", "rgb", "depth", "rgbd"],
        help="Observation modality for the PPO agent. Default: rgb",
    )
    ppo_group.add_argument(
        "--hidden-size",
        type=int,
        default=512,
        help="RNN hidden size for the PPO policy. Default: 512",
    )
    ppo_group.add_argument(
        "--gpu-id",
        type=int,
        default=0,
        help="GPU device index. Default: 0",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # --- Build agent ---
    if args.agent == "ppo":
        from src.agents.ppo_agent import PPOAgent, PPOAgentConfig

        config = PPOAgentConfig(
            input_type=args.input_type,
            model_path=args.model_path or "",
            hidden_size=args.hidden_size,
            gpu_id=args.gpu_id,
        )
        agent = PPOAgent(config)
        logger.info("Created PPO agent (input=%s)", args.input_type)
    else:
        agent = get_agent_by_name(
            args.agent,
            success_distance=args.success_distance,
        )
        logger.info("Created %s agent", args.agent)

    # --- Run benchmark ---
    import habitat

    benchmark = habitat.Benchmark(config_paths=args.config)
    metrics = benchmark.evaluate(agent, num_episodes=args.num_episodes)

    # --- Report results ---
    print("\n" + "=" * 50)
    print("BENCHMARK RESULTS")
    print("=" * 50)
    print(f"Agent:    {args.agent}")
    print(f"Config:   {args.config}")
    print(f"Episodes: {args.num_episodes or 'all'}")
    print("-" * 50)
    for key in sorted(metrics.keys()):
        print(f"  {key}: {metrics[key]:.4f}")
    print("=" * 50)

    # --- Save results ---
    output_path = args.output or os.path.join("results", f"{args.agent}.json")
    save_results_json(
        results=metrics,
        output_path=output_path,
        metadata={
            "agent": args.agent,
            "config": args.config,
            "num_episodes": args.num_episodes,
        },
    )


if __name__ == "__main__":
    main()
