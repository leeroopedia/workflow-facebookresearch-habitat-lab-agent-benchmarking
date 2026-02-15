#!/usr/bin/env python3
"""
Record evaluation videos with top-down map visualization.

Runs an agent through a few episodes and records first-person RGB
observations alongside a top-down map showing the agent's trajectory.

Usage:
    # Record 3 episodes with the goal-follower agent
    python scripts/record_video.py \\
        --agent goal_follower \\
        --num-episodes 3 \\
        --output-dir videos/

    # Show all options
    python scripts/record_video.py --help
"""

import argparse
import logging
import os
import sys

import numpy as np

# Allow imports from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.agents.simple_agents import get_agent_by_name
from src.visualization.video import images_to_video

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
        choices=["random", "forward_only", "random_forward", "goal_follower"],
        help="Agent to record. Default: goal_follower",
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
        default=3,
        help="Number of episodes to record. Default: 3",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="videos",
        help="Directory to save videos. Default: videos/",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="Frames per second. Default: 10",
    )
    parser.add_argument(
        "--success-distance",
        type=float,
        default=0.2,
        help="Distance threshold (meters) for goal success. Default: 0.2",
    )

    return parser.parse_args()


def draw_top_down_map(info: dict, output_size: int) -> np.ndarray:
    """Render the top-down map from episode info."""
    try:
        from habitat.utils.visualizations import maps

        return maps.colorize_draw_agent_and_fit_to_height(
            info["top_down_map"], output_size
        )
    except (ImportError, KeyError):
        return np.zeros((output_size, output_size, 3), dtype=np.uint8)


def main() -> None:
    args = parse_args()

    import habitat

    agent = get_agent_by_name(
        args.agent, success_distance=args.success_distance
    )

    # Enable top-down map measurement for visualization
    config = habitat.get_config(
        config_path=args.config,
        overrides=[
            "+habitat/task/measurements@habitat.task.measurements.top_down_map=top_down_map"
        ],
    )

    env = habitat.Env(config=config)
    logger.info("Recording %d episodes with %s agent", args.num_episodes, args.agent)

    os.makedirs(args.output_dir, exist_ok=True)

    for episode_idx in range(args.num_episodes):
        observations = env.reset()
        agent.reset()
        frames = []

        while not env.episode_over:
            action = agent.act(observations)
            observations = env.step(action)
            info = env.get_metrics()

            rgb = observations.get("rgb")
            if rgb is not None:
                if "top_down_map" in info:
                    top_down = draw_top_down_map(info, rgb.shape[0])
                    frame = np.concatenate([rgb, top_down], axis=1)
                else:
                    frame = rgb
                frames.append(frame)

        video_name = f"{args.agent}_episode_{episode_idx:03d}"
        video_path = images_to_video(
            frames, args.output_dir, video_name, fps=args.fps
        )
        metrics = env.get_metrics()
        logger.info(
            "Episode %d: %d frames, success=%.1f, spl=%.3f -> %s",
            episode_idx,
            len(frames),
            metrics.get("success", 0.0),
            metrics.get("spl", 0.0),
            video_path,
        )

    env.close()
    logger.info("Videos saved to %s/", args.output_dir)


if __name__ == "__main__":
    main()
