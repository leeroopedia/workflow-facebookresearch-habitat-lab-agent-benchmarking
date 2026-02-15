"""
Benchmark runner for evaluating agents across evaluation episodes.

This module implements the core evaluation loop that runs an agent through
a set of episodes and collects metrics. It mirrors the ``habitat.Benchmark``
class from the upstream repository, adapted as a standalone, well-documented
implementation.

Usage::

    from src.benchmark.runner import BenchmarkRunner
    from src.agents.simple_agents import GoalFollowerAgent

    runner = BenchmarkRunner(config_path="config/tasks/pointnav_test.yaml")
    agent = GoalFollowerAgent(success_distance=0.2)
    metrics = runner.evaluate(agent, num_episodes=10)
    print(metrics)
"""

import logging
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np
from tqdm import tqdm

from src.agents.base import AgentBase
from src.benchmark.metrics import aggregate_metrics, format_metrics

logger = logging.getLogger(__name__)


class BenchmarkRunner:
    """Runs agent evaluation on Habitat environments.

    Creates a Habitat :class:`habitat.Env` from a configuration file and
    evaluates an agent across episodes, collecting per-episode metrics and
    returning averaged results.

    Args:
        config_path: Path to a Habitat benchmark YAML config file.
            This should specify the task, dataset, simulator, and
            measurement settings.

    Example::

        runner = BenchmarkRunner("config/tasks/pointnav_test.yaml")
        metrics = runner.evaluate(agent, num_episodes=10)
    """

    def __init__(self, config_path: str) -> None:
        try:
            import habitat
        except ImportError:
            raise ImportError(
                "BenchmarkRunner requires habitat-lab. "
                "Install it with: pip install habitat-lab"
            )

        config = habitat.get_config(config_path)
        self._env = habitat.Env(config=config)
        logger.info(
            "Created evaluation environment with %d episodes",
            len(self._env.episodes),
        )

    @property
    def num_episodes(self) -> int:
        """Total number of episodes available in the dataset."""
        return len(self._env.episodes)

    def evaluate(
        self,
        agent: AgentBase,
        num_episodes: Optional[int] = None,
    ) -> Dict[str, float]:
        """Run agent evaluation and return aggregated metrics.

        For each episode, the environment is reset, the agent's ``reset()``
        is called, and then the agent acts until the episode terminates.
        Episode metrics are collected and averaged across all episodes.

        Args:
            agent: Agent to evaluate. Must implement ``reset()`` and ``act()``.
            num_episodes: Number of episodes to evaluate. If ``None``,
                evaluates all episodes in the dataset.

        Returns:
            Dictionary mapping metric names to their mean values across
            all evaluated episodes. Standard navigation metrics include
            ``"distance_to_goal"``, ``"success"``, ``"spl"``, and
            ``"soft_spl"``.

        Raises:
            ValueError: If ``num_episodes`` exceeds the dataset size or is
                not positive.
        """
        total_episodes = len(self._env.episodes)

        if num_episodes is None:
            num_episodes = total_episodes
        if num_episodes > total_episodes:
            raise ValueError(
                f"num_episodes ({num_episodes}) exceeds available episodes "
                f"({total_episodes})"
            )
        if num_episodes <= 0:
            raise ValueError("num_episodes must be positive")

        logger.info("Starting evaluation for %d episodes", num_episodes)

        all_episode_metrics: List[Dict[str, float]] = []
        count = 0

        pbar = tqdm(total=num_episodes, desc="Evaluating", unit="episode")
        while count < num_episodes:
            observations = self._env.reset()
            agent.reset()

            while not self._env.episode_over:
                action = agent.act(observations)
                observations = self._env.step(action)

            episode_metrics = self._env.get_metrics()
            flat_metrics = _flatten_metrics(episode_metrics)
            all_episode_metrics.append(flat_metrics)

            count += 1
            pbar.update(1)

        pbar.close()

        avg_metrics = aggregate_metrics(all_episode_metrics)
        logger.info("Evaluation complete. Results:\n%s", format_metrics(avg_metrics))

        return avg_metrics

    def close(self) -> None:
        """Release environment resources."""
        if self._env is not None:
            self._env.close()
            self._env = None

    def __del__(self) -> None:
        self.close()


def _flatten_metrics(metrics: Dict[str, Any]) -> Dict[str, float]:
    """Flatten a possibly nested metrics dict into a flat dict of floats.

    Nested dicts are flattened with ``"/"`` separators, e.g.
    ``{"foo": {"bar": 1.0}}`` becomes ``{"foo/bar": 1.0}``.
    """
    flat: Dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                flat[f"{key}/{sub_key}"] = float(sub_value)
        else:
            flat[key] = float(value)
    return flat
