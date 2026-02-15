"""
Metric aggregation and formatting utilities.

Handles computing summary statistics from per-episode metric dictionaries
and formatting them for display.

Standard Habitat navigation metrics:
    - **distance_to_goal**: Final distance (meters) from the agent to the goal.
    - **success**: 1.0 if the agent stopped within the success radius, else 0.0.
    - **spl**: Success weighted by Path Length — measures efficiency.
    - **soft_spl**: Continuous SPL variant that rewards partial progress.
"""

import logging
from collections import defaultdict
from typing import Dict, List

logger = logging.getLogger(__name__)


def aggregate_metrics(
    episode_metrics: List[Dict[str, float]],
) -> Dict[str, float]:
    """Compute mean values across a list of per-episode metrics.

    Args:
        episode_metrics: List of metric dictionaries, one per episode.
            All dictionaries should have the same keys.

    Returns:
        Dictionary mapping metric names to their mean values.

    Example::

        metrics_list = [
            {"success": 1.0, "spl": 0.8},
            {"success": 0.0, "spl": 0.0},
        ]
        avg = aggregate_metrics(metrics_list)
        # avg == {"success": 0.5, "spl": 0.4}
    """
    if not episode_metrics:
        return {}

    sums: Dict[str, float] = defaultdict(float)
    for ep_metrics in episode_metrics:
        for key, value in ep_metrics.items():
            sums[key] += value

    n = len(episode_metrics)
    return {key: value / n for key, value in sums.items()}


def format_metrics(
    metrics: Dict[str, float],
    precision: int = 4,
) -> str:
    """Format a metrics dictionary as a human-readable string.

    Args:
        metrics: Dictionary of metric name to value.
        precision: Number of decimal places.

    Returns:
        Multi-line string with one metric per line, sorted alphabetically.

    Example::

        >>> format_metrics({"spl": 0.45123, "success": 0.8})
        'spl:     0.4512\\nsuccess: 0.8000'
    """
    if not metrics:
        return "(no metrics)"

    max_key_len = max(len(k) for k in metrics)
    lines = []
    for key in sorted(metrics.keys()):
        value = metrics[key]
        lines.append(f"{key:<{max_key_len}}: {value:.{precision}f}")

    return "\n".join(lines)


def print_metrics_table(
    results: Dict[str, Dict[str, float]],
    precision: int = 4,
) -> str:
    """Format a comparison table of metrics from multiple agents.

    Args:
        results: Mapping from agent name to its metrics dictionary.
        precision: Number of decimal places.

    Returns:
        A formatted table string comparing all agents side by side.

    Example::

        results = {
            "random": {"success": 0.01, "spl": 0.005},
            "goal_follower": {"success": 0.55, "spl": 0.40},
        }
        print(print_metrics_table(results))
    """
    if not results:
        return "(no results)"

    # Collect all metric names
    all_metrics = sorted(
        set(key for agent_metrics in results.values() for key in agent_metrics)
    )
    agent_names = list(results.keys())

    # Compute column widths
    metric_col_width = max(len(m) for m in all_metrics) if all_metrics else 6
    metric_col_width = max(metric_col_width, 6)  # minimum "Metric"
    agent_col_width = max(
        max((len(name) for name in agent_names), default=5),
        precision + 4,
    )

    # Header
    header = f"{'Metric':<{metric_col_width}}"
    for name in agent_names:
        header += f"  {name:>{agent_col_width}}"
    separator = "-" * len(header)

    # Rows
    rows = [header, separator]
    for metric in all_metrics:
        row = f"{metric:<{metric_col_width}}"
        for name in agent_names:
            value = results[name].get(metric, float("nan"))
            row += f"  {value:>{agent_col_width}.{precision}f}"
        rows.append(row)

    return "\n".join(rows)
