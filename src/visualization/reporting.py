"""
Result persistence utilities for benchmark outputs.

Saves evaluation results to JSON and CSV formats for downstream analysis,
dashboarding, or comparison across experiments.
"""

import csv
import json
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def save_results_json(
    results: Dict[str, Any],
    output_path: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Save benchmark results to a JSON file.

    Args:
        results: Dictionary of metric name to value, or a nested structure
            with per-agent results.
        output_path: Path to the output JSON file.
        metadata: Optional metadata dict (agent name, config, timestamp, etc.)
            to include alongside results.

    Returns:
        Path to the saved JSON file.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    output = {}
    if metadata:
        output["metadata"] = metadata
    output["results"] = results

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)

    logger.info("Saved results to %s", output_path)
    return output_path


def save_results_csv(
    results: Dict[str, Dict[str, float]],
    output_path: str,
) -> str:
    """Save multi-agent comparison results to a CSV file.

    Args:
        results: Mapping from agent name to its metrics dictionary.
        output_path: Path to the output CSV file.

    Returns:
        Path to the saved CSV file.

    Example::

        results = {
            "random": {"success": 0.01, "spl": 0.005},
            "goal_follower": {"success": 0.55, "spl": 0.40},
        }
        save_results_csv(results, "results/comparison.csv")
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    all_metrics = sorted(
        set(key for agent_metrics in results.values() for key in agent_metrics)
    )

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["agent"] + all_metrics)
        for agent_name in sorted(results.keys()):
            row = [agent_name]
            for metric in all_metrics:
                row.append(results[agent_name].get(metric, ""))
            writer.writerow(row)

    logger.info("Saved CSV results to %s", output_path)
    return output_path
