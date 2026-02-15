"""
Tests for metric aggregation and formatting utilities.
"""

import pytest

from src.benchmark.metrics import (
    aggregate_metrics,
    format_metrics,
    print_metrics_table,
)


class TestAggregateMetrics:
    def test_average_single_episode(self):
        result = aggregate_metrics([{"success": 1.0, "spl": 0.8}])
        assert result["success"] == pytest.approx(1.0)
        assert result["spl"] == pytest.approx(0.8)

    def test_average_multiple_episodes(self):
        episodes = [
            {"success": 1.0, "spl": 0.8},
            {"success": 0.0, "spl": 0.0},
        ]
        result = aggregate_metrics(episodes)
        assert result["success"] == pytest.approx(0.5)
        assert result["spl"] == pytest.approx(0.4)

    def test_empty_list(self):
        assert aggregate_metrics([]) == {}


class TestFormatMetrics:
    def test_basic_formatting(self):
        text = format_metrics({"spl": 0.451, "success": 0.8})
        assert "spl" in text
        assert "success" in text

    def test_empty_metrics(self):
        assert format_metrics({}) == "(no metrics)"


class TestPrintMetricsTable:
    def test_two_agents(self):
        results = {
            "random": {"success": 0.01, "spl": 0.005},
            "goal_follower": {"success": 0.55, "spl": 0.40},
        }
        table = print_metrics_table(results)
        assert "random" in table
        assert "goal_follower" in table
        assert "success" in table
        assert "spl" in table

    def test_empty_results(self):
        assert print_metrics_table({}) == "(no results)"
