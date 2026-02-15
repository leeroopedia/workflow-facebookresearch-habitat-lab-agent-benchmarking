"""
Benchmark framework for evaluating agents on Habitat tasks.

Provides the :class:`BenchmarkRunner` which manages environment creation,
episode iteration, metric collection, and result aggregation.
"""

from src.benchmark.runner import BenchmarkRunner

__all__ = ["BenchmarkRunner"]
