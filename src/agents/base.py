"""
Abstract base class for Habitat benchmark agents.

All agents evaluated through the Benchmark framework must implement the
``reset()`` and ``act()`` methods defined here. This mirrors the
``habitat.Agent`` interface from the upstream Habitat-Lab repository.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Union

import numpy as np


class AgentBase(ABC):
    """Abstract agent interface for Habitat benchmarking.

    Subclass this and implement ``reset`` and ``act`` to create an agent
    that can be evaluated with :class:`src.benchmark.runner.BenchmarkRunner`.

    Example::

        class MyAgent(AgentBase):
            def reset(self) -> None:
                pass

            def act(self, observations: dict) -> dict:
                return {"action": 1}  # always move forward
    """

    @abstractmethod
    def reset(self) -> None:
        """Called before each new evaluation episode.

        Use this to clear any internal state (hidden states, history, etc.).
        """
        raise NotImplementedError

    @abstractmethod
    def act(
        self, observations: Dict[str, Any]
    ) -> Union[int, str, Dict[str, Any]]:
        """Select an action given the current observations.

        Args:
            observations: Dictionary of sensor readings from the environment.
                Typical keys include ``"rgb"``, ``"depth"``, and
                ``"pointgoal_with_gps_compass"``.

        Returns:
            An action to execute. Can be an integer action index, a string
            action name, or a dictionary ``{"action": <value>}``.
        """
        raise NotImplementedError
