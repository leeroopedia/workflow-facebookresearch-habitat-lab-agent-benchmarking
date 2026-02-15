"""
Simple baseline agents for Habitat benchmarking.

These agents implement hand-coded strategies that serve as lower-bound
baselines when evaluating trained policies. They operate on the
``pointgoal_with_gps_compass`` sensor, which provides (distance, angle)
to the goal in the agent's local coordinate frame.

Agents provided:
    - **RandomAgent**: Chooses random actions, stops when near the goal.
    - **ForwardOnlyAgent**: Always moves forward, stops when near the goal.
    - **RandomForwardAgent**: Moves forward 80% of the time, random turns otherwise.
    - **GoalFollowerAgent**: Turns toward the goal, then moves forward.
"""

from math import pi
from typing import Any, Dict, Union

import numpy as np

from src.agents.base import AgentBase

# Standard discrete action indices matching Habitat's default action space
ACTION_STOP = 0
ACTION_MOVE_FORWARD = 1
ACTION_TURN_LEFT = 2
ACTION_TURN_RIGHT = 3


class RandomAgent(AgentBase):
    """Agent that takes random navigation actions.

    Stops when the goal is within ``success_distance``, otherwise
    uniformly samples from {move_forward, turn_left, turn_right}.

    Args:
        success_distance: Distance threshold (meters) at which the agent
            issues a stop action.
        goal_sensor_uuid: Key in the observation dict for the goal sensor.
            The sensor value should be a 2-element array [distance, angle].
    """

    def __init__(
        self,
        success_distance: float = 0.2,
        goal_sensor_uuid: str = "pointgoal_with_gps_compass",
    ) -> None:
        self.success_distance = success_distance
        self.goal_sensor_uuid = goal_sensor_uuid

    def reset(self) -> None:
        pass

    def _is_goal_reached(self, observations: Dict[str, Any]) -> bool:
        """Check if the agent is within stopping distance of the goal."""
        dist = observations[self.goal_sensor_uuid][0]
        return float(dist) <= self.success_distance

    def act(self, observations: Dict[str, Any]) -> Dict[str, int]:
        """Return a random action, or stop if near the goal.

        Args:
            observations: Current sensor observations.

        Returns:
            Action dictionary with ``"action"`` key.
        """
        if self._is_goal_reached(observations):
            return {"action": ACTION_STOP}

        action = np.random.choice(
            [ACTION_MOVE_FORWARD, ACTION_TURN_LEFT, ACTION_TURN_RIGHT]
        )
        return {"action": int(action)}


class ForwardOnlyAgent(RandomAgent):
    """Agent that always moves forward until the goal is reached.

    This is the simplest possible baseline: advance in a straight line
    regardless of goal direction, and stop when close enough.

    Args:
        success_distance: Distance threshold (meters) for stopping.
        goal_sensor_uuid: Key in the observation dict for the goal sensor.
    """

    def act(self, observations: Dict[str, Any]) -> Dict[str, int]:
        if self._is_goal_reached(observations):
            return {"action": ACTION_STOP}
        return {"action": ACTION_MOVE_FORWARD}


class RandomForwardAgent(RandomAgent):
    """Agent that moves forward with 80% probability.

    A slightly better baseline than pure random: the agent is biased
    toward forward motion with occasional random turns.

    Args:
        success_distance: Distance threshold (meters) for stopping.
        goal_sensor_uuid: Key in the observation dict for the goal sensor.
        forward_probability: Probability of moving forward vs. turning.
    """

    def __init__(
        self,
        success_distance: float = 0.2,
        goal_sensor_uuid: str = "pointgoal_with_gps_compass",
        forward_probability: float = 0.8,
    ) -> None:
        super().__init__(success_distance, goal_sensor_uuid)
        self.forward_probability = forward_probability

    def act(self, observations: Dict[str, Any]) -> Dict[str, int]:
        if self._is_goal_reached(observations):
            return {"action": ACTION_STOP}

        if np.random.uniform() < self.forward_probability:
            return {"action": ACTION_MOVE_FORWARD}

        action = np.random.choice([ACTION_TURN_LEFT, ACTION_TURN_RIGHT])
        return {"action": int(action)}


class GoalFollowerAgent(RandomAgent):
    """Agent that heuristically turns toward the goal then moves forward.

    Uses the bearing angle from ``pointgoal_with_gps_compass`` to decide
    whether to turn left, turn right, or move forward. This provides a
    reasonable navigation baseline without any learned components.

    Args:
        success_distance: Distance threshold (meters) for stopping.
        goal_sensor_uuid: Key in the observation dict for the goal sensor.
        angle_threshold: Angle (radians) within which the agent moves
            forward instead of turning. Default is 15 degrees.
    """

    def __init__(
        self,
        success_distance: float = 0.2,
        goal_sensor_uuid: str = "pointgoal_with_gps_compass",
        angle_threshold: float = None,
    ) -> None:
        super().__init__(success_distance, goal_sensor_uuid)
        if angle_threshold is None:
            angle_threshold = float(np.deg2rad(15))
        self.angle_threshold = angle_threshold

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """Normalize angle to [-pi, pi]."""
        if angle < -pi:
            angle = 2.0 * pi + angle
        if angle > pi:
            angle = -2.0 * pi + angle
        return angle

    def _turn_towards_goal(self, angle_to_goal: float) -> int:
        """Choose a turn direction to face the goal."""
        if angle_to_goal > pi or (angle_to_goal < 0 and angle_to_goal > -pi):
            return ACTION_TURN_RIGHT
        return ACTION_TURN_LEFT

    def act(self, observations: Dict[str, Any]) -> Dict[str, int]:
        if self._is_goal_reached(observations):
            return {"action": ACTION_STOP}

        angle_to_goal = self._normalize_angle(
            float(observations[self.goal_sensor_uuid][1])
        )

        if abs(angle_to_goal) < self.angle_threshold:
            return {"action": ACTION_MOVE_FORWARD}

        return {"action": self._turn_towards_goal(angle_to_goal)}


def get_agent_by_name(
    agent_name: str,
    success_distance: float = 0.2,
    goal_sensor_uuid: str = "pointgoal_with_gps_compass",
) -> AgentBase:
    """Factory function to instantiate an agent by name.

    Args:
        agent_name: One of ``"random"``, ``"forward_only"``,
            ``"random_forward"``, or ``"goal_follower"``.
        success_distance: Distance threshold for the stop action.
        goal_sensor_uuid: Observation key for the goal sensor.

    Returns:
        An instantiated agent.

    Raises:
        ValueError: If ``agent_name`` is not recognized.
    """
    agents = {
        "random": RandomAgent,
        "forward_only": ForwardOnlyAgent,
        "random_forward": RandomForwardAgent,
        "goal_follower": GoalFollowerAgent,
    }
    if agent_name not in agents:
        raise ValueError(
            f"Unknown agent: {agent_name!r}. "
            f"Available agents: {list(agents.keys())}"
        )
    return agents[agent_name](
        success_distance=success_distance,
        goal_sensor_uuid=goal_sensor_uuid,
    )
