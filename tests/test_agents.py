"""
Tests for baseline agent implementations.

These tests verify agent behavior without requiring a full Habitat environment,
using mock observations that match the expected sensor format.
"""

import numpy as np
import pytest

from src.agents.simple_agents import (
    ACTION_MOVE_FORWARD,
    ACTION_STOP,
    ACTION_TURN_LEFT,
    ACTION_TURN_RIGHT,
    ForwardOnlyAgent,
    GoalFollowerAgent,
    RandomAgent,
    RandomForwardAgent,
    get_agent_by_name,
)


def _make_obs(distance: float = 5.0, angle: float = 0.0) -> dict:
    """Create mock observations with a goal sensor reading."""
    return {
        "pointgoal_with_gps_compass": np.array([distance, angle], dtype=np.float32)
    }


class TestRandomAgent:
    def test_stops_when_goal_reached(self):
        agent = RandomAgent(success_distance=0.2)
        agent.reset()
        obs = _make_obs(distance=0.1)
        action = agent.act(obs)
        assert action["action"] == ACTION_STOP

    def test_does_not_stop_when_far(self):
        agent = RandomAgent(success_distance=0.2)
        agent.reset()
        np.random.seed(42)
        obs = _make_obs(distance=5.0)
        action = agent.act(obs)
        assert action["action"] in (ACTION_MOVE_FORWARD, ACTION_TURN_LEFT, ACTION_TURN_RIGHT)


class TestForwardOnlyAgent:
    def test_always_moves_forward(self):
        agent = ForwardOnlyAgent(success_distance=0.2)
        agent.reset()
        obs = _make_obs(distance=5.0)
        for _ in range(10):
            action = agent.act(obs)
            assert action["action"] == ACTION_MOVE_FORWARD

    def test_stops_at_goal(self):
        agent = ForwardOnlyAgent(success_distance=0.2)
        agent.reset()
        obs = _make_obs(distance=0.05)
        action = agent.act(obs)
        assert action["action"] == ACTION_STOP


class TestGoalFollowerAgent:
    def test_moves_forward_when_facing_goal(self):
        agent = GoalFollowerAgent(success_distance=0.2)
        agent.reset()
        obs = _make_obs(distance=5.0, angle=0.0)
        action = agent.act(obs)
        assert action["action"] == ACTION_MOVE_FORWARD

    def test_turns_when_goal_is_behind(self):
        agent = GoalFollowerAgent(success_distance=0.2)
        agent.reset()
        obs = _make_obs(distance=5.0, angle=1.5)  # ~86 degrees
        action = agent.act(obs)
        assert action["action"] in (ACTION_TURN_LEFT, ACTION_TURN_RIGHT)

    def test_stops_at_goal(self):
        agent = GoalFollowerAgent(success_distance=0.2)
        agent.reset()
        obs = _make_obs(distance=0.1, angle=0.5)
        action = agent.act(obs)
        assert action["action"] == ACTION_STOP


class TestAgentFactory:
    def test_creates_known_agents(self):
        for name in ("random", "forward_only", "random_forward", "goal_follower"):
            agent = get_agent_by_name(name)
            assert agent is not None

    def test_raises_on_unknown_agent(self):
        with pytest.raises(ValueError, match="Unknown agent"):
            get_agent_by_name("nonexistent_agent")
