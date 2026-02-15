"""
PPO policy agent wrapper for Habitat benchmarking.

Wraps a trained PPO checkpoint (with ResNet visual encoder + RNN) into the
agent interface so it can be evaluated through the Benchmark framework.
This corresponds to the ``PPOAgent`` class from ``habitat-baselines``.

Requires ``habitat-baselines`` and a compatible model checkpoint.
"""

import logging
import random
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import torch
from gym.spaces import Box
from gym.spaces import Dict as SpaceDict
from gym.spaces import Discrete

from src.agents.base import AgentBase

logger = logging.getLogger(__name__)


@dataclass
class PPOAgentConfig:
    """Configuration for loading a trained PPO agent.

    Attributes:
        input_type: Observation modality. One of ``"rgb"``, ``"depth"``,
            ``"rgbd"``, or ``"blind"``.
        model_path: Path to the ``.pth`` checkpoint file.
        resolution: Spatial resolution of visual observations (height=width).
        hidden_size: Dimensionality of the RNN hidden state.
        random_seed: Seed for reproducibility.
        gpu_id: CUDA device index. Falls back to CPU if unavailable.
        goal_sensor_uuid: Observation key for the goal sensor.
    """

    input_type: str = "rgb"
    model_path: str = ""
    resolution: int = 256
    hidden_size: int = 512
    random_seed: int = 7
    gpu_id: int = 0
    goal_sensor_uuid: str = "pointgoal_with_gps_compass"


class PPOAgent(AgentBase):
    """Agent that wraps a trained PPO policy for benchmark evaluation.

    Loads a ResNet + RNN policy from a checkpoint and performs inference
    at each step. This agent requires ``habitat-baselines`` to be installed.

    Args:
        config: Agent configuration specifying the model path and settings.

    Raises:
        ImportError: If ``habitat-baselines`` is not installed.

    Example::

        config = PPOAgentConfig(
            input_type="rgb",
            model_path="checkpoints/pointnav_rgb.pth",
        )
        agent = PPOAgent(config)
        # Use with BenchmarkRunner or habitat.Benchmark
    """

    def __init__(self, config: PPOAgentConfig) -> None:
        try:
            from habitat_baselines.rl.ddppo.policy import (
                PointNavResNetPolicy,
            )
            from habitat_baselines.utils.common import batch_obs
        except ImportError:
            raise ImportError(
                "PPOAgent requires habitat-baselines. "
                "Install it with: pip install habitat-baselines"
            )

        self._batch_obs = batch_obs
        self.config = config

        # Build observation space matching the config
        spaces: Dict[str, Box] = {
            config.goal_sensor_uuid: Box(
                low=np.finfo(np.float32).min,
                high=np.finfo(np.float32).max,
                shape=(2,),
                dtype=np.float32,
            )
        }

        if config.input_type in ("depth", "rgbd"):
            spaces["depth"] = Box(
                low=0, high=1,
                shape=(config.resolution, config.resolution, 1),
                dtype=np.float32,
            )

        if config.input_type in ("rgb", "rgbd"):
            spaces["rgb"] = Box(
                low=0, high=255,
                shape=(config.resolution, config.resolution, 3),
                dtype=np.uint8,
            )

        observation_space = SpaceDict(spaces)
        action_space = Discrete(4)

        # Device selection
        self.device = (
            torch.device(f"cuda:{config.gpu_id}")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.hidden_size = config.hidden_size

        # Reproducibility
        random.seed(config.random_seed)
        torch.manual_seed(config.random_seed)
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic = True

        # Build policy
        self.actor_critic = PointNavResNetPolicy(
            observation_space=observation_space,
            action_space=action_space,
            hidden_size=self.hidden_size,
            normalize_visual_inputs="rgb" in spaces,
        )
        self.actor_critic.to(self.device)

        # Load checkpoint
        if config.model_path:
            ckpt = torch.load(config.model_path, map_location=self.device)
            self.actor_critic.load_state_dict(
                {
                    k[len("actor_critic."):]: v
                    for k, v in ckpt["state_dict"].items()
                    if "actor_critic" in k
                }
            )
            logger.info("Loaded model checkpoint from %s", config.model_path)
        else:
            logger.warning(
                "No model checkpoint provided — evaluating a random policy."
            )

        self._hidden_states: Optional[torch.Tensor] = None
        self._not_done_masks: Optional[torch.Tensor] = None
        self._prev_actions: Optional[torch.Tensor] = None

    def reset(self) -> None:
        """Reset recurrent hidden states for a new episode."""
        self._hidden_states = torch.zeros(
            1,
            self.actor_critic.net.num_recurrent_layers,
            self.hidden_size,
            device=self.device,
        )
        self._not_done_masks = torch.zeros(
            1, 1, device=self.device, dtype=torch.bool
        )
        self._prev_actions = torch.zeros(
            1, 1, dtype=torch.long, device=self.device
        )

    def act(self, observations: Dict[str, Any]) -> Dict[str, int]:
        """Run policy inference and return the chosen action.

        Args:
            observations: Sensor observations from the environment.

        Returns:
            Action dictionary ``{"action": <int>}``.
        """
        batch = self._batch_obs([observations], device=self.device)
        with torch.no_grad():
            action_data = self.actor_critic.act(
                batch,
                self._hidden_states,
                self._prev_actions,
                self._not_done_masks,
                deterministic=False,
            )
            self._hidden_states = action_data.rnn_hidden_states
            self._not_done_masks.fill_(True)
            self._prev_actions.copy_(action_data.actions)

        return {"action": action_data.env_actions[0][0].item()}
