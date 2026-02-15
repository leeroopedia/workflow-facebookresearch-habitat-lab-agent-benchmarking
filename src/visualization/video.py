"""
Video generation utilities for evaluation episode visualization.

Creates videos from sequences of RGB observation frames, optionally
composited with top-down map visualizations showing the agent's path.

These correspond to the visualization utilities from Habitat-Lab's
``habitat.utils.visualizations`` module.
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


def images_to_video(
    images: List[np.ndarray],
    output_dir: str,
    video_name: str,
    fps: int = 10,
) -> Optional[str]:
    """Save a list of images as a video file.

    Args:
        images: List of RGB images as numpy arrays, all the same shape.
        output_dir: Directory to write the video file.
        video_name: Name for the video file (without extension).
        fps: Frames per second for the output video.

    Returns:
        Path to the saved video file, or ``None`` if no frames were provided.
    """
    if not images:
        logger.warning("No images to write for video %s", video_name)
        return None

    try:
        import imageio
    except ImportError:
        logger.error(
            "imageio is required for video generation. "
            "Install it with: pip install imageio imageio-ffmpeg"
        )
        return None

    os.makedirs(output_dir, exist_ok=True)
    video_path = os.path.join(output_dir, f"{video_name}.mp4")

    writer = imageio.get_writer(video_path, fps=fps)
    for image in images:
        writer.append_data(image)
    writer.close()

    logger.info("Saved video (%d frames) to %s", len(images), video_path)
    return video_path


def create_episode_video(
    observations_list: List[Dict[str, np.ndarray]],
    info_list: List[Dict],
    output_dir: str,
    episode_id: str,
    fps: int = 10,
    include_top_down_map: bool = True,
) -> Optional[str]:
    """Create an evaluation video for a single episode.

    Renders each timestep's RGB observation side by side with the
    top-down map (if available and requested).

    Args:
        observations_list: List of observation dicts collected each step.
        info_list: List of info dicts collected each step (may contain
            ``"top_down_map"`` entries).
        output_dir: Directory to write the video file.
        episode_id: Identifier for naming the video file.
        fps: Frames per second.
        include_top_down_map: Whether to composite the top-down map
            alongside the RGB observation.

    Returns:
        Path to the saved video file, or ``None`` if no frames available.
    """
    frames = []

    for obs, info in zip(observations_list, info_list):
        rgb = obs.get("rgb")
        if rgb is None:
            continue

        if include_top_down_map and "top_down_map" in info:
            top_down = _render_top_down_map(info["top_down_map"], rgb.shape[0])
            frame = np.concatenate([rgb, top_down], axis=1)
        else:
            frame = rgb

        frames.append(frame)

    return images_to_video(frames, output_dir, f"episode_{episode_id}", fps=fps)


def _render_top_down_map(
    top_down_map_info: Dict,
    target_height: int,
) -> np.ndarray:
    """Render and resize a top-down map to match the target image height.

    Args:
        top_down_map_info: Dictionary containing ``"map"`` array and
            optionally ``"fog_of_war_mask"`` and ``"agent_map_coord"``.
        target_height: Desired height in pixels.

    Returns:
        RGB image of the top-down map resized to ``target_height``.
    """
    try:
        from habitat.utils.visualizations import maps

        rendered = maps.colorize_draw_agent_and_fit_to_height(
            top_down_map_info, target_height
        )
        return rendered
    except ImportError:
        # Fallback: return a blank image if habitat visualization utils
        # are not available
        logger.debug("habitat.utils.visualizations not available for top-down map")
        return np.zeros((target_height, target_height, 3), dtype=np.uint8)
