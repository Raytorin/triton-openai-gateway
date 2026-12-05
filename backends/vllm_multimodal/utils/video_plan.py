# SPDX-License-Identifier: Apache-2.0

"""Native video sampling and resize geometry shared with the gateway."""
import math
import os

import numpy as np


DEFAULT_MAX_SOURCE_PIXELS = 100_000_000
DEFAULT_MAX_OUTPUT_PIXELS = 4_194_304


def native_video_limits(max_frames: int, max_pixels: int) -> tuple[int, int]:
    hard_frames = int(os.environ.get("VLLM_MULTIMODAL_MAX_VIDEO_FRAMES") or 256)
    if hard_frames <= 0:
        raise ValueError(f"expected a positive integer, got {hard_frames}")
    return min(max_frames, hard_frames), bounded_output_pixels(max_pixels)


def bounded_output_pixels(configured: int) -> int:
    hard_limit = int(os.environ.get("VLLM_MULTIMODAL_MAX_OUTPUT_PIXELS") or DEFAULT_MAX_OUTPUT_PIXELS)
    if hard_limit <= 0:
        raise ValueError(f"expected a positive integer, got {hard_limit}")
    return min(configured or hard_limit, hard_limit)


def native_video_frame_count(
    total_frames: int,
    source_fps: float,
    sample_fps: float,
    max_frames: int,
) -> int:
    if total_frames <= 0:
        return 0
    if total_frames == 1:
        return 1

    source_fps = source_fps if source_fps > 0 else sample_fps
    desired = max(int(math.ceil(total_frames * sample_fps / source_fps)), 2)
    return min(desired, max_frames, total_frames)


def select_video_frame_indices(
    total_frames: int,
    source_fps: float,
    sample_fps: float,
    max_frames: int,
) -> list[int]:
    desired = native_video_frame_count(total_frames, source_fps, sample_fps, max_frames)
    return sorted(
        set(int(round(index)) for index in np.linspace(0, total_frames - 1, desired))
    )


def resized_frame_size(width: int, height: int, max_pixels: int) -> tuple[int, int]:
    if not max_pixels or width * height <= max_pixels:
        return width, height
    scale = math.sqrt(max_pixels / (width * height))
    return max(1, int(width * scale)), max(1, int(height * scale))
