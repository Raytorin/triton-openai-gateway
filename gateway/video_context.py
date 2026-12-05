# SPDX-License-Identifier: Apache-2.0

"""Request-local estimates for the bundled backend's native video input."""
from __future__ import annotations

import base64
from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
import tempfile

from backends.vllm_multimodal.utils.video_plan import (
    DEFAULT_MAX_SOURCE_PIXELS,
    native_video_frame_count,
    native_video_limits,
    resized_frame_size,
)

from .cpu_work import checkpoint
from .media_preprocessing import (
    VllmMediaProcessingError, VllmMediaSettings, _materialize_payload, _positive_int, _read_json,
)
from .multimodal import MediaPayload, MediaPayloads


_MP4_DEMUXERS = "mov,mp4,m4a,3gp,3g2,mj2"
_MAX_PROBE_PACKETS = 10_000


@dataclass(frozen=True)
class VideoContextPlan:
    reserved_tokens: int | None = None
    materialized: MediaPayload | None = None
    download_error: VllmMediaProcessingError | None = None


@dataclass(frozen=True)
class _VideoGeometry:
    patch_stride: int
    temporal_patch: int
    minimum_pixels: int
    maximum_pixels: int

    def upper_bound(self, frame_count: int, width: int, height: int, duration: float) -> int:
        # Qwen3-VL's video processor rounds to spatial patch multiples, can
        # upscale to a minimum spatiotemporal pixel count, and pads the last
        # temporal patch.
        stride = self.patch_stride
        if min(width, height) < stride:
            scale = stride / min(width, height)
            width, height = int(width * scale), int(height * scale)
        temporal = math.ceil(frame_count / self.temporal_patch)
        rounded_pixels = (temporal * self.temporal_patch * math.ceil(width / stride)
                          * math.ceil(height / stride) * stride**2)
        # When rounding crosses max_pixels, the processor can scale up from
        # the unrounded area even in its maximum-size branch.
        target = self.maximum_pixels if rounded_pixels > self.maximum_pixels else self.minimum_pixels
        scale = max(1, math.sqrt(target / (frame_count * width * height)))
        spatial = math.ceil(width * scale / stride) * math.ceil(height * scale / stride)
        # vLLM emits one timestamp and two vision boundary tokens per temporal
        # patch. ASCII byte length bounds Qwen's byte-pair timestamp encoding.
        timestamp = len(f"<{duration:.1f} seconds>") + 2
        return temporal * (spatial + timestamp)


def _video_geometry(engine: dict) -> _VideoGeometry | None:
    model = engine.get("model")
    if not isinstance(model, str) or not Path(model).is_absolute():
        return None
    model_dir = Path(model)
    processor = _read_json(model_dir / "video_preprocessor_config.json")
    config = _read_json(model_dir / "config.json")
    vision = config.get("vision_config")
    size = processor.get("size")
    if (processor.get("video_processor_type") != "Qwen3VLVideoProcessor"
            or processor.get("auto_map") or processor.get("cap_pixels_per_frame") or config.get("auto_map")
            or not isinstance(size, dict) or not isinstance(vision, dict)):
        return None
    patch_size = processor.get("patch_size", 16)
    merge_size = processor.get("merge_size", 2)
    temporal_patch = processor.get("temporal_patch_size", 2)
    minimum_pixels = size.get("shortest_edge")
    maximum_pixels = size.get("longest_edge")
    fields = (patch_size, merge_size, temporal_patch, minimum_pixels, maximum_pixels)
    if any(type(value) is not int or value <= 0 for value in fields):
        return None
    if (maximum_pixels < minimum_pixels
            or vision.get("patch_size") != patch_size
            or vision.get("spatial_merge_size") != merge_size
            or vision.get("temporal_patch_size") != temporal_patch):
        return None
    return _VideoGeometry(patch_size * merge_size, temporal_patch, minimum_pixels, maximum_pixels)


def video_context_plans(model_path: Path, videos: list[MediaPayload], active_remote_urls: set[str],
                        settings: VllmMediaSettings) -> dict[str, VideoContextPlan]:
    """Probe once per source and keep all work inside one owned CPU task."""
    engine = _read_json(model_path / "model.json")
    # Processor overrides may resample previously selected frames. Only refine
    # the reserve when the native video's no-resample metadata can take effect.
    if (engine.get("model_impl", "auto") not in ("auto", "vllm")
            or any(engine.get(key) for key in (
                "mm_processor_kwargs", "hf_overrides", "hf_config_path", "video_pruning_rate",
            ))):
        return {}
    geometry = _video_geometry(engine)
    if geometry is None:
        return {}
    limits = engine.get("limit_mm_per_prompt")
    video_limit = limits.get("video") if isinstance(limits, dict) else None
    if isinstance(video_limit, dict):
        video_limit = video_limit.get("count")
    max_items = _positive_int(os.environ.get("VLLM_MULTIMODAL_MAX_MEDIA_ITEMS"), 64)
    if type(video_limit) is int and video_limit >= 0:
        max_items = min(max_items, video_limit)
    if len(active_remote_urls) > max_items:
        return {}

    # Native request limits use encoded payload bytes. Count remote bodies even
    # though the callers' JSON contains only URLs.
    remaining_wire_bytes = _positive_int(os.environ.get("VLLM_MULTIMODAL_MAX_REQUEST_BYTES"), 768 * 1024 * 1024)
    per_file_limit = min(
        settings.max_remote_media_bytes,
        _positive_int(os.environ.get("VLLM_MULTIMODAL_MAX_MEDIA_BYTES"), 256 * 1024 * 1024),
    )
    if settings.temp_dir is not None:
        settings.temp_dir.mkdir(parents=True, exist_ok=True)
    plans: dict[str, VideoContextPlan] = {}
    with tempfile.TemporaryDirectory(prefix="triton-video-plan-", dir=settings.temp_dir) as directory:
        work_dir = Path(directory)
        for index, video in enumerate(videos, start=1):
            checkpoint()
            if video.data in plans:
                continue
            materialized = None
            if video.data.startswith(("http://", "https://")):
                if video.data not in active_remote_urls:
                    # History may be discarded during context fitting.
                    continue
                download_limit = min(per_file_limit, remaining_wire_bytes // 4 * 3)
                if download_limit <= 0:
                    plans[video.data] = VideoContextPlan(download_error=VllmMediaProcessingError(
                        "Remote video attachments exceed the configured media request size", 413,
                    ))
                    continue
                try:
                    bounded_settings = replace(settings, max_remote_media_bytes=download_limit)
                    path = _materialize_payload(video, "video", work_dir, index, bounded_settings)
                except VllmMediaProcessingError as exc:
                    # A context fit may discard this historical attachment.
                    plans[video.data] = VideoContextPlan(download_error=exc)
                    if exc.status_code == 413 and download_limit < per_file_limit:
                        remaining_wire_bytes = 0
                    continue
                materialized = replace(video, data=base64.b64encode(path.read_bytes()).decode("ascii"),
                                       format=video.format or path.suffix.lstrip(".") or None)
                remaining_wire_bytes -= len(materialized.data)
            else:
                # The request body and inline base64 have already been
                # validated. Do not apply the remote-download byte limit here.
                path = work_dir / f"video_{index}.mp4"
                path.write_bytes(base64.b64decode(video.data, validate=True))
            try:
                reserved = _probe_video(path, settings, geometry)
            finally:
                path.unlink(missing_ok=True)
            plans[video.data] = VideoContextPlan(reserved, materialized)
    return plans


def _probe_video(path: Path, settings: VllmMediaSettings, geometry: _VideoGeometry) -> int | None:
    checkpoint()
    try:
        import av
    except (ImportError, OSError):
        return None

    try:
        # Match Decord's codec dimensions, video packet count and average FPS.
        # A file object and standalone demuxer keep nested paths and protocols
        # out of the gateway probe. Leave other formats to the native decoder.
        with path.open("rb") as source, av.open(source, options={
            "format_whitelist": _MP4_DEMUXERS,
            "protocol_whitelist": "pipe",
        }) as container:
            if len(container.streams.video) != 1:
                return None
            stream = container.streams.video[0]
            width, height = stream.codec_context.width, stream.codec_context.height
            if min(width, height) <= 0 or width * height > DEFAULT_MAX_SOURCE_PIXELS:
                return None
            if not 0 < stream.frames <= _MAX_PROBE_PACKETS:
                return None
            fps = float(stream.average_rate or 0)
            total_frames = 0
            for index, packet in enumerate(container.demux()):
                checkpoint()
                if index >= _MAX_PROBE_PACKETS:
                    return None
                if packet.stream.index == stream.index and packet.size:
                    total_frames += 1
                    if total_frames > stream.frames:
                        return None
            if total_frames != stream.frames:
                return None
        if fps <= 0 or not math.isfinite(fps) or not math.isfinite(settings.video_fps):
            return None
        max_frames, max_pixels = native_video_limits(settings.video_max_frames, settings.video_max_pixels)
        frame_count = native_video_frame_count(total_frames, fps, settings.video_fps, max_frames)
        duration = total_frames / fps
        if not frame_count or not math.isfinite(duration):
            return None
        width, height = resized_frame_size(width, height, max_pixels)
        return geometry.upper_bound(frame_count, width, height, duration)
    except (av.FFmpegError, ValueError, OSError, RuntimeError, OverflowError):
        # Let the native decoder handle unrecognized input as before.
        return None


def apply_video_context_plans(media: MediaPayloads, plans: dict[str, VideoContextPlan]) -> MediaPayloads:
    if not media.videos or not plans:
        return media
    videos = []
    for video in media.videos:
        plan = plans.get(video.data)
        if plan is not None and plan.download_error is not None:
            raise plan.download_error
        videos.append(plan.materialized if plan is not None and plan.materialized is not None else video)
    return replace(media, videos=videos)
