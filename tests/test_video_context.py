# SPDX-License-Identifier: Apache-2.0

import base64
from dataclasses import replace
from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
import pytest

from backends.vllm_multimodal.utils.video_plan import native_video_frame_count
from gateway.app import app
from gateway import generation
from gateway.admission import AdmissionLease
from gateway.media_preprocessing import VllmMediaProcessingError, _download_remote_media, load_vllm_media_settings
from gateway.multimodal import MediaPayload
from gateway.reasoning import DISABLED_REASONING_SETTINGS
from gateway.video_context import _VideoGeometry, video_context_plans
from runtime_media_smoke import create_video
from test_reasoning import FakeTokenizer


def _write_video_configs(tmp_path, *, supported_processor=True, **engine_overrides):
    (tmp_path / "model.json").write_text(json.dumps({
        "model": str(tmp_path),
        "max_model_len": 8192,
        "limit_mm_per_prompt": {"video": 1},
        **engine_overrides,
    }))
    (tmp_path / "config.json").write_text(json.dumps({
        "vision_config": {"patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2},
    }))
    (tmp_path / "video_preprocessor_config.json").write_text(json.dumps({
        "video_processor_type": "Qwen3VLVideoProcessor" if supported_processor else "OtherVideoProcessor",
        "patch_size": 16,
        "merge_size": 2,
        "temporal_patch_size": 2,
        "size": {"shortest_edge": 131072, "longest_edge": 786432},
    }))


@pytest.mark.parametrize("remote, supported_processor, old_video, expected_status", [
    (False, True, False, 200),
    (True, True, False, 200),
    (True, True, True, 200),
    (True, False, False, 400),
])
def test_native_short_video_context_over_http(tmp_path, remote, supported_processor, old_video, expected_status):
    _write_video_configs(tmp_path, supported_processor=supported_processor)
    clip = tmp_path / "fixture.mp4"
    create_video(clip)
    encoded = base64.b64encode(clip.read_bytes()).decode()
    url = "https://media.example/fixture.mp4" if remote else f"data:video/mp4;base64,{encoded}"
    messages = [{"role": "user", "content": [
            {"type": "text", "text": "Describe the clip."},
            {"type": "video_url", "video_url": {"url": url}},
    ]}]
    if old_video:
        (tmp_path / "gateway.json").write_text(json.dumps({"multimodal": {
            "media_history_mode": "all", "focus_current_media": False,
        }}))
        messages[:0] = [
            {"role": "user", "content": [
                {"type": "video_url", "video_url": {"url": "https://media.example/old.mp4"}},
            ]},
            {"role": "assistant", "content": "An older clip."},
        ]
    inference = AsyncMock(return_value="Short video fixture answer")

    def download(source, destination, _settings):
        assert source == url
        destination.write_bytes(clip.read_bytes())

    with (
        patch.object(generation.registry, "resolve", return_value=tmp_path),
        patch.object(generation.registry, "validate_route"),
        patch.object(generation.registry, "get_backend", return_value="vllm_multimodal"),
        patch.object(generation.registry, "get_tokenizer_async",
                     AsyncMock(return_value=(FakeTokenizer(), tmp_path))),
        patch.object(generation.admission, "acquire", AsyncMock(return_value=AdmissionLease([]))),
        patch.object(generation, "load_reasoning_settings", return_value=DISABLED_REASONING_SETTINGS),
        patch.object(generation, "call_triton_native_multimodal", inference),
        patch("gateway.media_preprocessing._download_remote_media", side_effect=download) as downloader,
    ):
        response = TestClient(app).post("/v1/chat/completions", json={
            "model": "fixture", "messages": messages, "max_completion_tokens": 16,
        })

    assert response.status_code == expected_status, response.text
    if expected_status == 400:
        assert response.json()["error"]["code"] == "context_length_exceeded"
        assert not inference.await_count and not downloader.call_count
        return

    assert response.json()["choices"][0]["message"]["content"] == "Short video fixture answer"
    assert [video.data for video in inference.await_args.args[-1].videos] == [encoded]
    assert downloader.call_count == int(remote)


def test_native_video_context_counts_temporal_padding_and_panorama_upscaling():
    geometry = _VideoGeometry(patch_stride=32, temporal_patch=2, minimum_pixels=131072, maximum_pixels=786432)
    duration = 2.0
    timestamp_and_delimiters = len(f"<{duration:.1f} seconds>") + 2
    assert geometry.upper_bound(7, 32, 32, duration) == 4 * (25 + timestamp_and_delimiters)
    assert geometry.upper_bound(8, 1024, 16, duration) == 4 * (64 + timestamp_and_delimiters)
    assert native_video_frame_count(20, 10, 0.01, 32) == 2
    assert native_video_frame_count(20, 10, 0.01, 1) == 1


def test_video_reserve_covers_scaling_when_rounded_size_crosses_pixel_limit():
    geometry = _VideoGeometry(32, 2, 131072, 786432)
    # The processor rounds 3 frames to 4 to compare against max pixels, then
    # uses the unrounded input area to resize these frames to a 9×27 grid.
    assert geometry.upper_bound(3, 280, 804, 2.0) >= 2 * (9 * 27 + len("<2.0 seconds>") + 2)


def test_video_reservation_uses_metadata_from_the_configured_checkpoint(tmp_path):
    _write_video_configs(tmp_path, model="fixtures/not-a-local-checkpoint")
    video = MediaPayload(data="https://media.example/fixture.mp4", mime_type="video/mp4")
    settings = load_vllm_media_settings(tmp_path)
    with patch("gateway.media_preprocessing._download_remote_media") as downloader:
        assert video_context_plans(tmp_path, [video], {video.data}, settings) == {}
    downloader.assert_not_called()


def test_video_plan_shares_native_frame_cap_and_probes_once(tmp_path, monkeypatch):
    _write_video_configs(tmp_path)
    clip = tmp_path / "fixture.mp4"
    create_video(clip)
    encoded = base64.b64encode(clip.read_bytes()).decode()
    video = MediaPayload(data=encoded, mime_type="video/mp4", format="mp4")
    settings = replace(load_vllm_media_settings(tmp_path), video_fps=4)
    monkeypatch.setenv("VLLM_MULTIMODAL_MAX_VIDEO_FRAMES", "7")
    monkeypatch.setenv("VLLM_MULTIMODAL_MAX_OUTPUT_PIXELS", "1024")
    from gateway import video_context
    with patch.object(video_context, "_probe_video", wraps=video_context._probe_video) as probe:
        plans = video_context_plans(tmp_path, [video, video], set(), settings)
    assert probe.call_count == 1
    assert plans[encoded].reserved_tokens == _VideoGeometry(32, 2, 131072, 786432).upper_bound(7, 32, 32, 2.0)


def test_too_many_active_remote_videos_skip_eager_downloads(tmp_path):
    _write_video_configs(tmp_path)
    videos = [MediaPayload(f"https://media.example/{index}.mp4", "video/mp4") for index in range(2)]
    settings = load_vllm_media_settings(tmp_path)
    with patch("gateway.media_preprocessing._download_remote_media") as downloader:
        plans = video_context_plans(tmp_path, videos, {video.data for video in videos}, settings)
    assert plans == {}
    downloader.assert_not_called()


def test_eager_remote_video_downloads_share_backend_wire_byte_budget(tmp_path, monkeypatch):
    _write_video_configs(tmp_path, limit_mm_per_prompt={"video": 3})
    videos = [MediaPayload(f"https://media.example/{index}.mp4", "video/mp4") for index in range(3)]
    settings = load_vllm_media_settings(tmp_path)
    monkeypatch.setenv("VLLM_MULTIMODAL_MAX_REQUEST_BYTES", "12")
    download_limits = []

    def download(_url, path, limits):
        assert not list(path.parent.iterdir())
        download_limits.append(limits.max_remote_media_bytes)
        fixture = b"clip!!"
        if len(fixture) > limits.max_remote_media_bytes:
            raise VllmMediaProcessingError("Fixture exceeds download limit", 413)
        path.write_bytes(fixture)

    from gateway import video_context
    with (
        patch("gateway.media_preprocessing._download_remote_media", side_effect=download),
        patch.object(video_context, "_probe_video", return_value=10),
    ):
        plans = video_context_plans(tmp_path, videos, {video.data for video in videos}, settings)

    assert download_limits == [9, 3]
    assert plans[videos[0].data].materialized.data == base64.b64encode(b"clip!!").decode()
    assert [plans[video.data].download_error.status_code for video in videos[1:]] == [413, 413]


def test_rejected_remote_download_removes_partial_file(tmp_path):
    class Body(BytesIO):
        headers = {}

        def read(self, _size):
            return super().read(3)

    destination = tmp_path / "video.mp4"
    settings = replace(load_vllm_media_settings(tmp_path), max_remote_media_bytes=4)
    with (
        patch("gateway.media_preprocessing._validate_remote_url"),
        patch("gateway.media_preprocessing.build_opener",
              return_value=SimpleNamespace(open=lambda *args, **kwargs: Body(b"abcdef"))),
        pytest.raises(VllmMediaProcessingError) as caught,
    ):
        _download_remote_media("https://media.example/video.mp4", destination, settings)
    assert caught.value.status_code == 413
    assert not destination.exists()
