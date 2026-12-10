import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from gateway.admission import AdmissionController, AdmissionPolicy, GatePolicy, load_admission_policy


class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_busy_model_waiters_do_not_reserve_global_slots(self):
        controller = AdmissionController()
        policy = AdmissionPolicy(GatePolicy(2, 4, 1), GatePolicy(1, 4, 1))
        with patch("gateway.admission.load_admission_policy", return_value=policy):
            first = await controller.acquire("chat", "busy", Path("/tmp"))
            waiting = asyncio.create_task(controller.acquire("chat", "busy", Path("/tmp")))
            await asyncio.sleep(0.01)
            other = None
            try:
                other = await asyncio.wait_for(controller.acquire("chat", "idle", Path("/tmp")), 0.2)
            finally:
                waiting.cancel()
                await asyncio.gather(waiting, return_exceptions=True)
                await first.release()
                if other is not None:
                    await other.release()
            self.assertTrue(all(g._inflight == g._queued == 0 for g in controller._gates.values()))

    async def test_global_queue_bounds_waiters_for_busy_models(self):
        controller = AdmissionController()
        policy = AdmissionPolicy(GatePolicy(4, 1, 1), GatePolicy(1, 4, 1))
        with patch("gateway.admission.load_admission_policy", return_value=policy):
            first = await controller.acquire("chat", "busy", Path("/tmp"))
            waiting = asyncio.create_task(controller.acquire("chat", "busy", Path("/tmp")))
            await asyncio.sleep(0.01)
            try:
                with self.assertRaises(HTTPException) as caught:
                    await controller.acquire("chat", "busy", Path("/tmp"))
                self.assertEqual(caught.exception.status_code, 429)
                self.assertIn("queue_full", caught.exception.detail)
                waiting.cancel()
                await asyncio.gather(waiting, return_exceptions=True)
                # Cancellation returns queue capacity; release admits the next request.
                next_request = asyncio.create_task(controller.acquire("chat", "busy", Path("/tmp")))
                await first.release()
                lease = await asyncio.wait_for(next_request, 0.2)
                await lease.release()
            finally:
                waiting.cancel()
                await asyncio.gather(waiting, return_exceptions=True)
                await first.release()
            self.assertTrue(all(g._inflight == g._queued == 0 for g in controller._gates.values()))

    async def test_rerank_is_serialized_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            policy = load_admission_policy(Path(directory), "rerank")

        self.assertEqual(1, policy.model_gate.max_inflight)
        self.assertEqual(64, policy.model_gate.max_queue)

    async def test_full_model_queue_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory)
            (model_path / "gateway.json").write_text(
                json.dumps(
                    {
                        "admission": {
                            "chat": {
                                "max_inflight": 1,
                                "max_queue": 0,
                                "queue_timeout_seconds": 1,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            controller = AdmissionController()
            with patch.dict(
                "os.environ",
                {
                    "GATEWAY_MAX_INFLIGHT_REQUESTS": "10",
                    "GATEWAY_MAX_QUEUE_SIZE": "10",
                    "GATEWAY_CHAT_MAX_INFLIGHT_REQUESTS": "64",
                    "GATEWAY_CHAT_MAX_QUEUE_SIZE": "256",
                },
                clear=True,
            ):
                lease = await controller.acquire("chat", "model-a", model_path)
                try:
                    with self.assertRaises(HTTPException) as context:
                        unexpected_lease = await controller.acquire("chat", "model-a", model_path)
                        await unexpected_lease.release()
                finally:
                    await lease.release()

        self.assertEqual(context.exception.status_code, 429)
        self.assertEqual(context.exception.headers["Retry-After"], "1")

    async def test_route_defaults_fill_only_missing_or_invalid_model_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory)
            (model_path / "gateway.json").write_text(
                json.dumps({"admission": {
                    "rerank": {"max_inflight": "invalid", "queue_timeout_seconds": 2},
                }}),
                encoding="utf-8",
            )
            with patch.dict("os.environ", {
                "GATEWAY_MAX_INFLIGHT_REQUESTS": "3",
                "GATEWAY_QUEUE_TIMEOUT_SECONDS": "1",
                "GATEWAY_RERANK_MAX_INFLIGHT_REQUESTS": "12",
                "GATEWAY_RERANK_MAX_QUEUE_SIZE": "60",
                "GATEWAY_RERANK_QUEUE_TIMEOUT_SECONDS": "10",
            }, clear=True):
                policy = load_admission_policy(model_path, "rerank")

        self.assertEqual(policy.model_gate, GatePolicy(12, 60, 2))
        self.assertEqual(policy.global_gate, GatePolicy(3, 512, 1))

    async def test_release_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            controller = AdmissionController()
            lease = await controller.acquire("chat", "model-a", Path(directory))
            self.assertGreaterEqual(lease.wait_seconds, 0.0)
            await lease.release()
            await lease.release()

    async def test_cancelled_release_returns_all_slots_before_propagating_cancellation(self):
        controller = AdmissionController()
        policy = AdmissionPolicy(GatePolicy(1, 0, 1), GatePolicy(1, 0, 1))
        with patch("gateway.admission.load_admission_policy", return_value=policy):
            first = await controller.acquire("chat", "model-a", None)
            async with controller._condition:
                cleanup = asyncio.create_task(first.release())
                await asyncio.sleep(0)
                cleanup.cancel()
                await asyncio.sleep(0)
                cleanup.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await cleanup
            next_request = await controller.acquire("chat", "model-a", None)
            await next_request.release()

    async def test_engine_charges_compute_and_media_budgets_independently(self):
        from gateway.admission import EngineWork

        controller = AdmissionController()
        with patch.dict("os.environ", {
            "GATEWAY_ENGINE_MAX_INFLIGHT_REQUESTS": "4",
            "GATEWAY_ENGINE_MAX_INFLIGHT_TOKENS": "10",
            "GATEWAY_ENGINE_MAX_INFLIGHT_MEDIA_BYTES": "100",
            "GATEWAY_ENGINE_MAX_QUEUE_SIZE": "0",
        }, clear=True):
            first = await controller.acquire_engine("shared", work=EngineWork(tokens=8, media_bytes=50))
            try:
                for work in (EngineWork(tokens=3), EngineWork(tokens=1, media_bytes=51)):
                    with self.assertRaises(HTTPException) as rejected:
                        await controller.acquire_engine("shared", work=work)
                    self.assertEqual(rejected.exception.status_code, 429)
                fitting = await controller.acquire_engine("shared", work=EngineWork(tokens=2, media_bytes=50))
                await fitting.release()
            finally:
                await first.release()
            full = await controller.acquire_engine("shared", work=EngineWork(tokens=10, media_bytes=100))
            await full.release()


if __name__ == "__main__":
    unittest.main()
