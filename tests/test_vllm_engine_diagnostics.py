"""Opt-in model stack collection using real isolated spawn interpreters."""
import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent

import pytest


UNIFIED = Path(__file__).resolve().parents[1] / "docker" / "unified"
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Uses Linux pidfds")


@pytest.fixture
def stack_root(tmp_path):
    root = tmp_path / "diagnostics"
    root.mkdir(mode=0o700)
    return root


def run_probe(tmp_path, source, *, stack_dir=None):
    script = tmp_path / "probe.py"
    script.write_text(dedent(source), encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=str(UNIFIED))
    env.pop("TRITON_VLLM_STACK_DIR", None)
    env.pop("TRITON_VLLM_STACK_SESSION", None)
    if stack_dir is not None:
        env["TRITON_VLLM_STACK_DIR"] = str(stack_dir)
    result = subprocess.run([sys.executable, str(script)], env=env,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


@pytest.mark.parametrize("trigger", ("ringbuffer", "stream"))
def test_stack_trigger_collects_engine_and_worker_during_spawned_wait(tmp_path, stack_root, trigger):
    run_probe(tmp_path, """
        import logging
        import logging.config
        import multiprocessing as mp
        import os
        from pathlib import Path
        import sys
        import time

        from vllm_engine_diagnostics import capture_stream_stall, mark_session_ready, start_session


        def fake_tp_worker(started, shutdown):
            started.set()
            shutdown.wait(10)


        def fake_engine(commands, warnings_handled, shutdown):
            context = mp.get_context("spawn")
            started = context.Event()
            worker = context.Process(target=fake_tp_worker, args=(started, shutdown))
            worker.start()
            try:
                assert started.wait(5)
                # Match vLLM configuring its parent namespace after the child starts.
                logging.config.dictConfig({"version": 1, "loggers": {"vllm": {"level": "INFO"}}})
                logger = logging.getLogger("vllm.distributed.device_communicators.shm_broadcast")
                warning = (
                    "No available shared memory broadcast block found in %d seconds. "
                    "This typically happens when some processes are hanging or doing some "
                    "time-consuming work (e.g. compilation, weight/kv cache quantization)."
                )
                for _ in range(4):
                    if commands.get(timeout=5) == "ringbuffer":
                        logger.info(warning, 60)
                    else:
                        logger.info("fixture prompt: diagnostic-fixture-secret-must-not-be-exported")
                    warnings_handled.put(True)
            finally:
                shutdown.set()
                worker.join(4)
                if worker.is_alive():
                    worker.terminate()
                    worker.join(1)
            assert worker.exitcode == 0


        if __name__ == '__main__':
            # DeepSeek resets trusted sys.path/PYTHONPATH before it initializes the engine.
            runtime_dir = os.environ.pop("PYTHONPATH")
            sys.path.remove(runtime_dir)
            start_session("diagnostic-fixture")
            context = mp.get_context("spawn")
            commands = context.Queue()
            warnings_handled = context.Queue()
            shutdown = context.Event()
            engine = context.Process(target=fake_engine, args=(commands, warnings_handled, shutdown))
            engine.start()
            root = Path(os.environ["TRITON_VLLM_STACK_DIR"])
            try:
                commands.put("ringbuffer")
                assert warnings_handled.get(timeout=6)
                files = sorted(root.glob("*/*.stack"))
                assert len(files) == 2, files
                assert all(path.stat().st_size == 0 for path in files)

                mark_session_ready()
                commands.put("unrelated")
                assert warnings_handled.get(timeout=4)
                assert all(path.stat().st_size == 0 for path in files)

                commands.put("__TEST_TRIGGER__")
                if "__TEST_TRIGGER__" == "stream":
                    capture_stream_stall()
                assert warnings_handled.get(timeout=4)
                deadline = time.monotonic() + 4
                snapshots = [path.read_text() for path in files]
                while not any("in fake_tp_worker" in stack for stack in snapshots):
                    assert time.monotonic() < deadline, snapshots
                    time.sleep(0.01)
                    snapshots = [path.read_text() for path in files]
                assert any("in fake_engine" in stack for stack in snapshots), snapshots
                assert all("diagnostic-fixture-secret-must-not-be-exported" not in stack for stack in snapshots)
                assert all(path.stat().st_mode & 0o077 == 0 for path in files)
                commands.put("ringbuffer")
                assert warnings_handled.get(timeout=4)
                assert [path.read_text() for path in files] == snapshots
            finally:
                shutdown.set()
                engine.join(5)
                if engine.is_alive():
                    engine.terminate()
                    engine.join(1)
            assert engine.exitcode == 0
    """.replace("__TEST_TRIGGER__", trigger), stack_dir=stack_root)


def test_unconfigured_diagnostics_do_not_install_stack_collection(tmp_path, stack_root):
    run_probe(tmp_path, """
        import logging
        import os
        from vllm_engine_diagnostics import start_session

        start_session("diagnostic-fixture")
        assert "TRITON_VLLM_STACK_SESSION" not in os.environ
        logger = logging.getLogger("vllm.distributed.device_communicators.shm_broadcast")
        assert not logger.filters
    """)
    assert list(stack_root.iterdir()) == []


def test_shared_output_directory_keeps_diagnostics_disabled(tmp_path, stack_root):
    stack_root.chmod(0o755)
    run_probe(tmp_path, """
        import os
        from vllm_engine_diagnostics import start_session

        start_session("diagnostic-fixture")
        assert "TRITON_VLLM_STACK_SESSION" not in os.environ
    """, stack_dir=stack_root)
    assert list(stack_root.iterdir()) == []


def test_stack_capture_ignores_pids_outside_the_model_process_tree(tmp_path, stack_root):
    outsider = tmp_path / "outsider.py"
    outsider.write_text(dedent("""
        import os
        from pathlib import Path
        import signal
        import time

        signal.signal(signal.SIGRTMIN + 5, lambda *_: Path("unexpected-signal").touch())
        fields = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
        print(f"{os.getpid()}-{fields[19]}", flush=True)
        time.sleep(15)
    """), encoding="utf-8")
    with subprocess.Popen([sys.executable, str(outsider)], cwd=tmp_path,
                          stdout=subprocess.PIPE, text=True) as process:
        try:
            (tmp_path / "outsider-id").write_text(process.stdout.readline().strip(), encoding="ascii")
            run_probe(tmp_path, """
                import logging
                import os
                from pathlib import Path

                from vllm_engine_diagnostics import mark_session_ready, start_session

                start_session("diagnostic-fixture")
                mark_session_ready()
                session = Path(os.environ["TRITON_VLLM_STACK_SESSION"])
                outsider = Path(__file__).with_name("outsider-id").read_text()
                path = session / f"{outsider}.stack"
                path.write_text("untouched")
                path.chmod(0o600)
                logging.getLogger("vllm.distributed.device_communicators.shm_broadcast").warning(
                    "No available shared memory broadcast block found in %d seconds.", 60
                )
                assert path.read_text() == "untouched"
                assert not Path(__file__).with_name("unexpected-signal").exists()
            """, stack_dir=stack_root)
            assert process.poll() is None
        finally:
            process.terminate()
