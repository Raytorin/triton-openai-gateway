# SPDX-FileCopyrightText: 2026 Raytorin
# SPDX-License-Identifier: Apache-2.0

"""Audit the test dependencies and gateway overlays with one expiring advisory exception."""
from datetime import date, datetime, timezone
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
ACCELERATE_ADVISORY = "PYSEC-2026-3804"
# Also known as GHSA-4j2p-28q2-5m79 / CVE-2026-69112.
# Temporary acceptance for issue #28; this is not a vulnerability fix.
# The unmodified audit resumes at 00:00 UTC on this date.
ACCELERATE_EXCEPTION_EXPIRES = date(2026, 12, 26)


def runtime_exception_args(requirements: str, today: date) -> list[str]:
    logical_lines = re.sub(r"\\\r?\n", "", requirements).splitlines()
    pins = {line.split("#", 1)[0].strip() for line in logical_lines}
    exact_pin = r"accelerate==1\.14\.0(?:[ \t]+--hash=sha256:[a-fA-F0-9]{64})*"
    if any(re.fullmatch(exact_pin, pin) for pin in pins) and today < ACCELERATE_EXCEPTION_EXPIRES:
        return ["--ignore-vuln", ACCELERATE_ADVISORY]
    return []


def main() -> int:
    today = datetime.now(timezone.utc).date()
    locked_overlay_args = ("--disable-pip", "--require-hashes")
    for relative_path, resolution_args in (
        ("requirements-test.txt", ()),
        ("docker/triton-chat-gateway-requirements.txt", ()),
        # The overlays have already been resolved against their engines.
        # Audit the exact additions without installing the model runtime.
        ("docker/runtime-locks/unified-vllm032.requirements.txt", locked_overlay_args),
        ("docker/runtime-locks/unified-vllm034.requirements.txt", locked_overlay_args),
        ("requirements-client.txt", ()),
    ):
        path = ROOT / relative_path
        exceptions = (
            runtime_exception_args(path.read_text(encoding="utf-8"), today)
            if relative_path.startswith("docker/") else []
        )
        if exceptions:
            print(
                f"Temporary audit exception: accelerate==1.14.0 / {ACCELERATE_ADVISORY}; "
                f"expires {ACCELERATE_EXCEPTION_EXPIRES} UTC. The vulnerability remains; "
                "all other advisories remain blocking. See SECURITY.md.",
                file=sys.stderr, flush=True,
            )
        result = subprocess.run([
            sys.executable, "-m", "pip_audit", "--requirement", str(path),
            "--progress-spinner", "off", *resolution_args, *exceptions,
        ], check=False)
        if result.returncode:
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
