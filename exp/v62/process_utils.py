"""Read server readiness and shut down collector child processes."""

import subprocess
import time


def _ready_port(proc, log, timeout=600):
    deadline = time.monotonic() + timeout
    with log.open("rb") as reader:
        while proc.poll() is None and time.monotonic() < deadline:
            offset = reader.tell()
            line = reader.readline()
            if not line.endswith(b"\n"):
                reader.seek(offset)
                time.sleep(0.1)
            elif line.startswith(b"READY "):
                port = int(line.split()[1])
                if not 1 <= port <= 65535:
                    raise RuntimeError(f"Invalid READY port in {log}: {port}")
                return port
    raise RuntimeError(f"GPU server failed to start; inspect {log}")


def _stop_process(proc):
    if proc.poll() is None:
        try:
            proc.terminate()
        except OSError:
            if proc.poll() is None:
                raise
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
