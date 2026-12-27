import subprocess
from pathlib import Path

from singvoice.config import PipelineError


def run_process(command: list[str], *, cwd: Path, log: Path, timeout: int) -> None:
    """Run one isolated model process and retain its combined output."""
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run(
                command,
                cwd=cwd,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PipelineError(f"Process failed: {exc}. Log: {log}") from exc
    if result.returncode:
        raise PipelineError(f"Process exited with code {result.returncode}. Log: {log}")
