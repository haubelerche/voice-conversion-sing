import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path


class PipelineError(RuntimeError):
    """An actionable configuration or inference failure."""


@dataclass(frozen=True)
class RuntimeConfig:
    ffmpeg: str
    output_dir: Path
    timeout_seconds: int
    ace_repo: Path
    ace_python: Path
    ace_model: str
    ace_device: str
    ace_offload: bool
    demucs_python: Path
    demucs_model: str
    demucs_device: str
    demucs_segment: int
    seed_repo: Path
    seed_python: Path
    seed_fp16: bool

    @classmethod
    def load(cls, path: Path) -> "RuntimeConfig":
        path = path.expanduser().resolve()
        try:
            with path.open("rb") as file:
                data = tomllib.load(file)
            runtime = data["runtime"]
            ace = data["ace_step"]
            demucs = data["demucs"]
            seed = data["seed_vc"]

            def local(value: str) -> Path:
                return (path.parent / Path(value).expanduser()).absolute()

            ffmpeg = runtime.get("ffmpeg", "ffmpeg")
            if "/" in ffmpeg or "\\" in ffmpeg:
                ffmpeg = str(local(ffmpeg))
            settings = cls(
                ffmpeg=ffmpeg,
                output_dir=local(runtime.get("output_dir", "outputs")),
                timeout_seconds=int(runtime.get("timeout_seconds", 3600)),
                ace_repo=local(ace["repo"]),
                ace_python=local(ace["python"]),
                ace_model=ace.get("model", "acestep-v15-turbo"),
                ace_device=ace.get("device", "cuda"),
                ace_offload=ace.get("offload_to_cpu", True),
                demucs_python=local(demucs["python"]),
                demucs_model=demucs.get("model", "htdemucs"),
                demucs_device=demucs.get("device", "cuda"),
                demucs_segment=int(demucs.get("segment_seconds", 7)),
                seed_repo=local(seed["repo"]),
                seed_python=local(seed["python"]),
                seed_fp16=seed.get("fp16", True),
            )
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise PipelineError(f"Invalid configuration {path}: {exc}") from exc
        if settings.timeout_seconds <= 0 or settings.demucs_segment <= 0:
            raise PipelineError("Timeout and Demucs segment size must be positive.")
        if Path(settings.demucs_model).name != settings.demucs_model:
            raise PipelineError("Demucs model must be a model name.")
        return settings

    def check_paths(self, *, generate: bool) -> None:
        if not shutil.which(self.ffmpeg):
            raise PipelineError(f"FFmpeg executable not found: {self.ffmpeg}")
        required = [
            self.demucs_python,
            self.seed_python,
            self.seed_repo / "inference.py",
        ]
        if generate:
            required.extend(
                [self.ace_python, self.ace_repo / "acestep" / "inference.py"]
            )
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise PipelineError("Missing model runtimes:\n" + "\n".join(missing))
