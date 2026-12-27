import json
from dataclasses import asdict, dataclass
from pathlib import Path

from singvoice.config import PipelineError, RuntimeConfig
from singvoice.process import run_process


@dataclass(frozen=True)
class GenerationSpec:
    caption: str
    lyrics: str
    duration: float = 30.0
    bpm: int | None = None
    language: str = "unknown"
    seed: int = 42
    inference_steps: int = 8

    def validate(self) -> None:
        if not self.caption.strip() or not self.lyrics.strip():
            raise PipelineError(
                "A caption and original lyrics are required for song generation."
            )
        if not 10 <= self.duration <= 600:
            raise PipelineError(
                "Generation duration must be between 10 and 600 seconds."
            )
        if self.bpm is not None and not 30 <= self.bpm <= 300:
            raise PipelineError("BPM must be between 30 and 300.")
        if not 0 <= self.seed <= 2**32 - 1 or not 1 <= self.inference_steps <= 100:
            raise PipelineError("Invalid ACE-Step seed or diffusion step count.")


class ModelBackends:
    def __init__(self, config: RuntimeConfig):
        self.config = config

    def generate(self, spec: GenerationSpec, job: Path) -> Path:
        config = self.config
        work = job / "ace_step"
        work.mkdir()
        output = work / "generated.wav"
        request = work / "request.json"
        request.write_text(
            json.dumps(
                {
                    **asdict(spec),
                    "model": config.ace_model,
                    "device": config.ace_device,
                    "offload_to_cpu": config.ace_offload,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        run_process(
            [
                str(config.ace_python),
                str(Path(__file__).with_name("ace_worker.py").resolve()),
                str(config.ace_repo),
                str(request),
                str(output),
            ],
            cwd=config.ace_repo,
            log=job / "logs" / "ace_step.log",
            timeout=config.timeout_seconds,
        )
        if not output.is_file():
            raise PipelineError("ACE-Step did not produce the expected WAV.")
        return output

    def separate(self, source: Path, job: Path) -> tuple[Path, Path]:
        config = self.config
        destination = job / "demucs"
        run_process(
            [
                str(config.demucs_python),
                "-m",
                "demucs",
                "--two-stems=vocals",
                "-n",
                config.demucs_model,
                "-d",
                config.demucs_device,
                "--segment",
                str(config.demucs_segment),
                "--clip-mode",
                "rescale",
                "-o",
                str(destination),
                str(source),
            ],
            cwd=job,
            log=job / "logs" / "demucs.log",
            timeout=config.timeout_seconds,
        )
        stems = destination / config.demucs_model / source.stem
        vocals, instrumental = stems / "vocals.wav", stems / "no_vocals.wav"
        if not vocals.is_file() or not instrumental.is_file():
            raise PipelineError(f"Demucs did not produce both stems in {stems}.")
        return vocals, instrumental

    def convert(
        self, vocals: Path, reference: Path, job: Path, *, steps: int, cfg: float
    ) -> Path:
        config = self.config
        destination = job / "seed_vc"
        destination.mkdir()
        run_process(
            [
                str(config.seed_python),
                str(config.seed_repo / "inference.py"),
                "--source",
                str(vocals),
                "--target",
                str(reference),
                "--output",
                str(destination),
                "--diffusion-steps",
                str(steps),
                "--inference-cfg-rate",
                str(cfg),
                "--f0-condition",
                "True",
                "--auto-f0-adjust",
                "False",
                "--semi-tone-shift",
                "0",
                "--length-adjust",
                "1.0",
                "--fp16",
                str(config.seed_fp16),
            ],
            cwd=config.seed_repo,
            log=job / "logs" / "seed_vc.log",
            timeout=config.timeout_seconds,
        )
        outputs = list(destination.glob("*.wav"))
        if len(outputs) != 1:
            raise PipelineError(
                f"Expected one converted WAV in {destination}, found {len(outputs)}."
            )
        return outputs[0]
