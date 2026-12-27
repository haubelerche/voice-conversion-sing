import json
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from uuid import uuid4

from singvoice.audio import AudioProcessor, wave_info
from singvoice.backends import GenerationSpec, ModelBackends
from singvoice.config import PipelineError, RuntimeConfig


@dataclass(frozen=True)
class MixSpec:
    diffusion_steps: int = 40
    cfg: float = 0.7
    vocal_gain_db: float = 0.0
    instrumental_gain_db: float = 0.0

    def validate(self) -> None:
        if not 1 <= self.diffusion_steps <= 100 or not 0 <= self.cfg <= 1:
            raise PipelineError("Seed-VC steps must be 1–100 and CFG must be 0–1.")
        for gain in (self.vocal_gain_db, self.instrumental_gain_db):
            if not math.isfinite(gain) or not -30 <= gain <= 12:
                raise PipelineError("Mix gains must be between -30 and +12 dB.")


@dataclass(frozen=True)
class JobResult:
    directory: Path
    audio: Path
    manifest: Path


class SingingPipeline:
    def __init__(self, config: RuntimeConfig):
        self.config = config
        self.audio = AudioProcessor(config.ffmpeg, config.timeout_seconds)
        self.backends = ModelBackends(config)

    def run(
        self,
        *,
        reference: Path,
        source: Path | None = None,
        generation: GenerationSpec | None = None,
        mix: MixSpec = MixSpec(),
        progress: Callable[[str], None] = print,
    ) -> JobResult:
        if (source is None) == (generation is None):
            raise PipelineError(
                "Choose exactly one source song or generation specification."
            )
        mix.validate()
        if generation is not None:
            generation.validate()
        self.config.check_paths(generate=generation is not None)

        reference = reference.expanduser().resolve()
        if source is not None:
            source = source.expanduser().resolve()
        for path in (reference, source):
            if path is not None and not path.is_file():
                raise PipelineError(f"Input does not exist: {path}")

        job = self.config.output_dir / uuid4().hex
        job.mkdir(parents=True)
        manifest_path = job / "manifest.json"
        manifest = {
            "job_id": job.name,
            "created_at": datetime.now(UTC).isoformat(),
            "mode": "generate" if generation else "convert",
            "status": "running",
            "stage": "prepare",
            "mix_settings": asdict(mix),
            "generation_settings": asdict(generation) if generation else None,
            "models": {
                "ace_step": self.config.ace_model if generation else None,
                "demucs": self.config.demucs_model,
                "seed_vc": "v1-f0-44k",
            },
            "timings_seconds": {},
            "artifacts": {},
        }

        def save() -> None:
            temporary = manifest_path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            temporary.replace(manifest_path)

        def stage(name: str, action):
            manifest["stage"] = name
            save()
            progress(name)
            start = monotonic()
            try:
                return action()
            finally:
                manifest["timings_seconds"][name] = round(monotonic() - start, 3)
                save()

        try:

            def prepare_reference() -> None:
                self.audio.normalize(reference, job / "reference.wav", channels=1)
                self.audio.validate_reference(job / "reference.wav")

            stage("reference", prepare_reference)
            if generation is not None:
                source = stage(
                    "generate", lambda: self.backends.generate(generation, job)
                )

            def prepare_source() -> None:
                info = self.audio.normalize(source, job / "source.wav", channels=2)
                if info.duration < 1:
                    raise PipelineError(
                        "The source song must be at least one second long."
                    )

            stage("source", prepare_source)

            def separate() -> None:
                vocals, instrumental = self.backends.separate(job / "source.wav", job)
                vocal_info = self.audio.normalize(
                    vocals, job / "vocals.wav", channels=2
                )
                backing_info = self.audio.normalize(
                    instrumental, job / "instrumental.wav", channels=2
                )
                source_info = wave_info(job / "source.wav")
                if any(
                    abs(info.duration - source_info.duration) > 0.1
                    for info in (vocal_info, backing_info)
                ):
                    raise PipelineError(
                        "Separated stems are not aligned to the source song duration."
                    )
                if self.audio.levels(job / "vocals.wav").rms_db < -55:
                    raise PipelineError(
                        "Demucs produced no audible vocal stem; use a song with singing."
                    )

            stage("separate", separate)

            def convert() -> None:
                converted = self.backends.convert(
                    job / "vocals.wav",
                    job / "reference.wav",
                    job,
                    steps=mix.diffusion_steps,
                    cfg=mix.cfg,
                )
                self.audio.normalize(
                    converted, job / "converted_vocals.wav", channels=1
                )

            stage("convert", convert)
            output = job / "personalized.wav"
            manifest["mix_metrics"] = stage(
                "mix",
                lambda: self.audio.mix(
                    job / "instrumental.wav",
                    job / "converted_vocals.wav",
                    job / "vocals.wav",
                    output,
                    vocal_gain_db=mix.vocal_gain_db,
                    instrumental_gain_db=mix.instrumental_gain_db,
                ),
            )
            manifest["artifacts"] = {
                name: f"{name}.wav"
                for name in (
                    "source",
                    "reference",
                    "vocals",
                    "instrumental",
                    "converted_vocals",
                    "personalized",
                )
            }
            manifest.update(status="completed", stage="done")
            save()
            progress("done")
        except (Exception, KeyboardInterrupt) as exc:
            manifest.update(status="failed", error=str(exc))
            save()
            raise PipelineError(
                f"Job {job.name} failed during {manifest['stage']}: {exc}. See {job}"
            ) from exc
        return JobResult(job, output, manifest_path)
