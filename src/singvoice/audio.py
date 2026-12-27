import math
import re
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

from singvoice.config import PipelineError

SAMPLE_RATE = 44100


@dataclass(frozen=True)
class WaveInfo:
    frames: int
    rate: int
    channels: int

    @property
    def duration(self) -> float:
        return self.frames / self.rate


@dataclass(frozen=True)
class Levels:
    peak_db: float
    rms_db: float


def wave_info(path: Path) -> WaveInfo:
    try:
        with wave.open(str(path), "rb") as audio:
            return WaveInfo(
                audio.getnframes(), audio.getframerate(), audio.getnchannels()
            )
    except (OSError, EOFError, wave.Error) as exc:
        raise PipelineError(f"Invalid PCM WAV: {path}") from exc


class AudioProcessor:
    def __init__(self, ffmpeg: str, timeout: int):
        self.ffmpeg = ffmpeg
        self.timeout = timeout

    def _run(self, arguments: list[str]) -> str:
        try:
            result = subprocess.run(
                [self.ffmpeg, "-hide_banner", "-nostdin", "-y", *arguments],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise PipelineError(f"FFmpeg failed: {exc}") from exc
        if result.returncode:
            raise PipelineError(f"FFmpeg failed: {result.stderr.strip()[-2000:]}")
        return result.stderr

    def normalize(self, source: Path, output: Path, *, channels: int) -> WaveInfo:
        if not source.is_file():
            raise PipelineError(f"Audio file not found: {source}")
        self._run(
            [
                "-loglevel",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                str(source),
                "-map",
                "0:a:0",
                "-vn",
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                str(channels),
                "-c:a",
                "pcm_s16le",
                str(output),
            ]
        )
        info = wave_info(output)
        if info.frames == 0:
            raise PipelineError(f"Empty audio file: {source}")
        return info

    def levels(self, path: Path) -> Levels:
        report = self._run(
            [
                "-loglevel",
                "info",
                "-i",
                str(path),
                "-af",
                "astats=reset=0",
                "-f",
                "null",
                "-",
            ]
        )
        # astats emits channel values first and overall values last.
        values = {}
        for name in ("Peak level dB", "RMS level dB"):
            matches = re.findall(rf"{name}:\s*([-+\w.]+)", report)
            if not matches:
                raise PipelineError(f"Could not measure levels for {path}")
            values[name] = float(matches[-1])
        return Levels(values["Peak level dB"], values["RMS level dB"])

    def validate_reference(self, path: Path) -> None:
        duration = wave_info(path).duration
        if not 1 <= duration <= 25.01:
            raise PipelineError("Provide a speech reference between 1 and 25 seconds.")
        if self.levels(path).rms_db < -55:
            raise PipelineError("The speech reference is silent or too quiet.")

    def mix(
        self,
        instrumental: Path,
        converted: Path,
        original_vocals: Path,
        output: Path,
        *,
        vocal_gain_db: float,
        instrumental_gain_db: float,
    ) -> dict[str, float]:
        backing = wave_info(instrumental)
        voice = wave_info(converted)
        original = wave_info(original_vocals)
        if any(info.rate != SAMPLE_RATE for info in (backing, voice, original)):
            raise PipelineError("Mix inputs must use the canonical sample rate.")
        if backing.channels != 2 or voice.channels != 1:
            raise PipelineError(
                "Mix inputs must be stereo accompaniment and mono converted vocals."
            )
        if abs(backing.frames - original.frames) > SAMPLE_RATE * 0.1:
            raise PipelineError("Separated stems have inconsistent durations.")

        drift = voice.duration - backing.duration
        if abs(drift) > max(0.25, backing.duration * 0.005):
            raise PipelineError(
                f"Converted vocal duration differs by {drift:.3f}s; check Seed-VC output."
            )
        original_db = self.levels(original_vocals).rms_db
        converted_db = self.levels(converted).rms_db
        if not math.isfinite(original_db) or not math.isfinite(converted_db):
            raise PipelineError("Original or converted vocal stem is silent.")
        # Preserve the original vocal balance, with bounded compensation for separation artifacts.
        matched_gain = max(-12.0, min(12.0, original_db - converted_db))
        temporary = output.with_name("mix_float.wav")
        filters = (
            f"[0:a]volume={instrumental_gain_db}dB[backing];"
            f"[1:a]pan=stereo|c0=c0|c1=c0,volume={matched_gain + vocal_gain_db}dB,"
            f"apad=whole_len={backing.frames},atrim=end_sample={backing.frames}[voice];"
            "[backing][voice]amix=inputs=2:duration=first:normalize=0[mix]"
        )
        self._run(
            [
                "-loglevel",
                "error",
                "-i",
                str(instrumental),
                "-i",
                str(converted),
                "-filter_complex",
                filters,
                "-map",
                "[mix]",
                "-c:a",
                "pcm_f32le",
                str(temporary),
            ]
        )
        peak = self.levels(temporary).peak_db
        if not math.isfinite(peak):
            raise PipelineError("The mixed waveform has no finite signal.")
        attenuation = min(0.0, -1.0 - peak)
        self._run(
            [
                "-loglevel",
                "error",
                "-i",
                str(temporary),
                "-af",
                f"volume={attenuation}dB",
                "-c:a",
                "pcm_s16le",
                str(output),
            ]
        )
        temporary.unlink()
        if wave_info(output).frames != backing.frames:
            raise PipelineError("Final mix length differs from the accompaniment.")
        return {
            "duration_seconds": backing.duration,
            "conversion_drift_seconds": drift,
            "vocal_rms_gain_db": matched_gain,
            "master_gain_db": attenuation,
            "peak_dbfs": self.levels(output).peak_db,
        }
