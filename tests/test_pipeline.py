import json
import math
import shutil
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from singvoice.audio import SAMPLE_RATE, AudioProcessor, wave_info
from singvoice.backends import GenerationSpec, ModelBackends
from singvoice.config import PipelineError, RuntimeConfig
from singvoice.pipeline import SingingPipeline


def write_signal(
    path: Path,
    *,
    frames: int = SAMPLE_RATE * 2,
    channels: int = 1,
    amplitude: float = 0.5,
    frequency: int = 440,
) -> Path:
    samples = bytearray()
    for index in range(frames):
        value = int(
            32767 * amplitude * math.sin(2 * math.pi * frequency * index / SAMPLE_RATE)
        )
        samples.extend(struct.pack("<h", value) * channels)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(samples)
    return path


class FakeModels:
    def generate(self, spec, job):
        return write_signal(job / "generated.wav", channels=2)

    def separate(self, source, job):
        frames = wave_info(source).frames
        vocals = write_signal(job / "raw_vocals.wav", frames=frames, channels=2)
        instrumental = write_signal(
            job / "raw_instrumental.wav", frames=frames, channels=2, frequency=220
        )
        return vocals, instrumental

    def convert(self, vocals, reference, job, *, steps, cfg):
        return write_signal(
            job / "raw_converted.wav",
            frames=wave_info(vocals).frames - 128,
            amplitude=0.9,
        )


@unittest.skipUnless(
    shutil.which("ffmpeg"), "FFmpeg is required for audio integration tests"
)
class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.reference = write_signal(self.root / "reference.wav")
        self.source = write_signal(self.root / "song.wav", channels=2)
        self.config = RuntimeConfig(
            "ffmpeg",
            self.root / "jobs",
            60,
            self.root,
            Path(sys.executable),
            "acestep-v15-turbo",
            "cpu",
            False,
            Path(sys.executable),
            "htdemucs",
            "cpu",
            7,
            self.root,
            Path(sys.executable),
            False,
        )
        (self.root / "inference.py").touch()
        (self.root / "acestep").mkdir()
        (self.root / "acestep" / "inference.py").touch()
        self.pipeline = SingingPipeline(self.config)
        self.pipeline.backends = FakeModels()

    def tearDown(self):
        self.temporary.cleanup()

    def assert_completed(self, result, mode):
        manifest = json.loads(result.manifest.read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "completed")
        self.assertEqual(manifest["mode"], mode)
        self.assertEqual(wave_info(result.audio).frames, wave_info(self.source).frames)
        self.assertEqual(wave_info(result.audio).channels, 2)
        self.assertLessEqual(manifest["mix_metrics"]["peak_dbfs"], -0.99)
        for artifact in manifest["artifacts"].values():
            self.assertTrue((result.directory / artifact).is_file())

    def test_both_workflows_and_job_isolation(self):
        convert = self.pipeline.run(
            reference=self.reference, source=self.source, progress=lambda _: None
        )
        generate = self.pipeline.run(
            reference=self.reference,
            generation=GenerationSpec("Acoustic pop", "Morning light"),
            progress=lambda _: None,
        )
        self.assert_completed(convert, "convert")
        self.assert_completed(generate, "generate")
        self.assertNotEqual(convert.directory, generate.directory)

    def test_pipeline_preserves_failure_manifest(self):
        with (
            patch.object(
                self.pipeline.backends,
                "convert",
                side_effect=PipelineError("model error"),
            ),
            self.assertRaisesRegex(PipelineError, "failed during convert"),
        ):
            self.pipeline.run(
                reference=self.reference, source=self.source, progress=lambda _: None
            )
        (job,) = list(self.config.output_dir.iterdir())
        manifest = json.loads((job / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(manifest["stage"], "convert")
        self.assertFalse((job / "personalized.wav").exists())

    def test_reference_validation(self):
        short = write_signal(self.root / "short.wav", frames=1000)
        with self.assertRaisesRegex(PipelineError, "between 1 and 25 seconds"):
            self.pipeline.run(
                reference=short, source=self.source, progress=lambda _: None
            )

    def test_mix_preserves_sample_count_and_prevents_clipping(self):
        backing = write_signal(self.root / "backing.wav", channels=2, amplitude=0.9)
        voice = write_signal(
            self.root / "voice.wav", frames=SAMPLE_RATE * 2 - 100, amplitude=0.9
        )
        original = write_signal(self.root / "original.wav", channels=2, amplitude=0.9)
        output = self.root / "mixed.wav"
        processor = AudioProcessor("ffmpeg", 60)
        metrics = processor.mix(
            backing, voice, original, output, vocal_gain_db=6, instrumental_gain_db=6
        )
        self.assertLess(metrics["master_gain_db"], 0)
        self.assertLessEqual(metrics["peak_dbfs"], -0.99)
        self.assertEqual(wave_info(output).frames, SAMPLE_RATE * 2)
        mismatched = write_signal(self.root / "mismatched.wav", frames=SAMPLE_RATE)
        with self.assertRaisesRegex(PipelineError, "duration differs"):
            processor.mix(
                backing,
                mismatched,
                original,
                output,
                vocal_gain_db=0,
                instrumental_gain_db=0,
            )

    def test_seed_vc_uses_singing_model_and_fixed_pitch(self):
        backend = ModelBackends(self.config)
        captured = []

        def fake_process(command, **kwargs):
            captured.extend(command)
            output = Path(command[command.index("--output") + 1])
            write_signal(output / "converted.wav")

        job = self.root / "adapter"
        job.mkdir()
        with patch("singvoice.backends.run_process", side_effect=fake_process):
            result = backend.convert(
                self.source, self.reference, job, steps=40, cfg=0.7
            )
        self.assertTrue(result.is_file())
        for flag, value in {
            "--f0-condition": "True",
            "--auto-f0-adjust": "False",
            "--semi-tone-shift": "0",
            "--length-adjust": "1.0",
        }.items():
            self.assertEqual(captured[captured.index(flag) + 1], value)


if __name__ == "__main__":
    unittest.main()
