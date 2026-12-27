import argparse
import subprocess
import sys
from pathlib import Path

from singvoice.backends import GenerationSpec
from singvoice.config import PipelineError, RuntimeConfig
from singvoice.pipeline import MixSpec, SingingPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate and personalize songs with zero-shot SVC."
    )
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser(
        "generate", help="Generate an original song and personalize its vocals."
    )
    generate.add_argument(
        "--caption", required=True, help="Genre, mood, instruments, vocal style."
    )
    generate.add_argument(
        "--lyrics", type=Path, required=True, help="UTF-8 lyrics text file."
    )
    generate.add_argument("--duration", type=float, default=30)
    generate.add_argument("--bpm", type=int)
    generate.add_argument("--language", default="unknown")
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--generation-steps", type=int, default=8)

    convert = commands.add_parser(
        "convert", help="Personalize a locally supplied song."
    )
    convert.add_argument("--source", type=Path, required=True)
    for command in (generate, convert):
        command.add_argument(
            "--reference",
            type=Path,
            required=True,
            help="1–25 second speech reference.",
        )
        command.add_argument("--svc-steps", type=int, default=40)
        command.add_argument("--svc-cfg", type=float, default=0.7)
        command.add_argument("--vocal-gain-db", type=float, default=0)
        command.add_argument("--instrumental-gain-db", type=float, default=0)

    doctor = commands.add_parser(
        "doctor", help="Check model environments without loading checkpoints."
    )
    doctor.add_argument("--convert-only", action="store_true")
    web = commands.add_parser("web", help="Launch the Gradio demo.")
    web.add_argument("--port", type=int, default=7860)
    web.add_argument(
        "--share", action="store_true", help="Create a temporary HTTPS share link."
    )
    web.add_argument(
        "--public",
        action="store_true",
        help="Serve a hosted demo without requiring sign-in.",
    )
    return parser


def doctor(config: RuntimeConfig, *, convert_only: bool) -> None:
    config.check_paths(generate=not convert_only)
    probes = [
        ("FFmpeg", [config.ffmpeg, "-version"], Path.cwd()),
        (
            "Demucs",
            [
                str(config.demucs_python),
                "-c",
                (
                    "import torch, torchaudio, demucs; "
                    "assert torchaudio.list_audio_backends(), 'Install a TorchAudio backend such as soundfile'; "
                    "print('CUDA available:', torch.cuda.is_available())"
                ),
            ],
            Path.cwd(),
        ),
        (
            "Seed-VC",
            [
                str(config.seed_python),
                "-c",
                "import torch, inference; print('CUDA available:', torch.cuda.is_available())",
            ],
            config.seed_repo,
        ),
    ]
    if not convert_only:
        probes.append(
            (
                "ACE-Step",
                [
                    str(config.ace_python),
                    "-c",
                    (
                        "import torch; from acestep.handler import AceStepHandler; "
                        "from acestep.inference import generate_music; "
                        "print('CUDA available:', torch.cuda.is_available())"
                    ),
                ],
                config.ace_repo,
            )
        )
    failures = []
    for name, command, cwd in probes:
        try:
            result = subprocess.run(
                command,
                cwd=cwd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                check=False,
            )
            if result.returncode:
                failures.append(name)
                print(f"{name}: FAILED\n{result.stderr[-2000:]}")
                continue
            details = result.stdout.strip().splitlines()
            print(
                f"{name}: OK ({details[0 if name == 'FFmpeg' else -1] if details else 'imported'})"
            )
            expects_cuda = (
                (name == "Demucs" and config.demucs_device == "cuda")
                or (name == "ACE-Step" and config.ace_device == "cuda")
                or (name == "Seed-VC" and config.seed_fp16)
            )
            if expects_cuda and "CUDA available: False" in result.stdout:
                failures.append(name)
                print(f"{name}: CUDA is unavailable in the configured runtime.")
        except (OSError, subprocess.TimeoutExpired) as exc:
            failures.append(name)
            print(f"{name}: FAILED ({exc})")
    if failures:
        raise PipelineError("Environment checks failed: " + ", ".join(failures))


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = RuntimeConfig.load(args.config)
        if args.command == "doctor":
            doctor(config, convert_only=args.convert_only)
            return 0
        if args.command == "web":
            from singvoice.web import launch

            launch(config, port=args.port, share=args.share, public=args.public)
            return 0
        mix = MixSpec(
            args.svc_steps, args.svc_cfg, args.vocal_gain_db, args.instrumental_gain_db
        )
        generation = None
        if args.command == "generate":
            generation = GenerationSpec(
                caption=args.caption,
                lyrics=args.lyrics.read_text(encoding="utf-8-sig"),
                duration=args.duration,
                bpm=args.bpm,
                language=args.language,
                seed=args.seed,
                inference_steps=args.generation_steps,
            )
        result = SingingPipeline(config).run(
            reference=args.reference,
            source=getattr(args, "source", None),
            generation=generation,
            mix=mix,
            progress=lambda stage: print(f"[{stage}]", file=sys.stderr, flush=True),
        )
        print(result.audio)
        return 0
    except (PipelineError, OSError, UnicodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
