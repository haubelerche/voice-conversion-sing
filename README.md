# SingVoice

Zero-shot singing voice conversion and personalized music generation using ACE-Step 1.5, Demucs and Seed-VC. SingVoice converts the singing timbre of an original generated song or a locally supplied recording using a short speech reference. No speaker-specific training is required.

## Live demo

[Open the SingVoice demo](https://f66b690a6ee51d.app.lhr.life)

Record or upload 5–15 seconds of speech to try the demo without an account. Select **Generate a song** to try the prefilled prompt and lyrics, or **Convert a song** to use your own recording. Click **Personalize song** to generate and download the final WAV.

The demo runs on a local GPU through a temporary HTTPS link. The link may change when the tunnel reconnects. See the [local web demo instructions](#local-web-demo) to run it from this repository.

## Workflow

```mermaid
flowchart LR
    Prompt[Music caption and lyrics] --> ACE[ACE-Step 1.5]
    ACE --> Source[Source song]
    Local[Local song] --> Source
    Source --> D[Demucs HTDemucs]
    D --> V[Original vocal stem]
    D --> I[Instrumental stem]
    V --> S[Seed-VC v1 singing model]
    R[Speech reference] --> S
    S --> C[Converted vocals]
    C --> M[FFmpeg audio mixing]
    I --> M
    M --> O[Personalized song]
```

| Stage | Implementation | Design |
| --- | --- | --- |
| Music generation | ACE-Step 1.5 Turbo | Text-conditioned music generation with supplied lyrics, duration, and seed. |
| Source separation | Demucs HTDemucs | Two-stem vocal and accompaniment separation. |
| Voice conversion | Seed-VC v1, 44.1 kHz SVC | Source F0 conditioning, fixed duration factor, no semitone shift, and a short target speech reference. |
| Mixing | FFmpeg | Canonical sample rate, RMS-based vocal level matching, sample-length alignment, and peak headroom. |
| Orchestration | Python | Isolated model processes, per-job artifacts, stage timing, and persistent logs. |

The two source modes share a single conversion pipeline. Pitch conditioning and fixed length guide the conversion to retain the source melody and phrasing. The accompaniment is preserved from the separation stage. Conversion is generative, so phoneme accuracy, pitch contours, and synchronization can vary with source separation quality and the voice reference.

## Installation

Requirements include Git, [uv](https://docs.astral.sh/uv/), [FFmpeg](https://ffmpeg.org/download.html) on `PATH`, Python 3.11+ for the orchestrator and preferably an NVIDIA CUDA GPU. Allow disk space for model weights and separate PyTorch environments. Check the CUDA requirements of the selected ACE-Step distribution against the installed graphics driver. The commands below target Windows PowerShell and an NVIDIA GPU. Linux users can substitute `.venv/bin/python` for `.venv/Scripts/python.exe` and use the equivalent shell syntax.

### 1. Install the orchestrator

```powershell
git clone https://github.com/haubelerche/voice-conversion-sing.git
cd voice-conversion-sing
uv venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -e ".[web]"
Copy-Item config.example.toml config.toml
New-Item -ItemType Directory -Force models
```

### 2. Install ACE-Step 1.5

```powershell
git clone https://github.com/ACE-Step/ACE-Step-1.5.git models/ACE-Step-1.5
git -C models/ACE-Step-1.5 checkout 2e59c9d00d62c86ddb3d3b779203a20663f001f7
Push-Location models/ACE-Step-1.5
uv sync --locked --python 3.11
Pop-Location
```

The adapter uses the upstream Python API with a single Turbo generation and CPU offloading enabled by default. It skips the optional language model because the caller supplies the caption and lyrics. Model initialization acquires the necessary default checkpoints through ACE-Step. Follow the [upstream setup instructions](https://github.com/ACE-Step/ACE-Step-1.5) if your accelerator requires a different PyTorch distribution.

### 3. Install Demucs

```powershell
uv venv --python 3.11 models/demucs-env
uv pip install --python models/demucs-env/Scripts/python.exe torch==2.4.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python models/demucs-env/Scripts/python.exe demucs==4.0.1 "numpy<2" soundfile==0.12.1
```

### 4. Install Seed-VC

```powershell
git clone https://github.com/Plachtaa/seed-vc.git models/seed-vc
git -C models/seed-vc checkout 51383efd921027683c89e5348211d93ff12ac2a8
uv venv --python 3.10 models/seed-vc/.venv
uv pip install --python models/seed-vc/.venv/Scripts/python.exe torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python models/seed-vc/.venv/Scripts/python.exe -r requirements/seed-vc.txt
```

Seed-VC downloads its singing conversion, pitch estimator, speaker embedding, and vocoder checkpoints on first use. Demucs similarly downloads its HTDemucs weights. Model code and weights retain their upstream licenses.

### 5. Verify the installation

```powershell
.venv/Scripts/singvoice.exe doctor
```

Edit `config.toml` to adjust paths and devices. The check verifies imports and CUDA availability without loading weights. For conversion-only use, ACE-Step installation is optional and the check is `singvoice doctor --convert-only`.

## Usage

Use a clear 1–25 second speech recording of yourself or a speaker who has authorized the use of their voice. A clean 5–15 second reference is a practical starting point. Use original lyrics or source audio that you have the right to process.

### Generate and personalize an original song

```powershell
.venv/Scripts/singvoice.exe generate --reference reference.wav --caption "Intimate acoustic pop, fingerpicked guitar, warm lead vocal" --lyrics examples/lyrics.txt --duration 30 --language en --seed 42
```

### Convert an existing local song

```powershell
.venv/Scripts/singvoice.exe convert --source my-song.wav --reference reference.wav --svc-steps 40
```

Both commands accept `--vocal-gain-db`, `--instrumental-gain-db`, and `--svc-cfg`. Generation also accepts `--bpm`, `--language`, `--seed`, and `--generation-steps`. `--config PATH` is a global option that precedes the subcommand. The default is `config.toml` in the current directory.

### Local web demo

```powershell
.venv/Scripts/singvoice.exe web
```

Open `http://127.0.0.1:7860`. Record or upload a speech reference, select the generation or conversion workflow, and preview the source, converted vocal and final mix. The local demo queues one inference job at a time and allows the final result and job report to be downloaded.

To make the running demo available over a temporary HTTPS link, start it with `--share` after completing the model installation. The host computer must stay on and connected. You can set `SINGVOICE_DEMO_USER` and `SINGVOICE_DEMO_PASSWORD` in the launch environment to require a login. The credentials stay outside the repository.

```powershell
.venv/Scripts/singvoice.exe web --share
```

When publishing the demo through a reverse proxy or an existing HTTPS tunnel, use `singvoice web --public` to allow guests to use the app without an account.

## Job output

Each invocation creates an isolated directory under `outputs/<job-id>/`.

```text
outputs/<job-id>/
    source.wav
    reference.wav
    vocals.wav
    instrumental.wav
    converted_vocals.wav
    personalized.wav
    manifest.json
    logs/
    ace_step/          # generation mode only
    demucs/
    seed_vc/
```

The final artifact is a 44.1 kHz stereo PCM WAV. The manifest records generation and conversion settings, elapsed time per stage, duration drift, level matching, and output peak. Failed jobs retain their manifest and model logs for diagnosis. User recordings and model weights are excluded from Git.

## Engineering decisions

- Each model runs in an isolated process using its own Python interpreter. Sequential execution releases model GPU allocations between stages and avoids conflicting PyTorch versions.
- Seed-VC receives the separated vocals with `f0-condition=True`, `auto-f0-adjust=False`, `semi-tone-shift=0`, and `length-adjust=1.0` to condition the model on source pitch and timing.
- The mixer measures the original and converted vocal RMS, applies bounded gain compensation, compensates small frame-count drift through padding or trimming, and attenuates the final float mix to at most -1 dBFS before PCM export.
- Each job has its own artifact namespace and atomic manifest writes. A significant timing mismatch or silent vocal stem fails with an actionable error.
- For limited VRAM, start with a short song, keep ACE-Step CPU offloading enabled, and use a small Demucs segment. Demucs can run on CPU by changing its device in the configuration. For CPU Seed-VC, disable `fp16`; CPU inference may take substantially longer.

## Testing

The test suite uses synthetic PCM fixtures, real FFmpeg processing and deterministic test doubles for the external model processes. It verifies both source modes, failure manifests, duration alignment and clipping prevention without downloading neural model weights.

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
```

End-to-end neural inference requires the three separately installed model environments and their checkpoints. The first real run may take longer while downloading weights. Evaluate converted singing against the source using listening tests, F0 error, lyric intelligibility, and speaker similarity before comparing model quality across references.

## Upstream projects

- [ACE-Step 1.5](https://github.com/ACE-Step/ACE-Step-1.5) and its [inference API](https://github.com/ACE-Step/ACE-Step-1.5/blob/main/docs/en/INFERENCE.md)
- [Demucs](https://github.com/facebookresearch/demucs)
- [Seed-VC](https://github.com/Plachtaa/seed-vc) and the [zero-shot voice conversion paper](https://arxiv.org/abs/2411.09943)
