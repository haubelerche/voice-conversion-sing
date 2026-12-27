import os
from pathlib import Path

from singvoice.backends import GenerationSpec
from singvoice.config import PipelineError, RuntimeConfig
from singvoice.pipeline import MixSpec, SingingPipeline

DEMO_CAPTION = (
    "English acoustic pop song, a solo female singer clearly singing the lyrics from the first beat, "
    "upfront dry lead vocal throughout, minimal fingerpicked guitar accompaniment, 96 BPM"
)
DEMO_LYRICS = """[Verse]
Morning light across the floor
I tie my shoes and close the door

[Chorus]
With open skies and room to grow
I will follow where the river flows"""


def launch(
    config: RuntimeConfig, *, port: int, share: bool = False, public: bool = False
) -> None:
    try:
        import gradio as gr
        from starlette.middleware import Middleware
        from starlette.middleware.gzip import GZipMiddleware
    except ImportError as exc:
        raise PipelineError(
            'Install the web extra with: pip install -e ".[web]"'
        ) from exc

    pipeline = SingingPipeline(config)
    if share or public:
        config.check_paths(generate=True)
    password = None if public else os.environ.get("SINGVOICE_DEMO_PASSWORD")
    auth = (
        (os.environ.get("SINGVOICE_DEMO_USER", "demo"), password) if password else None
    )
    hosted = share or public or auth is not None

    class PageCompression(GZipMiddleware):
        async def __call__(self, scope, receive, send):
            path = scope.get("path", "")
            if scope["type"] == "http" and (
                path in {"/", "/config"} or path.startswith("/assets/")
            ):
                await super().__call__(scope, receive, send)
            else:
                await self.app(scope, receive, send)
    labels = {
        "reference": "Preparing your voice reference",
        "generate": "Generating the source song with ACE-Step",
        "source": "Preparing the source audio",
        "separate": "Separating vocals with Demucs",
        "convert": "Converting singing voice with Seed-VC",
        "mix": "Balancing and mixing the final audio",
        "done": "Complete",
    }

    progress_tracker = gr.Progress()

    def process(
        mode,
        reference,
        source,
        caption,
        lyrics,
        language,
        duration,
        seed,
        steps,
        vocal,
        backing,
        progress=progress_tracker,
    ):
        if not reference:
            raise gr.Error("Upload or record a speech reference first.")
        if mode == "Convert a song" and not source:
            raise gr.Error("Upload the source song first.")
        generation = (
            GenerationSpec(caption, lyrics, duration, language=language, seed=int(seed))
            if mode == "Generate a song"
            else None
        )
        stages = list(labels)
        if generation is None:
            stages.remove("generate")

        def report(stage: str) -> None:
            progress(stages.index(stage) / (len(stages) - 1), desc=labels[stage])

        try:
            result = pipeline.run(
                reference=Path(reference),
                source=Path(source) if generation is None else None,
                generation=generation,
                mix=MixSpec(int(steps), 0.7, vocal, backing),
                progress=report,
            )
        except PipelineError as exc:
            raise gr.Error(str(exc)) from exc
        return (
            str(result.directory / "source.wav"),
            str(result.directory / "converted_vocals.wav"),
            str(result.audio),
            str(result.manifest),
        )

    with gr.Blocks(
        title="SingVoice",
        theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"),
        analytics_enabled=False,
        css="""
        .gradio-container { max-width: 1200px !important; margin: 0 auto; }
        #studio-title { padding: 20px 0 12px; }
        #studio-title h1 { font-size: clamp(2.25rem, 5vw, 3.5rem); letter-spacing: -0.045em; }
        #workspace { align-items: flex-start; }
        #personalized-output { border-color: var(--color-accent) !important; }
        """,
    ) as demo:
        gr.Markdown(
            "# SingVoice\nCreate an original song in your own voice. ACE-Step 1.5, Demucs and Seed-VC run the full generation and conversion workflow.",
            elem_id="studio-title",
        )
        with gr.Row(elem_id="workspace"):
            with gr.Column():
                gr.Markdown("## Create your song")
                mode = gr.Radio(
                    ["Generate a song", "Convert a song"],
                    value="Generate a song",
                    label="Workflow",
                )
                reference = gr.Audio(
                    label="Your voice reference (1–25 seconds)",
                    sources=["upload", "microphone"],
                    type="filepath",
                )
                gr.Markdown(
                    "Record 5–15 seconds of clear speech, or upload a recording you have permission to use."
                )
                with gr.Group(visible=True) as generation_fields:
                    caption = gr.Textbox(
                        label="Music description",
                        value=DEMO_CAPTION,
                    )
                    lyrics = gr.Textbox(
                        label="Original lyrics", lines=6, value=DEMO_LYRICS
                    )
                    language = gr.Dropdown(
                        choices=[
                            ("English", "en"),
                            ("Vietnamese", "vi"),
                            ("Chinese", "zh"),
                            ("Japanese", "ja"),
                            ("Korean", "ko"),
                            ("Spanish", "es"),
                            ("Auto / other", "unknown"),
                        ],
                        value="en",
                        label="Vocal language",
                    )
                    with gr.Row():
                        duration = gr.Slider(
                            10,
                            60 if hosted else 180,
                            value=30,
                            step=5,
                            label="Duration (seconds)",
                        )
                        seed = gr.Number(
                            value=2026, precision=0, label="Generation seed"
                        )
                with gr.Group(visible=False) as source_fields:
                    source = gr.Audio(
                        label="Source song (authorized local audio)",
                        type="filepath",
                        sources=["upload"],
                    )
                with gr.Accordion("Conversion and mix settings", open=False):
                    steps = gr.Slider(
                        10,
                        50,
                        value=30 if hosted else 40,
                        step=1,
                        label="Seed-VC diffusion steps",
                    )
                    vocal = gr.Slider(
                        -12, 12, value=0, step=0.5, label="Vocal gain (dB)"
                    )
                    backing = gr.Slider(
                        -12, 12, value=0, step=0.5, label="Instrumental gain (dB)"
                    )
                submit = gr.Button("Personalize song", variant="primary")
            with gr.Column():
                gr.Markdown(
                    "## Listen & download\nThe result will appear here after generation, stem separation, voice conversion and mixing."
                )
                personalized = gr.Audio(
                    label="Personalized song",
                    interactive=False,
                    elem_id="personalized-output",
                )
                with gr.Accordion("Compare source and converted vocals", open=True):
                    preview_format = "mp3" if hosted else None
                    original = gr.Audio(
                        label="Source song", interactive=False, format=preview_format
                    )
                    converted = gr.Audio(
                        label="Converted singing voice",
                        interactive=False,
                        format=preview_format,
                    )
                manifest = gr.File(label="Job report", interactive=False)
        mode.change(
            lambda selected: (
                gr.update(visible=selected == "Generate a song"),
                gr.update(visible=selected == "Convert a song"),
            ),
            inputs=mode,
            outputs=[generation_fields, source_fields],
            queue=False,
        )
        submit.click(
            process,
            inputs=[
                mode,
                reference,
                source,
                caption,
                lyrics,
                language,
                duration,
                seed,
                steps,
                vocal,
                backing,
            ],
            outputs=[original, converted, personalized, manifest],
            concurrency_limit=1,
        )
    demo.queue(default_concurrency_limit=1, max_size=3 if hosted else None).launch(
        server_name="127.0.0.1",
        server_port=port,
        share=share,
        auth=auth,
        max_file_size="100mb" if hosted else None,
        app_kwargs={"middleware": [Middleware(PageCompression, compresslevel=5)]},
    )
