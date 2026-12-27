from pathlib import Path

from singvoice.backends import GenerationSpec
from singvoice.config import PipelineError, RuntimeConfig
from singvoice.pipeline import MixSpec, SingingPipeline


def launch(config: RuntimeConfig, *, port: int) -> None:
    try:
        import gradio as gr
    except ImportError as exc:
        raise PipelineError(
            'Install the web extra with: pip install -e ".[web]"'
        ) from exc

    pipeline = SingingPipeline(config)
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
            GenerationSpec(caption, lyrics, duration, seed=int(seed))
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
        theme=gr.themes.Soft(primary_hue="indigo"),
        analytics_enabled=False,
    ) as demo:
        gr.Markdown(
            "# SingVoice\nPersonalized music generation and zero-shot singing voice conversion."
        )
        with gr.Row():
            with gr.Column():
                mode = gr.Radio(
                    ["Generate a song", "Convert a song"],
                    value="Generate a song",
                    label="Workflow",
                )
                reference = gr.Audio(
                    label="Speech reference (1–25 seconds)",
                    sources=["upload", "microphone"],
                    type="filepath",
                )
                with gr.Group(visible=True) as generation_fields:
                    caption = gr.Textbox(
                        label="Music description",
                        placeholder="Acoustic pop, warm guitar, intimate lead vocals",
                    )
                    lyrics = gr.Textbox(label="Original lyrics", lines=6)
                    with gr.Row():
                        duration = gr.Slider(
                            10, 180, value=30, step=5, label="Duration (seconds)"
                        )
                        seed = gr.Number(value=42, precision=0, label="Generation seed")
                with gr.Group(visible=False) as source_fields:
                    source = gr.Audio(
                        label="Source song (authorized local audio)",
                        type="filepath",
                        sources=["upload"],
                    )
                with gr.Accordion("Conversion and mix settings", open=False):
                    steps = gr.Slider(
                        10, 50, value=40, step=1, label="Seed-VC diffusion steps"
                    )
                    vocal = gr.Slider(
                        -12, 12, value=0, step=0.5, label="Vocal gain (dB)"
                    )
                    backing = gr.Slider(
                        -12, 12, value=0, step=0.5, label="Instrumental gain (dB)"
                    )
                submit = gr.Button("Personalize song", variant="primary")
            with gr.Column():
                original = gr.Audio(label="Source song", interactive=False)
                converted = gr.Audio(label="Converted singing voice", interactive=False)
                personalized = gr.Audio(label="Personalized song", interactive=False)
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
                duration,
                seed,
                steps,
                vocal,
                backing,
            ],
            outputs=[original, converted, personalized, manifest],
            concurrency_limit=1,
        )
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", server_port=port, share=False
    )
