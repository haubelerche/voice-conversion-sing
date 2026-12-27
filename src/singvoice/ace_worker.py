"""ACE-Step entry point executed in ACE-Step's own Python environment."""

import json
import shutil
import sys
from pathlib import Path


def main() -> None:
    repo = Path(sys.argv[1])
    request = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    destination = Path(sys.argv[3])
    sys.path.insert(0, str(repo))

    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music

    handler = AceStepHandler()
    message, success = handler.initialize_service(
        project_root=str(repo),
        config_path=request["model"],
        device=request["device"],
        offload_to_cpu=request["offload_to_cpu"],
        offload_dit_to_cpu=request["offload_to_cpu"],
    )
    if not success:
        raise RuntimeError(message)

    params = GenerationParams(
        task_type="text2music",
        caption=request["caption"],
        lyrics=request["lyrics"],
        duration=request["duration"],
        bpm=request["bpm"],
        vocal_language=request["language"],
        instrumental=False,
        inference_steps=request["inference_steps"],
        seed=request["seed"],
        thinking=False,
        use_cot_caption=False,
        use_cot_lyrics=False,
        use_cot_metas=False,
        use_cot_language=False,
    )
    config = GenerationConfig(
        batch_size=1,
        audio_format="wav",
        use_random_seed=False,
        seeds=[request["seed"]],
    )
    result = generate_music(
        handler, None, params, config, save_dir=str(destination.parent)
    )
    if not result.success or len(result.audios) != 1:
        raise RuntimeError(
            result.error or result.status_message or "ACE-Step produced no audio."
        )
    shutil.copyfile(result.audios[0]["path"], destination)


if __name__ == "__main__":
    main()
