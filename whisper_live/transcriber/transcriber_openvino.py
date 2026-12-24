import librosa
import os

import openvino_genai as ov_genai
import huggingface_hub as hf_hub


class WhisperOpenVINO(object):
    def __init__(
        self,
        model_id="OpenVINO/whisper-tiny-fp16-ov",
        device="CPU",
        language="en",
        task="transcribe",
    ):
        model_path = model_id.split('/')[-1]
        cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "openvino_whisper_models")
        os.makedirs(cache_dir, exist_ok=True)
        model_path = os.path.join(cache_dir, model_path)
        if not os.path.exists(model_path):
            hf_hub.snapshot_download(model_id, local_dir=model_path)
        self.model = ov_genai.WhisperPipeline(str(model_path), device=device)
        self.is_multilingual = self.model.get_generation_config().is_multilingual
        self.language = language
        self.task = task

    def transcribe(
        self, input_audio, initial_prompt=None, hotwords=None, *, language=None, task=None
    ):
        # Passed per call (not stored on the instance) so clients sharing one
        # transcriber under single_model=True each get their own options.
        # OpenVINO GenAI rejects explicit None values for string properties.
        options = {}
        if initial_prompt is not None:
            options["initial_prompt"] = initial_prompt
        if hotwords is not None:
            options["hotwords"] = hotwords
        if self.is_multilingual:
            options["language"] = self.language if language is None else language
            options["task"] = self.task if task is None else task
        outputs = self.model.generate(
            input_audio,
            return_timestamps=True,
            **options,
        )
        outputs = [seg for seg in outputs.chunks]
        return outputs
