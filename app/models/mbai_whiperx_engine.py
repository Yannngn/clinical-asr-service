from io import StringIO
from threading import Thread
from typing import TextIO

import whisperx
from whisperx.audio import N_SAMPLES
from whisperx.diarize import DiarizationPipeline
from whisperx.utils import WriteJSON, WriteSRT, WriteTSV, WriteTXT, WriteVTT

from ..config import ASRServiceConfig
from .base import ASRModel

# VISIT AND ACCEPT TERMS FOR:
## https://huggingface.co/pyannote/speaker-diarization-3.1
## https://huggingface.co/pyannote/segmentation-3.0


class WhisperXASR(ASRModel):
    def __init__(self):
        super().__init__()
        self.model = {"whisperx": None, "diarize_model": None, "align_model": {}}

    def load_model(self):
        asr_options = {"without_timestamps": False}
        compute_type = ASRServiceConfig.TORCH_DTYPE
        self.model["whisperx"] = whisperx.load_model(
            ASRServiceConfig.MODEL_NAME,
            device=ASRServiceConfig.DEVICE,
            asr_options=asr_options,
            compute_type=compute_type,
        )

        if ASRServiceConfig.HF_TOKEN:
            self.model["diarize_model"] = DiarizationPipeline(use_auth_token=ASRServiceConfig.HF_TOKEN, device=ASRServiceConfig.DEVICE)

        Thread(target=self.monitor_idleness, daemon=True).start()

    def transcribe(self, audio, task: str | None, output: str | None, **kwargs) -> StringIO:
        self._wake_model()

        options_dict = {"task": task}
        for key in {"language"}:
            if key in kwargs:
                options_dict[key] = kwargs[key]

        diarize_dict = {"diarize": kwargs.get("diarize", False)}
        for key in {"min_speakers", "max_speakers"}:
            if key in kwargs:
                diarize_dict[key] = kwargs.get(key, None)

        output_dir = ""
        if "output_dir" in kwargs:
            output_dir = kwargs["output_dir"]

        with self.model_lock:
            result = self.model["whisperx"].transcribe(audio, **options_dict)
            language = result["language"]

        # Load the required model and cache it
        # If we transcribe models in many different languages, this may lead to OOM problems
        if result["language"] in self.model["align_model"]:
            model_x, metadata = self.model["align_model"][result["language"]]
        else:
            # Align model should use a compatible compute_type as well
            self.model["align_model"][result["language"]] = whisperx.load_align_model(
                language_code=result["language"], device=ASRServiceConfig.DEVICE
            )
            model_x, metadata = self.model["align_model"][result["language"]]

        # Align whisper output
        result = whisperx.align(result["segments"], model_x, metadata, audio, ASRServiceConfig.DEVICE, return_char_alignments=False)

        if diarize_dict["diarize"] and ASRServiceConfig.HF_TOKEN:
            min_speakers = diarize_dict["min_speakers"]
            max_speakers = diarize_dict["max_speakers"]
            # add min/max number of speakers if known
            diarize_segments = self.model["diarize_model"](audio, min_speakers, max_speakers)
            result = whisperx.assign_word_speakers(diarize_segments, result)

        result["language"] = language

        output_file = StringIO()
        self.write_result(result, output_file, output, output_dir)
        output_file.seek(0)

        return output_file

    def language_detection(self, audio):
        with self.model_lock:
            if self.model is None:
                self.load_model()
            if audio.shape[0] < N_SAMPLES:
                print("Warning: audio is shorter than 30s, language detection may be inaccurate.")
            results = self.model["whisperx"].model.detect_language(audio)
            language = results[0]
            language_probability = round(float(results[1]), 2)
            print(f"Detected language: {language} ({language_probability}) in first 30s of audio...")
        return language, language_probability

    def write_result(self, result: dict, file: TextIO, output: str | None, output_dir: str = ""):
        default_options = {
            "max_line_width": ASRServiceConfig.SUBTITLE_MAX_LINE_WIDTH,
            "max_line_count": ASRServiceConfig.SUBTITLE_MAX_LINE_COUNT,
            "highlight_words": ASRServiceConfig.SUBTITLE_HIGHLIGHT_WORDS,
        }

        if output == "srt":
            writer = WriteSRT(output_dir)
        elif output == "vtt":
            writer = WriteVTT(output_dir)
        elif output == "tsv":
            writer = WriteTSV(output_dir)
        elif output == "json":
            writer = WriteJSON(output_dir)
        else:
            writer = WriteTXT(output_dir)

        writer.write_result(result, file=file, options=default_options)
