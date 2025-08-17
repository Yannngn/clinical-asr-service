import time
from io import StringIO
from threading import Thread
from typing import TextIO

import whisper
from faster_whisper import WhisperModel

from ..config import ASRServiceConfig
from ..utils import WriteJSON, WriteSRT, WriteTSV, WriteTXT, WriteVTT
from .base import ASRModel


class FasterWhisperASR(ASRModel):
    def load_model(self):
        kwargs = {
            "model_size_or_path": ASRServiceConfig.MODEL_NAME,
            "device": ASRServiceConfig.DEVICE,
            "download_root": ASRServiceConfig.MODEL_PATH,
        }

        kwargs["compute_type"] = ASRServiceConfig.TORCH_DTYPE  # type: ignore

        self.model = WhisperModel(**kwargs)  # type: ignore

        Thread(target=self.monitor_idleness, daemon=True).start()

    def transcribe(
        self,
        audio,
        task: str | None,
        language: str | None,
        initial_prompt: str | None,
        vad_filter: bool | None,
        word_timestamps: bool | None,
        options: dict | None,
        output,
    ) -> StringIO:
        self.last_activity_time = time.time()

        with self.model_lock:
            if self.model is None:
                self.load_model()

        # faster-whisper requires a valid task for multilingual tokenizers.
        # Default to 'transcribe' when task is not provided.
        options_dict: dict = {"task": task or "transcribe"}
        if language:
            options_dict["language"] = language
        if initial_prompt:
            options_dict["initial_prompt"] = initial_prompt
        if vad_filter:
            options_dict["vad_filter"] = True
        if word_timestamps:
            options_dict["word_timestamps"] = True

        with self.model_lock:
            segments = []
            text = ""
            segment_generator, info = self.model.transcribe(audio, beam_size=5, **options_dict)
            for segment in segment_generator:
                segments.append(segment)
                text = text + segment.text
            result = {"language": options_dict.get("language", info.language), "segments": segments, "text": text}

        output_file = StringIO()
        self.write_result(result, output_file, output)  # type: ignore[]
        output_file.seek(0)

        return output_file

    def language_detection(self, audio) -> tuple[str, float]:
        self.last_activity_time = time.time()

        with self.model_lock:
            if self.model is None:
                self.load_model()

        # load audio and pad/trim it to fit 30 seconds
        audio = whisper.pad_or_trim(audio)

        # detect the spoken language
        with self.model_lock:
            segments, info = self.model.transcribe(audio, beam_size=5)  # type: ignore[]
            detected_lang_code = info.language
            detected_language_confidence = info.language_probability

        return detected_lang_code, detected_language_confidence

    def write_result(self, result: dict, file: TextIO, output: str | None):
        output_dir = ""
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

        writer.write_result(result, file=file)
