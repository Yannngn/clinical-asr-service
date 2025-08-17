from io import StringIO
from threading import Thread

import whisper
from faster_whisper import WhisperModel

from ..config import ASRServiceConfig
from .base import ASRModel


class FasterWhisperASR(ASRModel):
    def load_model(self):
        kwargs: dict = {
            "model_size_or_path": ASRServiceConfig.MODEL_NAME,
            "device": ASRServiceConfig.DEVICE,
            "download_root": ASRServiceConfig.MODEL_PATH,
        }

        self.model = WhisperModel(**kwargs)

        Thread(target=self.monitor_idleness, daemon=True).start()

    def transcribe(self, audio, task: str | None, output: str | None, **kwargs) -> StringIO:
        self._wake_model()

        options_dict: dict = {"task": task or "transcribe"}
        for key in {"language", "initial_prompt"}:
            if key in kwargs:
                options_dict[key] = kwargs[key]
        for key in {"vad_filter", "word_timestamps"}:
            if key in kwargs:
                options_dict[key] = True

        output_dir = ""
        if "output_dir" in kwargs:
            output_dir = kwargs["output_dir"]

        with self.model_lock:
            segments = []
            text = ""
            segment_generator, info = self.model.transcribe(audio, beam_size=5, **options_dict)
            for segment in segment_generator:
                segments.append(segment)
                text = text + segment.text
            result = {"language": options_dict.get("language", info.language), "segments": segments, "text": text}

        output_file = StringIO()
        self.write_result(result, output_file, output, output_dir)  # type: ignore[]
        output_file.seek(0)

        return output_file

    def language_detection(self, audio) -> tuple[str, float]:
        self._wake_model()

        # load audio and pad/trim it to fit 30 seconds
        audio = whisper.pad_or_trim(audio)

        # detect the spoken language
        with self.model_lock:
            segments, info = self.model.transcribe(audio, beam_size=5)  # type: ignore[]
            detected_lang_code = info.language
            detected_language_confidence = info.language_probability

        return detected_lang_code, detected_language_confidence
