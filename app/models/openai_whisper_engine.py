import time
from io import StringIO
from threading import Thread

import torch
import whisper

from ..config import ASRServiceConfig
from .base import ASRModel


class OpenAIWhisperASR(ASRModel):
    def load_model(self):
        if torch.cuda.is_available():
            self.model = whisper.load_model(name=ASRServiceConfig.MODEL_NAME, download_root=ASRServiceConfig.MODEL_PATH).cuda()
        else:
            self.model = whisper.load_model(name=ASRServiceConfig.MODEL_NAME, download_root=ASRServiceConfig.MODEL_PATH)

        Thread(target=self.monitor_idleness, daemon=True).start()

    def transcribe(self, audio, task: str | None, output: str | None, **kwargs) -> StringIO:
        self._wake_model()

        options_dict: dict = {"task": task}
        for key in {"language", "initial_prompt"}:
            if key in kwargs:
                options_dict[key] = kwargs[key]
            options_dict["initial_prompt"] = kwargs["initial_prompt"]

        if "word_timestamps" in kwargs:
            options_dict["word_timestamps"] = True

        output_dir = ""
        if "output_dir" in kwargs:
            output_dir = kwargs["output_dir"]

        with self.model_lock:
            result = self.model.transcribe(audio, **options_dict)

        output_file = StringIO()
        self.write_result(result, output_file, output, output_dir)  # type: ignore[]
        output_file.seek(0)

        return output_file

    def language_detection(self, audio) -> tuple[str, float]:
        self.last_activity_time = time.time()

        with self.model_lock:
            if self.model is None:
                self.load_model()

        # load audio and pad/trim it to fit 30 seconds
        audio = whisper.pad_or_trim(audio)

        # make log-Mel spectrogram and move to the same device as the model
        mel = whisper.log_mel_spectrogram(audio, self.model.dims.n_mels).to(self.model.device)

        # detect the spoken language
        with self.model_lock:
            _, probs = self.model.detect_language(mel)
        detected_lang_code = max(probs, key=probs.get)  # type: ignore[]

        return detected_lang_code, probs[max(probs)]  # type: ignore[]
