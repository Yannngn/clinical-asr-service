import time
from io import StringIO
from threading import Thread
from typing import TextIO

import torch
import whisper
from whisper.utils import WriteJSON, WriteSRT, WriteTSV, WriteTXT, WriteVTT

from ..config import ASRServiceConfig
from .base import ASRModel


class OpenAIWhisperASR(ASRModel):
    def load_model(self):
        if torch.cuda.is_available():
            self.model = whisper.load_model(name=ASRServiceConfig.MODEL_NAME, download_root=ASRServiceConfig.MODEL_PATH).cuda()
        else:
            self.model = whisper.load_model(name=ASRServiceConfig.MODEL_NAME, download_root=ASRServiceConfig.MODEL_PATH)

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

        options_dict: dict = {"task": task}
        if language:
            options_dict["language"] = language
        if initial_prompt:
            options_dict["initial_prompt"] = initial_prompt
        if word_timestamps:
            options_dict["word_timestamps"] = word_timestamps
        with self.model_lock:
            result = self.model.transcribe(audio, **options_dict)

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

        # make log-Mel spectrogram and move to the same device as the model
        mel = whisper.log_mel_spectrogram(audio, self.model.dims.n_mels).to(self.model.device)

        # detect the spoken language
        with self.model_lock:
            _, probs = self.model.detect_language(mel)
        detected_lang_code = max(probs, key=probs.get)  # type: ignore[]

        return detected_lang_code, probs[max(probs)]  # type: ignore[]

    def write_result(self, result: dict, file: TextIO, output: str | None):
        # Instantiate the appropriate writer and call its instance method.
        # The local writers don't accept an `options` kwarg, so we don't pass it here.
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
