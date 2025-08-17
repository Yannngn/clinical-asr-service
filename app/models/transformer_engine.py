import time
from dataclasses import dataclass
from io import StringIO
from threading import Thread
from typing import TextIO

import torch
from transformers import (
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    Pipeline,
    WhisperFeatureExtractor,
    WhisperModel,
    WhisperProcessor,
    WhisperTokenizer,
    pipeline,
)

from ..config import ASRServiceConfig
from ..utils import WriteJSON, WriteSRT, WriteTSV, WriteTXT, WriteVTT
from .base import ASRModel


@dataclass
class Segment:
    start: float
    end: float
    text: str


class TransformersASR(ASRModel):
    """
    Whisper-on-transformers specific engine.
    Assumes:
      - return_timestamps is supported
      - output dict has 'text' and 'chunks' (each chunk has start/end/text)
      - language can be passed and is returned
    """

    def load_model(self):
        # Determine quantization configuration and preferred torch dtype
        torch_dtype = ASRServiceConfig.TORCH_DTYPE
        quantization_config = ASRServiceConfig.MODEL_QUANT_CONFIG

        model_id = ASRServiceConfig.MODEL_NAME
        model_kwargs = {
            "torch_dtype": torch_dtype,
            "quantization_config": quantization_config,
            "low_cpu_mem_usage": True,
            "use_safetensors": True,
            "device_map": torch.device(ASRServiceConfig.DEVICE),
        }

        model: WhisperModel = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, **model_kwargs)

        self.processor: WhisperProcessor = AutoProcessor.from_pretrained(model_id)

        tokenizer: WhisperTokenizer = WhisperTokenizer.from_pretrained(model_id)
        feature_extractor = WhisperFeatureExtractor.from_pretrained(model_id)

        # Create pipeline using the loaded model instance and integer device id
        self.pipeline: Pipeline = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=tokenizer,
            feature_extractor=feature_extractor,
            torch_dtype=torch_dtype,
        )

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
            if getattr(self, "pipeline", None) is None:
                self.load_model()

        kwargs: dict = {}
        # Whisper on transformers does not support 'char' timestamps.
        # Use 'word' for word-level timestamps, or True to request segment-level timestamps.
        kwargs["return_timestamps"] = "word" if word_timestamps else True

        if options:
            kwargs.update(options)

        result = self.pipeline(audio, **kwargs)

        text_acc = result.get("text", "")  # type: ignore[assignment]
        segments: list[Segment] = []
        for ch in result.get("chunks", []):  # type: ignore[assignment]
            start = float(ch.get("start", 0.0))
            end = float(ch.get("end", start))
            segments.append(Segment(start=start, end=end, text=ch.get("text", "").strip()))

        result_dict = {
            "language": result.get("language", language),  # type: ignore[assignment]
            "segments": segments,
            "text": text_acc,
        }

        output_file = StringIO()
        self.write_result(result_dict, output_file, output)
        output_file.seek(0)
        return output_file

    def language_detection(self, audio) -> tuple[str, float]:
        self.last_activity_time = time.time()

        with self.model_lock:
            if getattr(self, "pipeline", None) is None:
                self.load_model()

        result = self.pipeline(audio)
        lang = result.get("language", "")  # type: ignore[assignment]
        score = 1.0 if lang else 0.0
        return lang, score

    def write_result(self, result: dict, file: TextIO, output: str | None):
        """
        Write the result_dict to output_file using the appropriate writer based on output format.
        """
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
