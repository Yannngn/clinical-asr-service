import time
from dataclasses import dataclass
from io import StringIO
from threading import Thread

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

    def transcribe(self, audio, task: str | None, output: str | None, **kwargs) -> StringIO:
        self._wake_model()

        options_dict: dict = {"generate_kwargs": {"task": task or "transcribe"}}

        if "return_timestamps" in kwargs:
            options_dict["return_timestamps"] = True

        if "language" in kwargs:
            options_dict["return_language"] = True

        output_dir = ""
        if "output_dir" in kwargs:
            output_dir = kwargs["output_dir"]

        result: dict = self.pipeline(audio, **options_dict)  # type: ignore

        text_acc = result.get("text", "")
        segments: list[Segment] = []
        chunks: list[dict] = result.get("chunks", [])
        for ch in chunks:
            start, end = ch.get("timestamp", (0.0, 0.0))
            segments.append(Segment(start=start, end=end, text=str(ch.get("text", "")).strip()))

        result_dict = {
            "language": result.get("language", kwargs.get("language")),
            "segments": segments,
            "text": text_acc,
        }

        output_file = StringIO()
        self.write_result(result_dict, output_file, output, output_dir)
        output_file.seek(0)

        return output_file

    def language_detection(self, audio) -> tuple[str, float]:
        self.last_activity_time = time.time()

        with self.model_lock:
            if getattr(self, "pipeline", None) is None:
                self.load_model()

        result = self.pipeline(audio, return_language=True)
        lang = result.get("language", "")  # type: ignore[assignment]
        score = 1.0 if lang else 0.0
        return lang, score
