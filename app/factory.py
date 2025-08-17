from .config import ASRServiceConfig
from .models.base import ASRModel
from .models.faster_whisper_engine import FasterWhisperASR
from .models.openai_whisper_engine import OpenAIWhisperASR
from .models.transformer_engine import TransformersASR


class ASRModelFactory:
    @staticmethod
    def create_asr_model() -> ASRModel:
        if ASRServiceConfig.ASR_ENGINE == "openai_whisper":
            return OpenAIWhisperASR()
        elif ASRServiceConfig.ASR_ENGINE == "faster_whisper":
            return FasterWhisperASR()
        elif ASRServiceConfig.ASR_ENGINE == "transformers_whisper":
            return TransformersASR()
        else:
            raise ValueError(f"Unsupported ASR engine: {ASRServiceConfig.ASR_ENGINE}")
