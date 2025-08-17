from .config import ASRServiceConfig
from .models.base import ASRModel
from .models.faster_whisper_engine import FasterWhisperASR
from .models.mbai_whiperx_engine import WhisperXASR
from .models.openai_whisper_engine import OpenAIWhisperASR
from .models.transformer_engine import TransformersASR


class ASRModelFactory:
    @staticmethod
    def create_asr_model() -> ASRModel:
        if ASRServiceConfig.ASR_ENGINE == "openai":
            return OpenAIWhisperASR()
        elif ASRServiceConfig.ASR_ENGINE == "faster":
            return FasterWhisperASR()
        elif ASRServiceConfig.ASR_ENGINE == "transformers":
            return TransformersASR()
        elif ASRServiceConfig.ASR_ENGINE == "whisperx":
            return WhisperXASR()
        else:
            raise ValueError(f"Unsupported ASR engine: {ASRServiceConfig.ASR_ENGINE}")
