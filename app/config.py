import os
import warnings
from typing import Any

import torch


class ASRServiceConfigClass:
    """A mutable configuration object for the ASR service.

    This preserves the original public attribute names so existing code can
    continue to access values as `ASRServiceConfig.<NAME>`. The object can be
    reloaded from the environment by calling `ASRServiceConfig.reload()`.
    """

    def __init__(self) -> None:
        # Initialize attributes by reading the environment once
        self.reload()

    def reload(self) -> None:
        """(Re)read configuration from environment variables and validate."""
        self.ASR_ENGINE, self.MODEL_NAME = self._get_engine_and_model()

        self.HF_TOKEN = os.getenv("HF_TOKEN", "")
        if self.ASR_ENGINE == "transformers" and self.HF_TOKEN == "":
            warnings.warn("HF_TOKEN is empty; set HF_TOKEN to download gated Hugging Face models.", stacklevel=2)

        self.DEVICE = os.getenv("ASR_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

        self.MODEL_PATH = self._get_model_cache()
        self.TORCH_DTYPE, self.MODEL_QUANT_CONFIG = self._get_model_quantization(self.DEVICE)

        # Idle timeout in seconds. 0 means never unload.
        self.MODEL_IDLE_TIMEOUT = int(os.getenv("MODEL_IDLE_TIMEOUT", 0))

        # Default sample rate for audio input.
        self.SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", 16000))

        # Subtitle output options for whisperx

        self.SUBTITLE_MAX_LINE_WIDTH = int(os.getenv("SUBTITLE_MAX_LINE_WIDTH", 1000))
        self.SUBTITLE_MAX_LINE_COUNT = int(os.getenv("SUBTITLE_MAX_LINE_COUNT", 2))
        self.SUBTITLE_HIGHLIGHT_WORDS = os.getenv("SUBTITLE_HIGHLIGHT_WORDS", "false").lower() == "true"

    def as_dict(self) -> dict[str, Any]:
        """Return a serializable snapshot of the current configuration."""
        return {
            "ASR_ENGINE": self.ASR_ENGINE,
            "MODEL_NAME": self.MODEL_NAME,
            "HF_TOKEN": self.HF_TOKEN,
            "DEVICE": self.DEVICE,
            "MODEL_PATH": self.MODEL_PATH,
            "TORCH_DTYPE": str(self.TORCH_DTYPE),
            "MODEL_QUANT_CONFIG": repr(self.MODEL_QUANT_CONFIG),
            "MODEL_IDLE_TIMEOUT": self.MODEL_IDLE_TIMEOUT,
            "SAMPLE_RATE": self.SAMPLE_RATE,
        }

    def _get_engine_and_model(self) -> tuple[str, str]:
        """Derive engine and model name from environment with the same rules as before."""
        ASR_ENGINE = os.getenv("ASR_ENGINE", "transformers")
        MODEL_NAME = os.getenv("ASR_MODEL", "tiny")

        if ASR_ENGINE == "transformers":
            if MODEL_NAME.startswith("openai/whisper-"):
                return ASR_ENGINE, MODEL_NAME

            if MODEL_NAME in {"turbo"}:
                MODEL_NAME = "openai/whisper-large-v3-" + MODEL_NAME
                return ASR_ENGINE, MODEL_NAME

            MODEL_NAME = "openai/whisper-" + MODEL_NAME

        return ASR_ENGINE, MODEL_NAME

    def _get_model_cache(self) -> str:
        """Return a sensible model cache path depending on engine or explicit env var."""
        ASR_ENGINE = os.getenv("ASR_ENGINE", "transformers")
        MODEL_PATH = os.getenv("ASR_MODEL_PATH", "")

        if MODEL_PATH:
            return MODEL_PATH

        if ASR_ENGINE == "transformers":
            return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")

        return os.path.join(os.path.expanduser("~"), ".cache", "whisper")

    def _get_model_quantization(self, torch_device: str) -> tuple[torch.dtype | str, Any | None]:
        """Compute TORCH_DTYPE and optional quant config based on env vars and device.

        Matches previous behavior but keeps the logic local to this class.
        """
        is_cuda = torch_device == "cuda"

        if not is_cuda:
            return "float32", None

        MODEL_QUANTIZATION = os.getenv("ASR_QUANTIZATION", "")

        if MODEL_QUANTIZATION in {"float32", "", None}:
            return "float32", None

        if MODEL_QUANTIZATION == "float16":
            return "float16", None

        # Import BitsAndBytesConfig lazily if needed to avoid heavy imports when not used.
        from transformers import BitsAndBytesConfig

        if MODEL_QUANTIZATION == "int8":
            return "auto", BitsAndBytesConfig(load_in_8bit=True)

        if MODEL_QUANTIZATION == "int4":
            return "auto", BitsAndBytesConfig(load_in_4bit=True)

        raise ValueError("Invalid MODEL_QUANTIZATION. Choose 'float32', 'float16', 'int8', or 'int4'.")


# Module-level instance kept for compatibility with existing imports and tests.
ASRServiceConfig = ASRServiceConfigClass()
