import os

import torch
from transformers import BitsAndBytesConfig


class ASRServiceConfig:
    """
    Configuration class for ASR models.
    Reads environment variables for runtime configuration, with sensible defaults.
    """

    # Determine the ASR engine ('faster_whisper', 'openai_whisper' or 'transformers_whisper')
    ASR_ENGINE = os.getenv("ASR_ENGINE", "transformers_whisper")

    # Retrieve Huggingface Token
    HF_TOKEN = os.getenv("HF_TOKEN", "")
    if ASR_ENGINE in {"transformers_whisper"} and HF_TOKEN == "":
        print("You must set the HF_TOKEN environment variable to download the model.")

    # Determine the computation device (GPU or CPU)
    DEVICE = os.getenv("ASR_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

    # Model name to use (e.g., "base", "small", etc.)
    MODEL_NAME = os.getenv("ASR_MODEL", "base")

    # Path to the model directory
    MODEL_PATH = os.getenv("ASR_MODEL_PATH", os.path.join(os.path.expanduser("~"), ".cache", "whisper"))
    if not MODEL_PATH:
        MODEL_PATH = os.path.join(os.path.expanduser("~"), ".cache", "whisper")

    # Model quantization level. Defines the precision for model weights:
    #   'float32' - 32-bit floating-point precision (higher precision, slower inference)
    #   'float16' - 16-bit floating-point precision (lower precision, faster inference)
    #   'int8' - 8-bit integer precision (low precision, fastest inference)
    #   'int4' - 4-bit integer precision (lowest precision, fastest inference)
    MODEL_QUANTIZATION = os.getenv("ASR_QUANTIZATION", "float16" if torch.cuda.is_available() else "float32")
    if MODEL_QUANTIZATION not in {"float32", "float16", "int8", "int4", ""}:
        raise ValueError("Invalid MODEL_QUANTIZATION. Choose 'float32', 'float16', 'int8', or 'int4'.")

    TORCH_DTYPE = torch.float32
    if MODEL_QUANTIZATION not in {"float32"}:
        TORCH_DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

    MODEL_QUANT_CONFIG = None
    if MODEL_QUANTIZATION in {"int8"}:
        MODEL_QUANT_CONFIG = BitsAndBytesConfig(load_in_8bit=True)
        TORCH_DTYPE = "auto"
    elif MODEL_QUANTIZATION in {"int4"}:
        MODEL_QUANT_CONFIG = BitsAndBytesConfig(load_in_4bit=True)
        TORCH_DTYPE = "auto"

    # Idle timeout in seconds. If set to a non-zero value, the model will be unloaded
    # after being idle for this many seconds. A value of 0 means the model will never be unloaded.
    MODEL_IDLE_TIMEOUT = int(os.getenv("MODEL_IDLE_TIMEOUT", 0))

    # Default sample rate for audio input. 16 kHz is commonly used in speech-to-text tasks.
    SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", 16000))

    # Subtitle output options for whisperx
    SUBTITLE_MAX_LINE_WIDTH = int(os.getenv("SUBTITLE_MAX_LINE_WIDTH", 1000))
    SUBTITLE_MAX_LINE_COUNT = int(os.getenv("SUBTITLE_MAX_LINE_COUNT", 2))
    SUBTITLE_HIGHLIGHT_WORDS = os.getenv("SUBTITLE_HIGHLIGHT_WORDS", "false").lower() == "true"
