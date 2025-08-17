import gc
import time
from abc import ABC, abstractmethod
from io import StringIO
from threading import Lock

import torch

from ..config import ASRServiceConfig


class ASRModel(ABC):
    """
    Abstract base class for ASR (Automatic Speech Recognition) models.
    """

    model = None
    model_lock = Lock()
    last_activity_time = time.time()

    @abstractmethod
    def load_model(self):
        """
        Loads the model from the specified path.
        """
        pass

    @abstractmethod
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
        """
        Perform transcription on the given audio file.
        """
        ...

    @abstractmethod
    def language_detection(self, audio) -> tuple[str, float]:
        """
        Perform language detection on the given audio file.
        """
        ...

    def monitor_idleness(self):
        """
        Monitors the idleness of the ASR model and releases the model if it has been idle for too long.
        """
        if ASRServiceConfig.MODEL_IDLE_TIMEOUT <= 0:
            return
        while True:
            time.sleep(15)
            if time.time() - self.last_activity_time > ASRServiceConfig.MODEL_IDLE_TIMEOUT:
                with self.model_lock:
                    self.release_model()
                    break

    def release_model(self):
        """
        Unloads the model from memory and clears any cached GPU memory.
        """
        del self.model
        torch.cuda.empty_cache()
        gc.collect()
        self.model = None
        print("Model unloaded due to timeout")
