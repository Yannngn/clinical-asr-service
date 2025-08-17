import gc
import time
from abc import ABC, abstractmethod
from io import StringIO
from threading import Lock
from typing import TextIO

import torch

from ..config import ASRServiceConfig
from ..utils import WriteJSON, WriteSRT, WriteTSV, WriteTXT, WriteVTT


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
    def transcribe(self, audio, task: str | None, output: str | None, **kwargs) -> StringIO:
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

    def _wake_model(self):
        self.last_activity_time = time.time()

        with self.model_lock:
            if self.model is None:
                self.load_model()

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

    def write_result(self, result: dict, file: TextIO, output: str | None, output_dir: str = ""):
        # Instantiate the appropriate writer and call its instance method.
        # The local writers don't accept an `options` kwarg, so we don't pass it here.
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
