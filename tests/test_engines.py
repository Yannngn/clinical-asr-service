import os
import tempfile

import pytest
import requests

from app.config import ASRServiceConfig
from app.factory import ASRModelFactory

MLK_URL = "https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac"


def download_audio(url, dest):
    r = requests.get(url)
    r.raise_for_status()
    with open(dest, "wb") as f:
        f.write(r.content)


@pytest.mark.parametrize(
    "engine,model_name",
    [
        ("transformers", "turbo"),
        ("faster", "tiny"),
        ("openai", "tiny"),
        ("whisperx", "tiny"),
    ],
)
def test_asr_engine_smoke(engine: str, model_name: str):
    """Generic smoke test that loads an ASR engine via the factory and transcribes a short clip.

    The test will be skipped if the factory cannot create the requested engine or if the
    engine cannot be loaded in the current environment.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = os.path.join(tmpdir, "mlk.flac")
        download_audio(MLK_URL, audio_path)

        # Set environment variables and reload the config so derived values
        # (like TORCH_DTYPE / MODEL_QUANT_CONFIG) are recomputed.
        os.environ["ASR_ENGINE"] = engine
        os.environ["ASR_MODEL"] = model_name
        os.environ["ASR_DEVICE"] = "cpu"
        ASRServiceConfig.reload()

        try:
            asr = ASRModelFactory.create_asr_model()
        except Exception as e:
            pytest.fail(f"Engine not available via factory: {engine} ({e})")

        try:
            asr.load_model()
        except Exception as e:
            pytest.fail(f"Failed to load model for engine {engine}: {e}")

        try:
            output = asr.transcribe(
                audio_path,
                task="transcribe",
                language="en",
                initial_prompt=None,
                vad_filter=None,
                word_timestamps=False,
                options=None,
                output="json",
            )
        except Exception as e:
            pytest.fail(f"Transcription failed for engine {engine}: {e}")

        result = output.getvalue()
        # Basic checks
        assert result, "empty output"
        assert "segments" in result or len(result) > 20
