# Clinical ASR Service

Automatic Speech Recognition microservice supporting multiple Whisper-based backends (Transformers, Faster-Whisper, OpenAI Whisper) with unified output writers and Docker/Compose deployment (CPU & GPU).

## Highlights
* Multiple engines behind a single factory (`ASRModelFactory`) selected via `ASR_ENGINE`.
* Output formats: TXT, JSON, SRT, VTT, TSV (writers in `app/utils.py`).
* Config entirely via environment variables (`ASRServiceConfig`).
* Optional quantization (fp16 / int8 / int4) via BitsAndBytes for Transformers engine.
* Idle auto‑unload to reclaim GPU/CPU memory (`MODEL_IDLE_TIMEOUT`).
* Reproducible dependency management with `uv` + `uv.lock` and extras (`cpu`, `cuda`).

## Quick Start (Local CPU)
```bash
# Install dependencies (CPU extra)
uv sync --extra cpu

# (optional) activate venv
source .venv/bin/activate

# Transcribe via CLI entry (if implemented) or run web service
clinical-asr-service  # or: python main.py
```

## Environment Variables (Key)
| Variable | Purpose | Default |
|----------|---------|---------|
| `ASR_ENGINE` | Engine: `transformers_whisper` | transformers_whisper |
| `ASR_MODEL` | Model id / size (`openai/whisper-tiny.en`, `tiny`, etc.) | base |
| `ASR_MODEL_PATH` | Local model cache dir | `~/.cache/whisper` |
| `ASR_DEVICE` | `cpu` or `cuda` (auto if GPU) | auto |
| `ASR_QUANTIZATION` | `float32`,`float16`,`int8`,`int4` or empty | float16 (GPU) / float32 (CPU) |
| `MODEL_IDLE_TIMEOUT` | Seconds before unload (0 disables) | 0 |
| `HF_TOKEN` | Hugging Face token (needed for gated models) | "" |
| `SAMPLE_RATE` | Audio resample rate | 16000 |
| `SUBTITLE_MAX_LINE_WIDTH` | Subtitle formatting width | 1000 |
| `SUBTITLE_MAX_LINE_COUNT` | Subtitle lines per block | 2 |
| `SUBTITLE_HIGHLIGHT_WORDS` | Highlight words (bool) | false |

Copy `.env.example` to `.env` and adjust values for Docker / Compose.

## Engine Selection
Set `ASR_ENGINE`:
* `transformers_whisper` (default): Uses Hugging Face `transformers` `AutoModelForSpeechSeq2Seq` + pipeline. Supports BitsAndBytes quantization.
* `faster_whisper`: Uses `faster-whisper` (CTranslate2). Guard `compute_type` (quantization) to non-empty.
* `openai_whisper`: Uses original `openai-whisper` Python package.

Result contract each engine returns to writers:
```python
{
	"language": str,
	"segments": [segment_obj],  # each has start, end, text
	"text": str  # full transcript
}
```

## Quantization
Control via `ASR_QUANTIZATION`:
* `float16` (GPU recommended)
* `int8` / `int4` → BitsAndBytes configuration auto-built (`MODEL_QUANT_CONFIG`).
* For `faster_whisper`, only set `compute_type` when non-empty string.

## Docker (CPU)
```bash
docker build -f Dockerfile -t clinical-asr-service:cpu .
docker run --rm -p 9000:9000 --env-file .env clinical-asr-service:cpu
```

## Docker (GPU)
Regenerate lock with CUDA extra first:
```bash
uv lock --extras cuda
docker build -f Dockerfile.gpu --build-arg EXTRAS=cuda -t clinical-asr-service:gpu .
docker run --gpus all -p 9000:9000 --env-file .env clinical-asr-service:gpu
```
Ensure host has NVIDIA Container Toolkit installed.

## Docker Compose
```bash
# CPU service
docker compose up --build app_cpu

# GPU service (profile gated)
docker compose --profile gpu up --build app_gpu
```

## Testing
Parametric smoke tests in `tests/test_engines.py`:
```bash
PYTHONPATH=. pytest -q
```
Tests download a short MLK sample from HF; requires network. Engines skip gracefully if dependencies or models unavailable.

## Extending: Adding a New Engine
1. Create subclass in `app/models/` (see existing engines).
2. Implement `load_model()` (set `self.model` or `self.pipeline`), start idle monitor.
3. Implement `transcribe(...)` assembling result dict with segment objects (dataclass or whisper segment object acceptable).
4. Implement `language_detection` (return (language, confidence)).
5. Add branch to `ASRModelFactory.create_asr_model()`.
6. Ensure writer compatibility (segment has `start`, `end`, `text`).

## Writers
Located in `app/utils.py` (`WriteTXT/JSON/SRT/VTT/TSV`). JSON writer safely serializes dataclass or object segments. Avoid mutating input result.

## Common Issues & Fixes
| Issue | Cause | Fix |
|-------|-------|-----|
| `Invalid compute type:` | Empty string passed to faster-whisper `compute_type` | Ensure `ASR_QUANTIZATION` empty → do not set `compute_type` |
| `CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH` | Torch CUDA wheel vs runtime mismatch | Install matching torch wheel (see pytorch.org) or rebuild image with correct CUDA |
| HF token prompt | `HF_TOKEN` unset for gated model | Export `HF_TOKEN` or choose tiny/ungated model |
| Type checker complaining about `.to(device)` | Overload ambiguity | Use `model.to(device=torch.device(...))` |
| Missing `app` in tests | PYTHONPATH not set | Run `PYTHONPATH=. pytest` |

## Development Workflow
```bash
# Add a dependency
uv add somepkg
uv lock --extras cpu --extras cuda

# Run formatter / tests (if you add tooling later)
pytest -q
```

## Troubleshooting Steps
1. Recreate venv: `rm -rf .venv && uv sync --extra cpu`.
2. Regenerate lock after pyproject changes: `uv lock --extras cpu --extras cuda`.
3. Inspect model download issues: ensure `HF_TOKEN` and network reach HF.
4. GPU issues: verify `nvidia-smi` in container; check PyTorch CUDA version: `python -c 'import torch;print(torch.version.cuda)'`.

## License
Add license information here (currently not provided).

---
Questions or improvements: open an issue or update `.github/copilot-instructions.md` when introducing new patterns.
