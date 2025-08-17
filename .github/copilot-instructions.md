# Copilot Instructions (Project-Specific Guide)

Purpose: Fast orientation for AI coding agents contributing here. Focus on real patterns in this repo (Python ASR service using multiple Whisper backends) — keep changes minimal, leverage existing abstractions, preserve lockfile determinism.

## Architecture Overview
- Entry point: `main.py` / `app/webservice.py` (FastAPI service expected; CLI entry `clinical-asr-service`).
- Core config: `app/config.py` (`ASRServiceConfig`) pulls all runtime settings from env (engine, model name, device, quantization, paths, HF token, idle timeout, subtitle settings). Always modify behavior via env vars, not hard-coded constants.
- Engine abstraction: `app/models/base.py` defines `ASRModel` with `load_model`, `transcribe`, `language_detection`, idle unload logic. Subclasses:
  - `faster_whisper_engine.py` (CTranslate2 based)
  - `openai_whisper_engine.py` (openai/whisper)
  - `transformer_engine.py` (Hugging Face Transformers Whisper)
- Factory: `app/factory.py` selects engine from `ASRServiceConfig.ASR_ENGINE` (`transformers_whisper` default). Always use `ASRModelFactory.create_asr_model()` in tests / features.
- Writers & utilities: `app/utils.py` implements uniform output writers (TXT/VTT/SRT/TSV/JSON) operating on a result dict with `segments` (objects or dataclass) + `text`.
- Result shape contract (engines -> writers): `{ 'language': <str>, 'segments': <list of segment-like objects>, 'text': <full transcript> }`. Segment objects must expose `start`, `end`, `text` or be dataclasses/objects convertible by `WriteJSON`.

## Key Patterns & Conventions
- Thread-safety: Engines hold `model_lock` ensuring lazy load inside transcribe; keep that pattern if adding engines.
- Idle unloading: Call `Thread(target=self.monitor_idleness, daemon=True).start()` after successful model load.
- Quantization: Exposed via env `ASR_QUANTIZATION` -> config sets `MODEL_QUANT_CONFIG` (BitsAndBytes) plus `TORCH_DTYPE`. Use these instead of recomputing logic inside engines.
- Device selection: Use `ASRServiceConfig.DEVICE` (already auto-selects CUDA if available). Do not probe torch.cuda again in engines.
- Output selection: Engines call `self.write_result(result_dict, output_file, output)` and pass through the requested format string. Keep `output` values aligned with writers (`json`,`srt`,`vtt`,`tsv`, fallback txt).
- Timestamp choice (transformers engine): `word_timestamps` flag -> `'word'` else `True`; never request unsupported `'char'`.
- Faster-whisper compute type: Only set `compute_type` if a non-empty quantization value is provided; avoid passing empty string.

## Dependency & Build Workflow
- Packaging: Single `pyproject.toml` + `uv.lock`. Extras: `cpu`, `cuda`. Always update lock with `uv lock --extras <extra>` after modifying deps affecting that extra.
- Install (Docker): Two-phase `uv sync` — first with only metadata (pyproject+lock) then after copying source. Use `--extra <EXTRAS>` where `EXTRAS` is build arg (cpu/cuda). Avoid editing lock manually.
- Large deps (torch, faster-whisper, transformers, bitsandbytes) pinned via lock; for CUDA builds ensure lock reflects correct index. If torch index mismatch errors occur, regenerate lock for `cuda` extra.
- Keep `.dockerignore` updated to exclude models, test artifacts, venv, caches.

## Testing Patterns
- Parametrized smoke test (see `tests/test_engines.py`) creates engine via factory using small models (`tiny` / `openai/whisper-tiny.en`). Writers validated by checking JSON output contains `segments` and transcript length.
- Tests download a short sample audio (MLK clip). Network required; skip gracefully when engine unavailable.
- When adding tests: rely on `ASRServiceConfig` modifications (class attributes) before factory invocation instead of monkeypatching modules.

## Extending Engines
Checklist when introducing a new engine:
1. Subclass `ASRModel` in `app/models/`.
2. Implement `load_model` (assign `self.model` or `self.pipeline`) + start idle monitor thread.
3. Implement `transcribe` building a `result_dict` with required keys & segment objects.
4. Implement `language_detection` (approximation acceptable; can return confidence stub if backend lacks scoring).
5. Add selection branch in `ASRModelFactory`.
6. Ensure segment objects serialize cleanly (dataclass or expose public attrs). Avoid mutating `result` in writers.

## Common Pitfalls & Fixes
- Missing HF token: Transformer engine prints reminder if `HF_TOKEN` empty. Provide `HF_TOKEN` for gated models; non-gated tiny models may still work.
- Quantization mishandling: Passing empty string as compute type to faster-whisper causes ctranslate2 error; ensure guard.
- Type-checker confusion (`model.to(device)` overload): Use keyword `device=` or cast if adding such calls.
- Returning unsupported timestamps: Do not set `'char'` for Whisper; use `'word'` or boolean.
- JSON writer mutation: Already fixed to copy segments; preserve this behavior.

## Runtime & Environment
- All config through environment variables (see `.env.example`). Do not hardcode model names or devices.
- Idle timeout: If `MODEL_IDLE_TIMEOUT>0`, model auto-unloads; long-running inference code should refresh `last_activity_time` (engines already do this at start of `transcribe`).
- GPU image: Uses `Dockerfile.gpu`; ensure lock built with `cuda` extra. If torch wheel mismatch (cuDNN errors) rebuild lock & image.

## Typical Commands
- Sync deps locally (cpu): `uv sync --extra cpu`
- Sync deps (cuda): `uv sync --extra cuda`
- Regenerate lock (all): `uv lock --extras cpu --extras cuda`
- Run tests: `pytest -q` (set `PYTHONPATH=.` if needed)
- Build CPU image: `docker build -f Dockerfile -t clinical-asr-service:cpu .`
- Build GPU image: `docker build -f Dockerfile.gpu --build-arg EXTRAS=cuda -t clinical-asr-service:gpu .`

## When Editing
- Touch only necessary engine or writer code; preserve public method signatures.
- Keep `ASRServiceConfig` as single source of truth for model/runtime settings.
- After dependency changes: update lock, don’t hand-edit `uv.lock`.

Feedback welcome: Clarify engines, build, or tests? Add details about webservice endpoints if needed once implemented.
