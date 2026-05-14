# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository layout

Three parallel implementations of the same Moshi/Mimi inference stack, plus a shared web client:

- `moshi/` — PyTorch implementation (research / GPU inference). Python package `moshi`.
- `moshi_mlx/` — MLX implementation for Apple Silicon. Python package `moshi_mlx`. Depends on `rustymimi` for the audio codec.
- `rust/` — Rust workspace (production server, CLI, and `rustymimi` pyo3 bindings). Members: `moshi-core`, `moshi-backend`, `moshi-server`, `moshi-cli`, `mimi-pyo3`.
- `client/` — TypeScript + React + Vite web UI used by all three backends.
- `configs/` — JSON model configs (e.g. `moshi_7b_202409.json`, `stt_*.json`) consumed by every backend.
- `scripts/` — Standalone Python scripts: model import/export across formats (`import_pytorch.py`, `import_mlx.py`, `import_rust.py`, `import_*_lora.py`, `quantize_mlx.py`, `export_quantized.py`), and benchmarks (`mimi_streaming_test.py`, `moshi_benchmark.py`, `test_mlx.py`).

The three backends are intentionally redundant: each consumes the same `configs/*.json` and HF model repos, and all speak the same WebSocket protocol (defined in `rust/protocol.md`). Changes to model structure usually need to be mirrored across `moshi/moshi/models/`, `moshi_mlx/moshi_mlx/models/`, and `rust/moshi-core/src/`.

## Commands

### PyTorch backend (`moshi/`)
```bash
pip install -e 'moshi[dev]'                # dev install
cd moshi && flake8                         # lint
cd moshi && pytest tests                   # tests (requires installed package)
python -m moshi.server [--hf-repo ...]     # run server on :8998 (PyTorch)
python -m moshi.client                     # CLI client
python scripts/mimi_streaming_test.py      # Mimi sanity test (from repo root)
python scripts/moshi_benchmark.py          # Moshi GPU benchmark (from repo root)
```

### MLX backend (`moshi_mlx/`) — macOS / Apple Silicon
```bash
pip install -e 'moshi_mlx[dev]'
cd moshi_mlx && uvx ruff check             # lint
cd moshi_mlx && uvx ruff format --check    # format check
cd moshi_mlx && pyright                    # types
python -m moshi_mlx.local -q 4             # CLI inference, 4-bit quant
python -m moshi_mlx.local_web              # web UI on :8998
```
Note: `moshi_mlx` uses **ruff** (not flake8) and **pyright**; `moshi` uses **flake8** only. Both: 120-char line limit.

### Rust backend (`rust/`)
```bash
cd rust
cargo check
cargo clippy -- -D warnings
cargo fmt --all -- --check
cargo test
# Run server (pick one feature):
cargo run --features cuda  --bin moshi-backend -r -- --config moshi-backend/config.json    standalone
cargo run --features metal --bin moshi-backend -r -- --config moshi-backend/config-q8.json standalone
cargo run --bin moshi-cli  -r -- tui --host localhost
# Build rustymimi Python bindings:
maturin dev -r -m rust/mimi-pyo3/Cargo.toml
```
The Rust server uses **https** by default (needs `key.pem`/`cert.pem` in `rust/`; generate with the `openssl req` line in `rust/README.md`). PyTorch and MLX servers use http.

### Web client (`client/`)
```bash
cd client && npm install
npm run dev      # vite dev server
npm run build    # outputs to client/dist (consumed by rust server via static_dir)
npm run lint
```

### Pre-commit
Run after install:
```bash
pre-commit install
```
The hooks run per package: `flake8` + `pytest` for `moshi/`, `ruff check` + `ruff format --check` + `pyright` for `moshi_mlx/`. See `.pre-commit-config.yaml`.

## Architecture

### Mimi (neural audio codec)
Streaming codec: 24 kHz audio → 12.5 Hz tokens (frame size 1920 samples = 80 ms), 8 codebooks for Moshi use (up to 32 total). SEANet encoder/decoder wrap a small Transformer; quantization via residual VQ (split semantic + acoustic). Implemented three times:
- PyTorch: `moshi/moshi/models/compression.py` (`MimiModel`) + `modules/seanet.py` + `quantization/`
- MLX: `moshi_mlx/moshi_mlx/models/mimi.py` (but in practice MLX imports `rustymimi` for the codec)
- Rust: `rust/moshi-core/src/mimi.rs` + `seanet.rs` + `quantization.rs`

**Streaming contract:** always feed multiples of `frame_size` (1920 samples). Partial frames are not supported (>=0.2.5a). On GPU, frame size must be constant per session — calls are CUDA-graphed. Desynchronized batches are handled via `set_exec_mask` on both `LMGen` and `Mimi` — masked entries don't advance internal state.

### Moshi LM
Two-transformer architecture predicting both audio codebook tokens and text "inner monologue":
- **Temporal Transformer** (large, ~7B) — operates on the time axis at 12.5 Hz.
- **Depth Transformer** (small) — models inter-codebook dependencies within one time step.

Token streams: 1 text token + 8 audio codebooks per Mimi frame; the model also generates an audio stream for itself separate from the user's input audio (full-duplex). See `moshi/moshi/models/lm.py` (`LMModel`, `LMGen`) and `rust/moshi-core/src/lm.rs` + `lm_generate*.rs`.

### Loaders / model entry points
`moshi/moshi/models/loaders.py` is the canonical loader. Default repo: `kyutai/moshiko-pytorch-bf16`. Constants: `SAMPLE_RATE=24000`, `FRAME_RATE=12.5`, `MIMI_NAME`, `MOSHI_NAME`. Different HF repos exist per backend / quantization combo — keep `-q` and `--hf-repo` flags consistent when invoking CLIs.

### Wire protocol (client ↔ server)
WebSocket, little-endian, single-byte message type prefix. Types: `0` Handshake, `1` Audio (ogg/opus 24 kHz mono), `2` Text (utf8), `3` Control (Start/EndTurn/Pause/Restart), `4` MetaData (json), `5` Error, `6` Ping. Unknown types are dropped. Full spec in `rust/protocol.md`. All three server implementations and the web client implement this same protocol — don't fork it.

### Related-model code paths in this repo
The same codebase serves several Kyutai models beyond Moshi: STT (`configs/stt_*.json`, `rust/moshi-core/src/asr.rs`, `rust/moshi-server/src/asr.rs`, `batched_asr.rs`), TTS (`run_tts.py`, `tts.py`, `rust/moshi-core/src/tts*.rs`), and the Helium base LM (`moshi_mlx/moshi_mlx/run_helium.py`). They share the Mimi codec and the multi-stream LM architecture.

## Conventions

- Python: 120-char lines. `moshi/` enforces flake8; `moshi_mlx/` enforces ruff + pyright. Match the package you're in.
- Rust: enforced via `cargo fmt` and `cargo clippy -- -D warnings`. CI runs `check`, `clippy`, `fmt`, `test`.
- Python 3.12 is recommended (3.10+ supported, <3.15 for `moshi`). On Python 3.14, set `NO_TORCH_COMPILE=1`.
- The Rust server reads HF checkpoints via paths in its JSON config (`hf_repo`, `lm_model_file`, `mimi_model_file`, `text_tokenizer_file`); to switch models, edit the config rather than passing CLI flags.
- Per `CONTRIBUTING.md`: this is a research codebase. Bug fixes welcome; refactors generally are not. Don't restructure files speculatively.