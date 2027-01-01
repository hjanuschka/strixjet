![StrixJet — gfx1151 Wave32 UMA Inference Engine](assets/strixjet-hero.jpg)

# StrixJet

**A standalone HIP + Rust LLM inference engine built specifically for AMD Strix Halo (`gfx1151`, Radeon 8060S, 128 GB unified LPDDR5X).**

StrixJet loads standard **GGUF** (single or multi-shard) and **HuggingFace SafeTensors** checkpoints directly, serves an OpenAI-compatible HTTP API with SSE streaming, prompt caching, and constrained JSON Schema decoding (`llguidance`), and requires **zero Python at runtime**.

- Project page: [www.januschka.com/strixjet](https://www.januschka.com/strixjet/)
- Target hardware: AMD Ryzen AI Max+ 395 / Strix Halo (`gfx1151`, 40 RDNA 3.5 CUs, Wave32, 240 GB/s unified memory)

---

## Why This Exists

Strix Halo gives you up to 128 GB of unified GPU-accessible memory, which is enough to hold large MoE and dense models with 512K+ context windows — but token generation is strictly bound by the **240 GB/s LPDDR5X bus**, not compute.

StrixJet is engineered around that single constraint:

1. **Wave32-native HIP kernels (`csrc/kernels.hip`)** — direct-lane 4-bit GEMV, Split-K decode for narrow projections, FP16 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_f16`) for prefill and grouped MoE, zero-spill 16-VGPR `float4` Gated DeltaNet recurrence, and HIP Graphs for decode & verification (`T=1..9`).
2. **Dynamic first-launch 4-bit GPU JIT quantization (`SJ4`)** — transparent on-the-fly packing from GGUF or SafeTensors into a cached `.strix` (`SJX1`) file for fast (~2s) subsequent loads.
3. **Zero-Python Rust HTTP runtime (`server/`)** — `axum` + `tokio`, HuggingFace `tokenizers`, `minijinja` chat templates, `llguidance` structured outputs, built-in MTP / prompt-lookup speculative decoding, and unified-memory prefix state caching.

---

## Dynamic 4-Bit JIT Quantization (How It Works & Tradeoffs)

StrixJet is deliberately transparent about what happens on first launch:

When you point StrixJet at a **BF16 / F16 SafeTensors** directory or a **GGUF** file (`Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q4_0`, `IQ4_NL`, `IQ4_XS`, `F16`, `BF16`), the GPU JIT packer dequantizes linear and MoE weight matrices into `128×128` tiles, applies a **2D Walsh-Hadamard rotation (`FWHT128`)** to spread outlier energy evenly across channels, and packs them into StrixJet's **4-bit `SJ4` Wave32 layout** (stored as a cached `.strix` file under `~/.cache/strixjet`).

**Not everything is quantized to 4-bit.** Sensitivity-critical layers stay in higher precision automatically:

| Component | Stored Precision | Reason |
| --- | --- | --- |
| Linear projections & routed/shared MoE experts | `SJ4` (4-bit + 2D FWHT128) | Bandwidth-dominant; ~2× smaller than Q8_0 on the 240 GB/s bus |
| Token embeddings (`embed_tokens`) | `BF16` | Lookup-only; zero bandwidth penalty during decode |
| All RMSNorm / QK-Norm / HC-Norm / DeltaNet-Norm weights | `BF16` / `FP32` | Tiny footprint; sensitive to rounding |
| MoE router gates & shared-expert gates | `FP32` | Small tensors; routing accuracy directly impacts quality |
| Hyper-Connection inject weights & QSA sparse indexer | `BF16` | Small tensors; sensitive to quantization noise |
| MTP `eh_proj` (`blk.40.nextn.eh_proj`) | `BF16` | Right half contains an identity residual diagonal (`H·I·H = I`), which is an eigenmatrix of 2D FWHT128 |
| PLE N-gram embedding tables (e.g. 21.8 GB shard) | Native GGUF `Q8_0` mmap (optional `Q4_0` cache via `STRIXJET_PLE_Q4`) | Zero-copy `mmap` directly from the GGUF shard on 128 GB systems; optional 4-bit `SJPL1` cache (`21.8 GB → 10.7 GB`, auto-enabled below 96 GB RAM or via `STRIXJET_PLE_Q4=1`) |

**The honest tradeoff:**
- **First-launch cost**: Packing a 35B MoE model (`Q8_0` → `.strix`) takes ~76 seconds once on GPU; every subsequent start reloads the cached `.strix` in ~2 seconds.
- **Quality vs. speed**: Dynamic 4-bit Hadamard quantization trades a small amount of perplexity (~0.5–1% relative to native `Q8_0`) for roughly **2× lower memory traffic per token** and half the GPU memory footprint (~18 GB vs. ~36 GB for Qwen4-35B-A3B). If you require exact unquantized `Q8_0` / `BF16` weights on every linear layer, use a native Q8/BF16 backend instead.

---

## Supported Architectures & Formats

StrixJet is model-agnostic across standard GGUF and SafeTensors transformer variants:

| Architecture Family | Input Formats | Features Supported |
| --- | --- | --- |
| **Dense GQA** (`Llama`, `Qwen2`, `Qwen3`, `Seed-Coder`) | GGUF, SafeTensors | NeoX & interleaved RoPE, QKV bias, QK-Norm, tied/untied LM head |
| **Sliding-Window + Gated Attention** (`Muse-Glimmer`) | GGUF, SafeTensors | Per-layer sliding window, attention output gate, post-norms, logit softcapping |
| **Hybrid Gated DeltaNet** (`Qwen3.5`) | GGUF, SafeTensors | Recurrent DeltaNet + Full GQA mix, fused Conv1d+SiLU, `silu` / `sigmoid` output gates |
| **Hybrid MoE + HC + QSA + PLE + MTP** (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`) | Multi-shard GGUF, SafeTensors | 4-stream Hyper-Connections, 256-expert Sparse MoE + shared expert, QSA sparse attention indexer, zero-copy mmap PLE N-gram tables, built-in MTP speculative decoding with instant recurrent rollback |

---

## Measured Benchmarks (AMD Strix Halo, `gfx1151`, 128 GB UMA)

All measurements taken end-to-end through the Rust HTTP server (`/v1/chat/completions`, `temperature=0.0`, deterministic greedy verification).

### Qwen4-35B-A3B (`unsloth/Qwen4-35B-A3B-GGUF` `Q8_0`, 524,288 ctx, built-in MTP)

| Workload | Result | Notes |
| --- | --- | --- |
| Code generation (`python_btree`, 512 tok, greedy `temp=0.0`) | **117.5 – 121.3 tok/s** (`4.22s`) | Built-in `blk.40` MTP, HIP Graphs, byte-identical (`cold == cached`), Docker & bare-metal parity |
| Code generation (`python_btree`, 512 tok, sampled `temp=1.0`) | **106 – 119 tok/s** | Exact lossless speculative rejection sampling (`seed` deterministic) |
| Creative long-form poetry (768 tok, sampled `temp=1.0`) | **86 – 91 tok/s** | Default `top_p=0.95`, `top_k=20` with lossless speculative sampling (`92–101 tok/s` at `temp=0.7`) |
| Plain single-token decode (`T=1`, no speculation) | **77.5 tok/s** (`12.91 ms`) | Fused HC+inject+FWHT + Split-K HC combine + BF16 parallel router + fused MoE + DeltaNet |
| 3,006-token prefill (cold / warm prefix cache) | **3.22s** cold / **0.31s** warm | Wave32 WMMA prefill + snapshot restore |
| First-launch GPU JIT pack (`56 GiB` GGUF → `18 GiB` `.strix`) | **41 – 76s** | One-time pack with streaming `POSIX_FADV_DONTNEED`; cached reload **~2–8s** |
| Structured JSON Schema (`llguidance`) | **Pass** (`1.99s`) | Strict schema-constrained sampling |

### Other Verified Models

| Model | Source Format | Context | Measured Decode |
| --- | --- | --- | --- |
| `ByteDance-Seed/Seed-Coder-8B-Instruct` | BF16 SafeTensors | 32,768 | **104.5 tok/s** |
| `Muse-Glimmer-1.5-30B` | GGUF | 32,768 | Verified end-to-end |
| `T-Decision-1-4B` (Qwen3.5 Hybrid DeltaNet) | BF16 SafeTensors | 32,768 | Verified end-to-end |

---

## Quickstart

### Build Locally (ROCm + Rust)

Requirements: ROCm (`hipcc` with `--offload-arch=gfx1151`) and a Rust toolchain (`cargo`).

```bash
git clone https://github.com/hjanuschka/strixjet.git
cd strixjet
make build
```

Run against any GGUF file (or first shard of a split GGUF) or HuggingFace SafeTensors directory:

```bash
STRIXJET_LIB_PATH=./csrc/libstrixjet_engine.so \
STRIXJET_CHECKPOINT=/path/to/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
STRIXJET_CTX=524288 \
STRIXJET_API_PORT=8731 \
./server/target/release/strixjet-server
```

### Run via Docker

```bash
docker build -t strixjet:latest .

docker run --rm --name strixjet \
  --device /dev/kfd --device /dev/dri \
  --group-add video --group-add render \
  --security-opt seccomp=unconfined --ipc=host \
  -p 8731:8731 \
  -v /path/to/models:/models:ro \
  -v ~/.cache/strixjet:/cache \
  -e STRIXJET_CACHE_DIR=/cache \
  -e STRIXJET_CTX=524288 \
  strixjet:latest
```

### Query the API

```bash
curl http://127.0.0.1:8731/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Write a minimal B-Tree in Python."}],
    "temperature": 0.0,
    "max_tokens": 256
  }'
```

---

## Configuration Reference

| Environment Variable | Default | Description |
| --- | --- | --- |
| `STRIXJET_CHECKPOINT` | `/models` | Path to `.gguf`, `.strix`, or directory containing GGUF / SafeTensors weights |
| `STRIXJET_MODEL_ID` | `qwen4-35b-a3b` | Model name returned by `/v1/models` and responses |
| `STRIXJET_CTX` | `524288` | Maximum context length (KV cache positions) |
| `STRIXJET_API_PORT` | `8731` | HTTP listen port |
| `STRIXJET_CACHE_DIR` | `~/.cache/strixjet` | Directory for cached `.strix` JIT-packed weights and exported tokenizers |
| `STRIXJET_MTP` | `true` | Enable built-in MTP speculative decoding when present in the model |
| `STRIXJET_MTP_K` / `STRIXJET_MTP_MAX_K` | `3` / `8` | Target and maximum speculative draft depth |
| `STRIXJET_MTP_VDRAFT` | `65536` | Initial draft vocabulary slice (auto-widens to full vocab when needed) |
| `STRIXJET_PLD` | `5,6` | Prompt-lookup speculative decoding (`ngram,chain`; `0` to disable) |
| `STRIXJET_PROMPT_CACHE_MB` | `4096` | RAM budget for prefix KV/recurrent state snapshots |
| `STRIXJET_PLE_PRELOAD` | `1` | Background sequential pre-fault of mmap'd PLE N-gram tables into page cache |
| `STRIXJET_PLE_Q4` | *(auto)* | Compress large `Q8_0` PLE tables to cached 4-bit `SJPL1` (`21.8 GB → 10.7 GB`); auto-enabled below 96 GB RAM, set `1` or `0` to force |
| `STRIXJET_GRAMMAR` | `true` | Enable `llguidance` JSON Schema / grammar-constrained decoding |
| `STRIXJET_API_KEY` | *(none)* | Optional Bearer token authentication |

---

## Architecture Layout

```text
csrc/
  strix_format.hpp        SJX1 (.strix) mmap container format + JSON header
  gguf_reader.hpp         Multi-shard GGUF reader, tokenizer exporter, mmap PLE reader
  safetensors_reader.hpp  HuggingFace SafeTensors + config.json reader
  kernels.hip             gfx1151 Wave32 HIP kernels (SJ4 GEMV/Split-K/WMMA, DeltaNet, MoE, QSA, HC, PLE, MTP)
  engine.hip              GPU JIT packer, runtime engine, HIP Graphs, state snapshots, C ABI
server/
  src/                    Rust HTTP server (axum, tokenizers, minijinja, llguidance, prompt cache)
Dockerfile                Multi-stage ROCm + Rust build (zero-Python runtime image)
```

---

## License

MIT — see [LICENSE](LICENSE).
