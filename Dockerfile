# StrixJet — Native Rust + HIP LLM Inference Engine for AMD Strix Halo (gfx1151)
# 3-stage build: custom gfx1151 HIP kernels + native Rust Axum/Tokio/llguidance server -> minimal zero-Python runtime.

FROM archlinux:base AS hip-builder

RUN pacman -Syu --noconfirm --needed \
        hip-runtime-amd \
        rocm-llvm \
        rocm-device-libs \
        gcc \
        make \
    && pacman -Scc --noconfirm

WORKDIR /build
COPY csrc ./csrc

ARG GPU_ARCH=gfx1151
RUN /opt/rocm/bin/hipcc -O3 --offload-arch=${GPU_ARCH} -shared -fPIC \
        csrc/engine.hip \
        -o /build/libstrixjet_engine.so

FROM archlinux:base AS rust-builder

RUN pacman -Syu --noconfirm --needed \
        rust \
        cargo \
        gcc \
        pkgconf \
    && pacman -Scc --noconfirm

WORKDIR /build/server
COPY server/Cargo.toml server/Cargo.lock ./
COPY server/src ./src

RUN cargo build --release && cp target/release/strixjet-server /build/strixjet-server

FROM archlinux:base AS runtime

RUN pacman -Syu --noconfirm --needed \
        hip-runtime-amd \
    && pacman -Scc --noconfirm

WORKDIR /app
COPY --from=hip-builder /build/libstrixjet_engine.so /app/libstrixjet_engine.so
COPY --from=rust-builder /build/strixjet-server /app/strixjet-server

ENV STRIXJET_API_PORT=8731 \
    STRIXJET_MODEL_ID=qwen4-35b-a3b \
    STRIXJET_LIB_PATH=/app/libstrixjet_engine.so \
    STRIXJET_CTX=524288 \
    STRIXJET_KV_POOL_POSITIONS=524288 \
    STRIXJET_PROMPT_CACHE=1 \
    STRIXJET_PROMPT_CACHE_MB=4096 \
    STRIXJET_MTP=1 \
    STRIXJET_MTP_K=3 \
    STRIXJET_MTP_MIN_K=1 \
    STRIXJET_MTP_MAX_K=8 \
    STRIXJET_MTP_MIN_MARGIN=1.6 \
    STRIXJET_MTP_VDRAFT=248320 \
    STRIXJET_PLD=5,6 \
    HIP_FORCE_DEV_KERNARG=1 \
    LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib/llvm/lib:/app

EXPOSE 8731

ENTRYPOINT ["/app/strixjet-server", "serve"]
