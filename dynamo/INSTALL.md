# Installation

## Prebuilt Wheel Install (Recommended: Dynamo 1.7.0 + vLLM 0.34.0 / SGLang 0.5.20)

In a **Python 3.12** Linux environment where `verl >= 0.10.0` and **vLLM 0.34.0** (or **SGLang 0.5.20**) are already installed, install `ai-dynamo` and `ai-dynamo-runtime` **1.7.0** **without** the `[vllm]` or `[sglang]` extra so engine versions are not downgraded:

### vLLM 0.34.0 Environment

```bash
uv pip install --prerelease=allow --python "$(command -v python3)" \
    ai-dynamo==1.7.0 ai-dynamo-runtime==1.7.0 "nixl[cu13]==1.5.0" blake3
python3 -c 'import dynamo._core, vllm; print(dynamo._core.__file__, vllm.__version__)'
```

### SGLang 0.5.20 Environment

```bash
uv pip install --python "$(command -v python3)" \
    --no-deps ai-dynamo==1.7.0 ai-dynamo-runtime==1.7.0
uv pip install --python "$(command -v python3)" \
    "nixl[cu13]==1.5.0" "cupy-cuda13x>=13.6.0" "blake3>=1.0.0,<2.0.0" \
    "aiohttp<4.0,>=3.11.0" "msgspec>=0.19.0" "prometheus-client<1.0,>=0.23.1" \
    "kubernetes<33.0.0,>=32.0.1" "redis<9.0.0,>=6.2.0" "zstandard<1.0,>=0.23.0" \
    "aisim==0.14.0b1"
python3 -c 'import dynamo.sglang.sidecar, sglang; print(sglang.__version__)'
```

Ensure `etcd` and `nats-server` binaries are available on `PATH`. For SGLang jobs, unset `PYTORCH_CUDA_ALLOC_CONF` and `PYTORCH_ALLOC_CONF` so `torch_memory_saver` can release and restore GPU memory during colocate training.

## Source Build (Optional)

To build `ai-dynamo` from a custom Rust checkout instead of PyPI wheels:

```bash
python3 -m pip install uv 'maturin[patchelf]'
export DYNAMO_SRC=/path/to/dynamo
cd "$DYNAMO_SRC" && git checkout v1.7.0
python3 -m uv build --wheel
cd "$DYNAMO_SRC/lib/bindings/python"
python3 -m maturin build --release --locked --features kv-indexer --out "$DYNAMO_SRC/dist"
python3 -m uv pip install --python "$(command -v python3)" --no-deps --force-reinstall "$DYNAMO_SRC"/dist/ai_dynamo*.whl
```
