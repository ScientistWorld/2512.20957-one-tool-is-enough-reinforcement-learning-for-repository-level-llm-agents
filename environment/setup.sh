#!/bin/bash
# Install Python packages into the container overlay (run by the system on the
# login node inside the container). System Python only; no virtualenv.
set -e
uv pip install --system "vllm>=0.10.2" peft accelerate safetensors huggingface_hub
python -c "import vllm, peft, transformers, torch; print('vllm', vllm.__version__, 'peft', peft.__version__, 'transformers', transformers.__version__, 'torch', torch.__version__)"
