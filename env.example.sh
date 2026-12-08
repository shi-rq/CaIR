# Repo-wide settings. Copy to local_env.sh (git-ignored) and edit; every script sources it.
# Component settings live next to the component (e.g. aux/env.example.sh).

# Hugging Face cache (models are large; use a big local disk)
# export HF_HOME=/path/to/hf_cache

# JIT / compile caches: keep them off a small home quota
# C=/path/to/cache
# export TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor VLLM_CACHE_ROOT=$C/vllm XDG_CACHE_HOME=$C/xdg
# export TILELANG_CACHE_DIR=$C/tilelang RAY_TMPDIR=$C/ray

# Some slurm setups export ROCR_VISIBLE_DEVICES next to CUDA_VISIBLE_DEVICES; verl then refuses to start.
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES

# CUDA toolkit used for JIT-compiled kernels (flash-attn build, Triton/TileLang kernels of linear-attention models).
# It must be one consistent version; see README.md "Environment notes".
# export CUDA_HOME=/path/to/cuda-13.0
# export PATH=$CUDA_HOME/bin:$PATH CPATH=$CUDA_HOME/include/cccl:${CPATH:-}

# Experiment tracking (optional): verl logs to SwanLab when SWANLAB_API_KEY is set
# export SWANLAB_API_KEY=$(cat /path/to/key_file) SWANLAB_MODE=online SWANLAB_LOG_DIR=/path/to/swanlab
