# Settings of CaIR's RL training (rl/). Copy to rl/local_env.sh (git-ignored) and edit.
# Every rl script sources <repo>/local_env.sh first, then this file (rl/scripts/_env.sh).

# python of the env made by rl/setup_env.sh (verl 0.9.1 + pulp); default: python of the active env
# export RL_PY=/path/to/env/bin/python

# auxiliary judge: a Hugging Face model folder (default: the output of aux/scripts/distill_qwen3.5-0.8b_from_qwen3.8-27b.sh)
# export RL_JUDGE=/path/to/Qwen3.5-0.8B-AUX

# --- data and outputs (defaults under rl/) ---
# export RL_DATA=/big/disk/cair/data          # prepared datasets (~1 GB)
# export RL_CKPTS=/big/disk/cair/ckpts        # ~16 GB per saved 8B checkpoint (Hugging Face weights only)
# export RL_RESULTS=/big/disk/cair/results    # validation generations
