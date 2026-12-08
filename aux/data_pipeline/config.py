"""Paths, models and sizes of the aux-judge data pipeline. Teacher, student and paths can be set
with environment variables (aux/env.example.sh); the defaults are the Qwen3.8-27B -> Qwen3.5-0.8B setting."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))       # aux_judge package (verdict readers shared with training)
REPO = os.path.dirname(os.path.dirname(HERE))
# RL data made by rl/scripts/prepare_data.sh (same default as rl/scripts/_env.sh)
RL_DATA = os.environ.get("RL_DATA", os.path.join(REPO, "rl", "data"))
CK = os.environ.get("AUX_POLICY_CKPTS", os.path.join(REPO, "rl", "workdir", "ckpts"))  # RL checkpoints = snapshots
ROOT = os.environ.get("AUX_PIPELINE_ROOT", os.path.join(os.path.dirname(HERE), "workdir", "pipeline"))  # large outputs
TEMPLATE = os.path.join(os.path.dirname(HERE), "prompts", "compare_template.txt")

TEACHER = os.environ.get("AUX_TEACHER", "Qwen/Qwen3.8-27B")
STUDENT = os.environ.get("AUX_STUDENT", "Qwen/Qwen3.5-0.8B")
JUDGE_TOKENIZER = STUDENT        # the judge CaIR will run; used for the worker's 8192-token response truncation
MAX_JUDGED_RESPONSE_TOKENS = 8192  # IntrinsicRewardWorker.create_comparison_prompt default

ROLLOUTS_PER_PROMPT = 8          # rollout.n in all RL scripts


def hf(step_dir: str) -> str:
    return f"{CK}/{step_dir}/actor/huggingface"


# Generation settings of the RL runs (rl/scripts/train.sh): chat template with enable_thinking=True, T=1.0,
# top_p=1.0 (verl default), max_response_length.
# Snapshots: the base model, plus early and late RL checkpoints, so the judge sees both diverse groups (early) and
# near-duplicate groups (late). The checkpoints are those written by rl/scripts/train.sh under $AUX_POLICY_CKPTS
# (default rl/workdir/ckpts); train these runs first, or keep only "base".
DOMAINS = {
    "math": dict(
        train=f"{RL_DATA}/dapo17k_boxed/train.parquet",
        test=f"{RL_DATA}/math/test.parquet",          # MATH test, 5000
        max_prompt=2048, max_response=4096,
        snapshots={
            "base": "Qwen/Qwen3-8B",
            "grpo100": hf("math_grpo_Qwen3-8B/global_step_100"),
            "grpo200": hf("math_grpo_Qwen3-8B/global_step_200"),
            "dapo200": hf("math_dapo_Qwen3-8B/global_step_200"),
            "cair200": hf("math_cair_Qwen3-8B/global_step_200"),
        },
    ),
    "codeforces": dict(
        train=f"{RL_DATA}/codeforces/train.parquet",
        test=f"{RL_DATA}/codeforces/test.parquet",     # 422
        max_prompt=1536, max_response=3072,
        snapshots={
            "base": "Qwen/Qwen2.5-Coder-7B-Instruct",
            "grpo100": hf("codeforces_grpo_Qwen2.5-Coder-7B-Instruct/global_step_100"),
            "grpo200": hf("codeforces_grpo_Qwen2.5-Coder-7B-Instruct/global_step_200"),
            "cair100": hf("codeforces_cair_Qwen2.5-Coder-7B-Instruct/global_step_100"),
            "cair200": hf("codeforces_cair_Qwen2.5-Coder-7B-Instruct/global_step_200"),
        },
    ),
    "supergpqa": dict(
        train=f"{RL_DATA}/supergpqa/train.parquet",
        test=f"{RL_DATA}/supergpqa/test.parquet",      # 2000
        max_prompt=1536, max_response=3072,
        snapshots={
            "base": "meta-llama/Meta-Llama-3-8B-Instruct",
            "grpo100": hf("supergpqa_grpo_Meta-Llama-3-8B-Instruct/global_step_100"),
            "grpo200": hf("supergpqa_grpo_Meta-Llama-3-8B-Instruct/global_step_200"),
            "dapo200": hf("supergpqa_dapo_Meta-Llama-3-8B-Instruct/global_step_200"),
            "cair200": hf("supergpqa_cair_Meta-Llama-3-8B-Instruct/global_step_200"),
        },
    ),
}

# Pools. sft comes from the train split; dev/test from the test split, which is cut in half by prompt hash.
# 30% of the train prompts (by hash) are held out of the sft pool ("heldout"). Pool membership and the policy snapshot
# of a prompt depend only on the prompt's hash, and each pool is taken as a prefix of a fixed stratified order, so the
# pilot's prompts are a subset of the full run's and everything the pilot generated is reused by the full run.
POOL_SOURCE = {"sft": "train", "heldout": "train", "dev": "test", "test": "test"}
TRAIN_SFT_SHARE = 0.7          # train prompts: 70% -> sft pool, 30% held out (by hash)
RUN_NAME = "main"              # pilot and full share one run directory

PRESETS = {
    "pilot": dict(
        pools={"sft": 96, "dev": 24, "test": 0},   # several full-size shards per GPU (speed estimate)
        label_k={"nothink": 8},
        k_extra=0,
        swap_frac=0.2,
    ),
    "full": dict(
        # prompts per domain; a dict gives per-domain sizes. Usable NO pairs are rarest in math, so math gets more
        # prompts, sized for 8,000 SFT pairs per domain.
        pools={"sft": {"math": 7000, "codeforces": 3600, "supergpqa": 3300}, "dev": 150, "test": 150},
        label_k={"nothink": 4},
        k_extra=4,                               # up to 4 more votes when the first ones split
        swap_frac=0.1,
    ),
}
PAIRS_PER_GROUP = 6
PAIRS_PER_GROUP_SFT = {"math": 10}     # sft pool, per domain (default PAIRS_PER_GROUP): more math pairs for NO


def pool_size(preset: dict, pool: str, domain: str) -> int:
    n = preset["pools"][pool]
    return n.get(domain, 0) if isinstance(n, dict) else n

# Teacher sampling. T=1.0 so the votes reflect the teacher's own distribution (majority vote = label).
TEACHER_SAMPLING = {
    "nothink": dict(enable_thinking=False, temperature=1.0, top_p=1.0, max_tokens=2048, logprobs=20),
}
TEACHER_MAX_MODEL_LEN = 28672    # longest judge prompt ~ 2k task + 2 x 4k responses + template, plus the answer

# Selection (stage 4)
SELECT = dict(
    sft_per_domain=8000,
    dev_pairs_per_domain=500,
    min_vote_agreement=0.75,      # SFT uses only pairs whose teacher votes agree at least this much
    max_label_skew=0.6,           # YES share allowed in [0.4, 0.6] if one side runs short
    correctness_shares={"both_correct": 0.5, "one_correct": 0.25, "both_wrong": 0.25},
    hard_share=0.3,               # within a label: YES with different answers / NO with the same answer
    max_pairs_per_group=4,
    max_target_tokens=1024,
)


def run_dir(run: str) -> str:
    d = os.path.join(ROOT, run)
    os.makedirs(d, exist_ok=True)
    return d
