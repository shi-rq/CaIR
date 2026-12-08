# Auxiliary Judge Model

## What it does

In CaIR, a small auxiliary model compares two responses to the same prompt. It decides whether they follow the same
pattern, given the context of the task.

1. **Judge every pair.** For each prompt, the judge runs on all pairs of the policy's 8 responses.
2. **Cluster.** The `[YES]`/`[NO]` judgements are turned into groups by correlation clustering.
3. **Reward rare patterns.** A response in a small group gets a higher intrinsic reward.

The judge answers in a fixed format (`prompts/compare_template.txt`):

```
[TASK] ... [RESPONSE_1] ... [RESPONSE_2] ... [Comparison] ... [Judgement] [YES] or [NO]
```

During RL the judge runs as follows:
- the filled template is wrapped in the judge's chat template, with thinking off;
- decoding is greedy, at most 2,048 tokens;
- the verdict is `[YES]` if `[YES]` appears anywhere in the output, else `[NO]` if `[NO]` appears.

Everything here (data, training, evaluation) uses exactly that input and that parser.

The judge is obtained by distilling a large teacher into a small model:

1. Build pairs of responses from the policies CaIR trains, and let the teacher judge them.
2. Fine-tune the small model on the teacher's judgements (SFT).

## Quick start

```bash
# 1. environment (verl 0.9.1; see "Environment" below)
bash aux/setup_env.sh           # conda env "cair-aux" (python 3.12); a path as argument puts the env there
conda activate cair-aux
cp env.example.sh local_env.sh && cp aux/env.example.sh aux/local_env.sh   # optional: caches, CUDA_HOME etc.

# 2. build the judge data, train the judge and evaluate it (~13 h on 8 x H200, mostly teacher time)
bash aux/scripts/distill_qwen3.5-0.8b_from_qwen3.8-27b.sh
#    if the data files are already in aux/data/teacher_labels/Qwen3.8-27B/ (see aux/data/README.md), skip data
#    generation (~1 h):
USE_RELEASED_DATA=1 bash aux/scripts/distill_qwen3.5-0.8b_from_qwen3.8-27b.sh
```

Or step by step, with the data in `aux/data/teacher_labels/Qwen3.8-27B/` (the default `AUX_DATA`):

```bash
bash aux/scripts/run_sft.sh my_judge                      # 3 epochs on $AUX_DATA/sft_train.parquet
bash aux/scripts/eval_judge.sh aux/workdir/runs/my_judge/global_step_1125/huggingface my_judge dev
bash aux/scripts/eval_judge.sh aux/workdir/runs/my_judge/global_step_1125/huggingface my_judge test
```

The trained judge is a standard Hugging Face model folder. Use it as CaIR's auxiliary model. The full recipes copy it
to `$AUX_RUNS/Qwen3.5-0.8B-AUX` / `$AUX_RUNS/Qwen3-0.6B-AUX`.

## Recipes

| script | teacher | student | SFT |
|---|---|---|---|
| `scripts/distill_qwen3.5-0.8b_from_qwen3.8-27b.sh` | Qwen3.8-27B | Qwen3.5-0.8B | 3 epochs, lr 1e-5, batch 64, cosine, AdamW |
| `scripts/distill_qwen3-0.6b_from_qwen3-32b.sh` | Qwen3-32B | Qwen3-0.6B-Base | same as above |

Each script runs the whole recipe:
1. build the judge data with the teacher (`data_pipeline/`, about 12 h on 8 x H200 with the 27B teacher);
2. convert it (`scripts/prepare_data.sh`);
3. SFT (`scripts/run_sft.sh`; for Qwen3 students it first adapts the chat template to verl's turn-by-turn
   tokenization, `scripts/sft_chat_template.py`);
4. copy the epoch-3 checkpoint to `$AUX_RUNS/<student>-AUX` (`Qwen3.5-0.8B-AUX`, `Qwen3-0.6B-AUX`), make the
   turn-end token its end-of-sequence token so that generation stops after the verdict (`scripts/set_turn_end_eos.py`;
   needed for students trained from base models), and evaluate it on dev and test (`scripts/eval_judge.sh`).

Rebuilding the data needs extra inputs:
- the RL checkpoints of CaIR's experiments, used as policy snapshots (`AUX_POLICY_CKPTS`);
- the RL data (`rl/scripts/prepare_data.sh`, `RL_DATA`); the responses are scored with CaIR's RL rewards (`rl/cair`);
- a vLLM env for generation (`PIPE_PY`).

See `env.example.sh`.

## How the data are built

- **Responses come from the policies CaIR trains** (Qwen3-8B, Qwen2.5-Coder-7B-Instruct, Llama-3-8B-Instruct): base
  models and early/late RL checkpoints.
- **Inputs are rendered exactly as during RL**: all pairs come from groups of 8 responses to one prompt.
- **Labels are teacher majority votes**: 4–8 votes per pair, thinking off, $T = 1.0$. SFT keeps only pairs whose votes
  agree at least 75%.
- **SFT targets are teacher answers in the strict format**: exactly one verdict, inside `[Judgement]`.
- **Truncated responses are never paired.**
- **The SFT set is balanced** per domain: YES:NO 50:50, mostly pairs of correct responses, a share of hard cases
  (YES with different answers, NO with the same answer).
- **dev/test keep the natural label distribution** and come from the two halves of each domain's test split.

## Evaluation

`scripts/eval_judge.sh <checkpoint> <name> [dev|test]` runs the judge as CaIR does. It reports, per domain:

- **balanced accuracy** against the teacher's majority vote: the mean of the recall on teacher-YES pairs and on
  teacher-NO pairs; an answer without a verdict counts as wrong;
- recall on NO, Cohen's kappa, the judge's YES rate, the share of answers without a verdict, the strict-format rate.

Balanced accuracy is the main number. Most pairs are YES, so a judge that always says YES gets high plain accuracy
but gives CaIR no signal.

## Results

### Qwen3.5-0.8B-AUX

Comparison on dev / test with the majority vote of 8 judgements by Qwen3.8-27B (thinking off, temperature 1.0; pairs
with tied votes are left out). The metric is balanced accuracy (see "Evaluation"); Dev and Test are means over the
three domains. All models below answer with greedy decoding.

| Model | Dev | Test | Test MATH / Codeforces / SuperGPQA |
|---|---|---|---|
| Qwen3.5-0.8B | 37.4% | 35.9% | 20.5 / 35.0 / 52.2 |
| **Qwen3.5-0.8B-AUX** | **80.9%** | **79.2%** | 76.6 / 82.5 / 78.3 |
| Qwen3.8-27B (Teacher) | 82.4% | 82.5% | 80.2 / 87.4 / 79.9 |

### Qwen3-0.6B-AUX

Comparison on the dev / test sets of the Qwen3 recipe with the majority vote of 8 judgements by Qwen3-32B (thinking
off, temperature 1.0; pairs with tied votes are left out). Same metric as above. All models below answer with greedy
decoding.

| Model | Dev | Test | Test MATH / Codeforces / SuperGPQA |
|---|---|---|---|
| Qwen3-0.6B-Base | 36.9% | 38.4% | 27.4 / 43.9 / 43.7 |
| **Qwen3-0.6B-AUX** | **79.1%** | **75.0%** | 70.5 / 81.7 / 72.8 |
| Qwen3-32B (Teacher) | 84.9% | 84.7% | 78.8 / 88.6 / 86.8 |

### Consistency with GPT-6 Luna

Comparison on the test set with the majority vote of 8 judgements by GPT-6 Luna (pairs with tied votes are left out).
Same metric as above. GPT-6 Luna and DeepSeek-V4.1-Flash-1017 use the default settings of their APIs (GPT-6 Luna: a
ninth, separate run); all other models answer with greedy decoding.

| Model | Test | MATH | Codeforces | SuperGPQA |
|---|---|---|---|---|
| Qwen3.5-0.8B-AUX | 75.1% | 84.8% | 77.0% | 63.6% |
| Qwen3.8-27B | 75.4% | 79.1% | 79.6% | 67.5% |
| Qwen3-0.6B-AUX | 68.2% | 56.5% | 78.2% | 70.0% |
| Qwen3-32B | 73.4% | 62.6% | 81.1% | 76.4% |
| DeepSeek-V4.1-Flash-1017 | 63.7% | 63.9% | 68.1% | 59.2% |
| GPT-6 Luna | 86.8% | 86.4% | 88.2% | 86.0% |

### Consistency with DeepSeek-V4.1-Flash-1017

Comparison on the test set with the majority vote of 8 judgements by DeepSeek-V4.1-Flash-1017 (pairs with tied votes
are left out). Same metric as above. GPT-6 Luna and DeepSeek-V4.1-Flash-1017 use the default settings of their APIs
(DeepSeek-V4.1-Flash-1017: a ninth, separate run); all other models answer with greedy decoding.

| Model | Test | MATH | Codeforces | SuperGPQA |
|---|---|---|---|---|
| Qwen3.5-0.8B-AUX | 80.3% | 82.7% | 80.5% | 77.7% |
| Qwen3.8-27B | 84.1% | 85.8% | 82.6% | 83.7% |
| Qwen3-0.6B-AUX | 68.5% | 60.7% | 76.6% | 68.4% |
| Qwen3-32B | 72.2% | 67.3% | 77.5% | 71.7% |
| DeepSeek-V4.1-Flash-1017 | 84.5% | 85.2% | 79.0% | 89.2% |
| GPT-6 Luna | 78.1% | 77.1% | 82.4% | 74.9% |

## Environment

- **Python env.** `setup_env.sh` installs `verl[vllm]==0.9.1`, which pins torch 2.11, vLLM 0.24 and transformers 5.9.
  It also installs flash-linear-attention, needed by the linear-attention layers of Qwen3.5 / Qwen3.8.
- **flash-attn.** verl's SFT needs flash-attn 2, and no prebuilt wheel matches torch 2.11. Build it:
  ```bash
  FLASH_ATTN_CUDA_ARCHS=90 pip install --no-build-isolation --no-binary flash-attn flash-attn==2.8.3
  ```
  The build needs a consistent CUDA toolkit; see "Environment notes" in the top-level README.
- **Data pipeline env.** The pipeline ran its generation in a separate env with vLLM 0.34. Any vLLM that runs the
  teacher, the student and the policy models works.

## Layout

```
aux/
├── aux_judge/verdict.py       verdict readers: RL-time parser, strict format check, bare "YES"/"NO" fix
├── prompts/compare_template.txt   the judge prompt
├── data_pipeline/             builds the judge data
├── data/                      prepare_data.py (pipeline output -> SFT/eval files); README.md describes the data
│   └── teacher_labels/<teacher>/   sft_train / dev / test labelled by that teacher (not included yet)
├── eval/eval_judge.py         evaluation as CaIR runs the judge
├── scripts/                   prepare_data.sh, run_sft.sh, eval_judge.sh, the two full recipes, _env.sh, helpers
├── setup_env.sh, requirements.txt
└── env.example.sh             aux settings (copy to aux/local_env.sh)
```
