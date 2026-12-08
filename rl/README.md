# CaIR Training

RL training with CaIR's intrinsic reward, built on verl 0.9.1 (its v1 synchronous PPO trainer). verl is used as
installed; CaIR adds one stage to each training step.

## Quick start

```bash
# 1. environment (verl 0.9.1 + pulp; build flash-attn as in aux/README.md "Environment")
bash rl/setup_env.sh            # conda env "cair" (python 3.12); a path as argument puts the env there
conda activate cair
cp env.example.sh local_env.sh && cp rl/env.example.sh rl/local_env.sh   # optional: caches, CUDA_HOME, RL_JUDGE etc.

# 2. data: downloads the datasets and writes $RL_DATA/<dataset>/{train,test}.parquet
bash rl/scripts/prepare_data.sh

# 3. train (8 GPUs of one node)
bash rl/scripts/train.sh math cair          # CaIR
bash rl/scripts/train.sh math dapo          # baselines
bash rl/scripts/train.sh math grpo

# 4. evaluate a checkpoint (Pass@k)
bash eval/eval.sh $RL_CKPTS/math_cair_Qwen3-8B/global_step_200/actor/huggingface math aime2025
```

`RL_JUDGE` is the auxiliary judge, a Hugging Face model folder. By default it is `Qwen3.5-0.8B-AUX` from the
auxiliary-judge recipe (`aux/`).

## Experiments

`scripts/train.sh <domain> <method> [hydra overrides]` runs one experiment of the paper.

| domain | policy | train set | validation set | max prompt / response | steps |
|---|---|---|---|---|---|
| `math` | Qwen3-8B | DAPO-Math-17k | MATH test (5,000) | 2048 / 4096 | 200 |
| `codeforces` | Qwen2.5-Coder-7B-Instruct | Codeforces train (8,338) | Codeforces test (422) | 1536 / 3072 | 200 |
| `supergpqa` | Meta-Llama-3-8B-Instruct | SuperGPQA train (24,529) | SuperGPQA test (2,000) | 1536 / 3072 | 200 |

| method | advantage | clip ratio (low / high) | $\beta$ |
|---|---|---|---|
| `cair` | GRPO | 0.2 / 0.28 | 1.0 |
| `dapo` | GRPO | 0.2 / 0.28 | 0 |
| `grpo` | GRPO | 0.2 / 0.2 | 0 |

Shared settings: 512 prompts per step, 8 responses per prompt at temperature 1.0, mini-batch 64 prompts, AdamW with
lr 1e-6 (4 warmup steps, cosine decay), no KL term, FSDP2, vLLM rollout. Checkpoints (Hugging Face weights) are saved
every 100 steps to `$RL_CKPTS/<run>`; validation generations go to `$RL_RESULTS/<run>`.

The baselines also run the judge at every step. With $\beta = 0$ the reward is unchanged, but the intrinsic-reward metrics
(number of clusters per prompt etc.) are logged, so the diversity of the responses can be compared across methods.

Rewards (`cair/reward_score.py`) are 1 or 0: the last `\boxed{}` must match the answer (math, SuperGPQA option
letter), and the last ```` ```python ```` block must pass all test cases (Codeforces).

## Evaluation

Pass@k on the test sets: `bash eval/eval.sh <model> [dataset ...]`, see `../eval/README.md`.

## What CaIR adds to a training step

```
rollout + rule reward (verl) -> intrinsic reward (CaIR) -> old log-probs -> advantages -> actor update (verl)
```

After the rollout, the rollout engines sleep and the judge runs on the same GPUs (one vLLM engine per GPU, started for
this stage and stopped after it):

1. **Judge.** For each prompt, the judge compares pairs of its 8 responses with the template
   `cair/intrinsic_reward/compare_template.txt` (greedy, thinking off, at most 2,048 tokens, each response cut to
   8,192 tokens). A verdict is `[YES]` if `[YES]` appears in the output, else `[NO]` if `[NO]` appears, else missing.
   The comparisons are dispatched dynamically: the pairs of one prompt form one unit (they share the prefix cache),
   units wait in one queue, longest first, and the shortest units are split into single pairs. Each engine takes
   the next unit whenever fewer than 64 requests wait in it, so every engine stays at full batch while work is
   left, and the engines finish at about the same time. An engine that sends no heartbeat for 10 minutes is taken
   as hung: all engines are killed and the pairs without a verdict run again on fresh engines (at most twice).
2. **Cluster.** Correlation clustering groups the responses: an integer program (PuLP / CBC) picks the partition
   that disagrees with the fewest verdicts. Missing verdicts are ignored.
3. **Reward.** Response $p$ in cluster $C_p$ gets $r_{in} = \frac{N - \lvert C_p \rvert}{N - 1}$. Responses with $r_{ex} > 0$ get
   $r = r_{ex} \cdot (1 + \beta \cdot r_{in})$; the others keep $r_{ex}$. GRPO then computes advantages from $r$.

The judge reads text: the policy's token ids are decoded with the policy's tokenizer and re-encoded with the judge's
when the two vocabularies differ.

Code: `cair/trainer.py` (the stage above, in verl's training step), `cair/intrinsic_reward/intrinsic_reward_worker.py`
(judge, clustering, $r_{in}$), `cair/main_cair.py` (entry point).

## Settings of the intrinsic reward

Hydra overrides under `intrinsic_reward.` (`cair/config/intrinsic_reward/intrinsic_reward.yaml`):

| key | default | meaning |
|---|---|---|
| `beta` | 1.0 | intrinsic reward intensity $\beta$ |
| `cross_verify_mode` | `complete` | pairs judged per prompt: `complete` all $N(N-1)/2$ pairs (paper); `cycle` (alias `chain`) $(0,1), (1,2), \dots, (N-1,0)$; `random` each response with `num_random_pairs` others drawn at random, at most $k \cdot N$ pairs |
| `num_random_pairs` | 2 | k of the `random` mode |
| `model.path` | `$RL_JUDGE` | judge model |
| `rollout.gpu_memory_utilization` | 0.8 | vLLM memory share of each judge engine |
| `rollout.max_model_len` | 14000 (math), 12000 | judge context length |
| `gpu_ids` | all GPUs | GPUs for the judge engines |
| `enable` | true | false skips the judge (no intrinsic reward, no metrics) |
| `fail_on_error` | true | a failed judge / clustering step stops training; false gives that step 0 intrinsic reward and logs `intrinsic_reward/failed` = 1 |

Logged per step: the number and size of the clusters, the mean intrinsic reward (`intrinsic_reward/mean`, `valid_mean`), the share of verdicts the clustering overrides or lacks (`solver_error_rate`, `solver_missing_rate`), and the judge's time and load balance.

## Layout

```
rl/
├── cair/
│   ├── main_cair.py                 entry point (verl's main_ppo with the CaIR trainer)
│   ├── trainer.py                   verl's v1 sync trainer + the intrinsic-reward stage
│   ├── reward_score.py              rule rewards of the datasets
│   ├── code_exec.py                 isolated execution of Codeforces solutions
│   ├── vllm_dispatch.py             vLLM engines fed dynamically from one queue (judge and evaluation)
│   ├── intrinsic_reward/            judge calls, correlation clustering, r_in; compare_template.txt
│   └── config/                      cair_trainer.yaml = verl's ppo_trainer.yaml + intrinsic_reward block
├── data_preprocess/prepare_data.py  datasets -> verl parquet files
├── scripts/                         prepare_data.sh, train.sh, _env.sh
├── setup_env.sh, requirements.txt
└── env.example.sh                   rl settings (copy to rl/local_env.sh)
```
