# Evaluation

```bash
bash eval/eval.sh <model> [math] [aime2025] [codeforces] [supergpqa] [-- extra evaluate.py args]
# e.g.
bash eval/eval.sh $RL_CKPTS/math_cair_Qwen3-8B/global_step_200/actor/huggingface math aime2025
N=16 bash eval/eval.sh <model> codeforces -- --limit 50     # quick check
```

Results go to `$RL_RESULTS/eval/<run>/<dataset>/`. The scripts use the python env and paths of `rl/` (`rl/local_env.sh`);
the datasets come from `rl/scripts/prepare_data.sh`.

`eval.sh` runs `evaluate.py` on the test sets (`math`, `aime2025`, `codeforces`,
`supergpqa`) with the paper's settings: $n = 64$ samples per prompt (1024 for AIME2025), temperature 0.6, top-p 0.9,
at most 8192 new tokens in a 10240-token context for MATH and AIME2025, and 6000 new tokens in an 8192-token context
for Codeforces and SuperGPQA. It reports Pass@k for $k = 1, 2, 4, \dots, n$ with the unbiased
estimator $1 - \binom{n-c}{k} / \binom{n}{k}$ ($c$ correct samples), with standard errors over prompts.

- **Generation and scoring overlap.** One vLLM engine per GPU, fed from a shared queue in requests of 16 samples, so
  every engine stays busy until the end. Each finished request is scored on CPU at once while generation goes on;
  the run ends when the last scores are in.
- **Same prompts and rewards as training.** The prompt is the policy's chat template, tokenized without extra special
  tokens as in verl, and passed to vLLM as token ids; rewards are `rl/cair/reward_score.py`.
- **Code runs isolated.** Each Codeforces solution runs in a fresh process with its own process group, a temporary
  working directory and a memory limit (`rl/cair/code_exec.py`); everything it started is killed and its files are
  deleted afterwards. Limits as in the RL reward: 5 s per test, 6 s for all tests. This is not a security sandbox;
  run untrusted code in a container.
- **Resumable.** `generations.jsonl` gets one line per prompt once all its samples are scored (responses,
  correctness, lengths); a rerun skips those prompts. `metrics.json` has Pass@k per data source, the mean response
  length, the share of truncated responses and the load balance of the engines.
- **Reproducibility.** `--seed` fixes the sampling seeds, but vLLM's numerics depend on how requests are batched,
  so responses still drift apart after some tokens (about 100 in our test). `VLLM_BATCH_INVARIANT=1` makes them
  identical at some speed cost.
