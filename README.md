# CaIR: Context-Aware Intrinsic Reward for LLM Exploration

[AAAI 2027] Official repository for the paper "Context-Aware Intrinsic Reward for LLM Exploration".

![Overview of CaIR](intro.png)

CaIR encourages diverse exploration in RL for LLMs. This is done by applying intrinsic rewards to responses from rare pattern groups. Pattern groups are formed by: (1) using an auxiliary LLM to propose rubrics to judge whether two responses follow the same pattern based on the task context, and then comparing each pair of responses; (2) clustering responses into groups based on these judgements, through correlation clustering. The intrinsic reward is then computed as a function of the size of the pattern group, rewarding rare patterns.

## 🔧 Environment & Data
One conda environment (verl 0.9.1 with vLLM, plus PuLP) is used for training and evaluation. flash-attn has no
prebuilt wheel for its torch version, so it is built from source. The data script downloads the datasets and converts
them to the parquet files verl reads.
```bash
bash rl/setup_env.sh && conda activate cair    # create the environment "cair" and install the dependencies
FLASH_ATTN_CUDA_ARCHS=90 pip install --no-build-isolation --no-binary flash-attn flash-attn==2.8.3   # build flash-attn (90 = H100/H200; use your GPUs' arch)
bash rl/scripts/prepare_data.sh    # DAPO-Math-17k, MATH, AIME2025, Codeforces, SuperGPQA -> rl/data/
```

## 📦 Models

All our models are available on HuggingFace at [this collection](https://huggingface.co/collections/shi-rq/cair), including:

The auxiliary judge models:

- `Qwen3.5-0.8B-AUX`: a more powerful auxiliary model we trained! It is distilled from `Qwen3.8-27B` using the same aux pipeline. This auxiliary model is more consistent with the judgements of `DeepSeek-V4.1-Flash-1017` and `GPT-6 Luna`, see results [here](aux/README.md#results).
- `Qwen3-0.6B-AUX`: the original auxiliary model distilled from `Qwen3-32B`.

Models trained with CaIR:

- `CaIR_Math_Qwen3-8B` (using `Qwen3.5-0.8B-AUX` as judge, with better performance than reported in the paper)
- `CaIR_Codeforces_Qwen2.5-Coder-7B-Instruct`
- `CaIR_SuperGPQA_Llama-3-8B-Instruct`

## 🏋️ Training
`rl/scripts/train.sh <domain> <method>` runs one experiment of the paper on the 8 GPUs of one node (methods: `cair`,
`dapo`, `grpo`). Checkpoints go to `rl/workdir/ckpts/<domain>_<method>_<model>/`. The auxiliary judge is read from
`RL_JUDGE`, by default `aux/workdir/runs/Qwen3.5-0.8B-AUX`; download our judge there first.
```bash
hf download shi-rq/Qwen3.5-0.8B-AUX --local-dir aux/workdir/runs/Qwen3.5-0.8B-AUX   # the auxiliary judge
bash rl/scripts/train.sh math cair          # Qwen3-8B on DAPO-Math-17k
bash rl/scripts/train.sh codeforces cair    # Qwen2.5-Coder-7B-Instruct on Codeforces
bash rl/scripts/train.sh supergpqa cair     # Meta-Llama-3-8B-Instruct on SuperGPQA
```
To train the auxiliary judge yourself, see [aux/README.md](aux/README.md).

## 📊 Evaluation
`eval/eval.sh <model> [dataset ...]` computes Pass@k on the test sets with the paper's sampling settings. `<model>` is
a Hugging Face model folder: a downloaded model or the `huggingface` folder of a training checkpoint. Results go to
`rl/workdir/results/eval/<run>/<dataset>/metrics.json`.
```bash
hf download shi-rq/CaIR_Math_Qwen3-8B --local-dir workdir/models/CaIR_Math_Qwen3-8B
bash eval/eval.sh workdir/models/CaIR_Math_Qwen3-8B math aime2025                                     # a downloaded model
bash eval/eval.sh rl/workdir/ckpts/math_cair_Qwen3-8B/global_step_200/actor/huggingface math aime2025   # a trained checkpoint
```

## 📝 Layout
```
CaIR/
├── rl/                    RL training with CaIR (verl 0.9.1)
│   ├── cair/              trainer, intrinsic reward, rule rewards, vLLM dispatch
│   ├── data_preprocess/   dataset download and conversion
│   └── scripts/           prepare_data.sh, train.sh
├── aux/                   the auxiliary judge: data pipeline, SFT, evaluation
├── eval/                  Pass@k evaluation
└── env.example.sh         optional machine settings (copy to local_env.sh)
```

Core files:
- `rl/cair/intrinsic_reward/intrinsic_reward_worker.py`: computes the intrinsic reward. The judge compares every pair
  of a prompt's responses, correlation clustering groups the responses, and each response gets
  $r_{in} = \frac{N - \lvert C_p \rvert}{N - 1}$.
- `rl/cair/trainer.py`: subclasses verl's synchronous PPO trainer and adds the intrinsic-reward stage after the
  rollout; the reward of a correct response becomes $r = r_{ex} \cdot (1 + \beta \cdot r_{in})$.
- `rl/cair/vllm_dispatch.py`: the switch between stages. After the rollout the policy's rollout engines sleep; this
  file starts one judge vLLM engine per GPU, dispatches the comparisons dynamically, and stops the engines when the
  stage ends. The evaluation uses it too.
- `aux/data_pipeline/run_pipeline.sh`: builds the judge data: policy responses, response pairs, teacher votes, then
  the balanced SFT set and the dev / test sets.
- `aux/scripts/run_sft.sh`: SFT of the judge on the teacher's judgements, with verl's SFT trainer.
- `eval/evaluate.py`: Pass@k evaluation, with generation and scoring overlapped.