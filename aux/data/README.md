# aux/data

Place for the judge data, one folder per teacher model:

```
aux/data/
├── prepare_data.py               pipeline output -> the three files below
└── teacher_labels/
    ├── Qwen3.8-27B/              sft_train.parquet, dev.parquet, test.parquet
    ├── Qwen3-32B/                same files, labelled by Qwen3-32B
    ├── GPT-6-Luna/               test.parquet only: the same test pairs, labelled by the majority vote of 8 GPT-6 Luna
    │                             runs with the default API settings (tied pairs left out)
    └── DeepSeek-V4.1-Flash-1017/ test.parquet only: the same, with 8 DeepSeek-V4.1-Flash-1017 runs
```

The data files are not included in this repository yet (`teacher_labels/` is git-ignored). The full recipes
(`aux/scripts/distill_*.sh`) build them with `aux/data_pipeline/` and write them to their teacher's folder. If you
already have them, put them there: `aux/scripts/run_sft.sh` and `aux/scripts/eval_judge.sh` read
`teacher_labels/Qwen3.8-27B/` by default (`AUX_DATA`), and `USE_RELEASED_DATA=1` makes the Qwen3.5 recipe skip data
generation.

Files for the teacher Qwen3.8-27B:

| file | rows (teacher Qwen3.8-27B) | used for |
|---|---|---|
| `sft_train.parquet` | 24,000 (8,000 per domain) | SFT (`aux/scripts/run_sft.sh`) |
| `dev.parquet` | 2,593 | choosing a checkpoint (`aux/scripts/eval_judge.sh`) |
| `test.parquet` | 2,575 | final evaluation only |

Domains: math (prompts from DAPO-Math-17k, dev/test from MATH test), Codeforces, SuperGPQA.
The files are written by `prepare_data.py` (via `aux/scripts/prepare_data.sh`).

## Columns

`sft_train.parquet` (verl multi-turn SFT format):
- `messages = [{"role": "user", ...}, {"role": "assistant", ...}]`.
  - user: `aux/prompts/compare_template.txt` filled with the task and two responses (each response cut to 8,192
    tokens), exactly what CaIR sends to the judge.
  - assistant: a teacher answer whose verdict equals the teacher's majority vote. It has the five sections in order
    and exactly one verdict marker, inside `[Judgement]`.
- `enable_thinking = False`.
- `label`: 1 YES / 0 NO.
- Metadata:
  - `domain`, `pid` / `uid` (pair / prompt id);
  - `snapshot`: the policy that wrote the responses;
  - `ctype`: both_correct / one_correct / both_wrong;
  - `ans_rel`: same / diff final answer.

`dev.parquet`, `test.parquet`:
- `prompt = [{"role": "user", ...}]`, the same user message.
- `data_source = "aux_judge/<domain>"`.
- `reward_model.ground_truth`: the teacher majority vote over 8 votes (`"1"` YES, `"0"` NO). Pairs with tied votes are
  left out.
- `extra_info`: `p_yes` (the teacher's YES vote share) and the same metadata.
- The label distribution is natural: teacher YES is about 88% for math, 68% for Codeforces and 60% for SuperGPQA.

See "How the data are built" in `aux/README.md` for how the pairs and labels were made.
