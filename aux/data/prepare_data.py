"""Convert the judge data (sft / dev / test parquet files from the data pipeline) into the formats used here.

Input  (--src): sft.parquet, dev.parquet, test.parquet. Each row has
        prompt   = [{"role": "user", "content": <filled compare_template.txt>}]
        response = teacher answer (sft only), label = teacher majority vote (1 YES / 0 NO / -1 tie),
        p_yes = teacher YES vote share, plus metadata (pid, domain, snapshot, ctype, ...).
Output (--dst):
  sft_train.parquet  verl SFT (verl.trainer.sft_trainer, multi-turn format):
                     messages = [user, assistant], enable_thinking = False
  dev.parquet        prompt, data_source, reward_model.ground_truth, extra_info (verl RL layout); teacher ties dropped;
                     checkpoint selection (eval/eval_judge.py)
  test.parquet       same layout; final evaluation only

data_source is "aux_judge/<domain>".
Thinking stays off everywhere (enable_thinking=False), as in IntrinsicRewardWorker at RL time.

Usage: python aux/data/prepare_data.py --src <pipeline final dir> --dst <verl data dir>
"""
import argparse
import os

import pandas as pd

META = ["pid", "uid", "domain", "snapshot", "ctype", "ans_rel", "any_truncated"]


def user_message(prompt):
    msgs = list(prompt)
    assert len(msgs) == 1 and msgs[0]["role"] == "user", msgs
    return {"role": "user", "content": msgs[0]["content"]}


def to_sft(df):
    rows = []
    for r in df.itertuples(index=False):
        rows.append(dict(messages=[user_message(r.prompt), {"role": "assistant", "content": r.response}],
                         enable_thinking=False, label=int(r.label), **{k: getattr(r, k) for k in META}))
    return pd.DataFrame(rows)


def to_rl(df, split, drop_ties):
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        label = int(r.label)
        if drop_ties and label not in (0, 1):
            continue
        rows.append(dict(
            data_source=f"aux_judge/{r.domain}",
            prompt=[user_message(r.prompt)],
            ability="pairwise_judgement",
            reward_model={"style": "rule", "ground_truth": str(label)},
            extra_info={"split": split, "index": i, "p_yes": float(r.p_yes), **{k: getattr(r, k) for k in META}},
        ))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="directory with sft/dev/test.parquet from the data pipeline")
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()
    os.makedirs(args.dst, exist_ok=True)
    out = {
        "sft_train": to_sft(pd.read_parquet(os.path.join(args.src, "sft.parquet"))),
        "dev": to_rl(pd.read_parquet(os.path.join(args.src, "dev.parquet")), "dev", drop_ties=True),
        "test": to_rl(pd.read_parquet(os.path.join(args.src, "test.parquet")), "test", drop_ties=True),
    }
    for name, df in out.items():
        df.to_parquet(os.path.join(args.dst, f"{name}.parquet"))
        by = df["domain"] if "domain" in df else df["extra_info"].map(lambda e: e["domain"])
        print(f"{name}: {len(df)} rows ({', '.join(f'{k} {v}' for k, v in sorted(by.value_counts().items()))})")


if __name__ == "__main__":
    main()
