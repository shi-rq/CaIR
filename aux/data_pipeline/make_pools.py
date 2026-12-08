"""Stage 0 + rollout tasks (incremental).

Pools: sft (and a 30% held-out part) from the train split, dev/test from the test split (halved by prompt hash). Each pool is a prefix of a
fixed stratified order and each prompt's snapshot is fixed by its hash, so a larger preset only ADDS prompts: prompts
already in pools.jsonl (e.g. from the pilot) are kept, and rollout tasks are written only for new prompts.
Every prompt is rendered exactly like verl's RLHFDataset and rolled out by one policy snapshot.

Usage: python make_pools.py --preset pilot|full
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

import config
from common import read_jsonl, render_chat, stable_hash, write_jsonl_atomic

SHARD_PROMPTS = 48


def jsonable(x):
    if isinstance(x, np.ndarray):
        return [jsonable(v) for v in x.tolist()]
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def stratum(domain: str, extra: dict) -> str:
    if domain == "supergpqa":
        return f"{extra.get('discipline')}|{extra.get('difficulty')}"
    if domain == "codeforces":
        r = extra.get("rating")
        return "none" if r is None or (isinstance(r, float) and np.isnan(r)) else str(int(r) // 400 * 400)
    return "all"


def stratified_order(rows: list[dict], domain: str) -> list[dict]:
    """Round-robin over strata (hash order inside each), so any prefix is spread across strata."""
    by = defaultdict(list)
    for r in rows:
        by[stratum(domain, r["extra_info"])].append(r)
    for v in by.values():
        v.sort(key=lambda r: r["h"])
    keys = sorted(by, key=lambda k: stable_hash(k))
    out, idx = [], {k: 0 for k in keys}
    while len(out) < len(rows):
        for k in keys:
            if idx[k] < len(by[k]):
                out.append(by[k][idx[k]])
                idx[k] += 1
    return out


def load_split(domain, split, path):
    df = pd.read_parquet(path, columns=["data_source", "prompt", "reward_model", "extra_info"])
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        msgs = jsonable(r.prompt)
        h = stable_hash(f"{domain}|{json.dumps(msgs, ensure_ascii=False)}")
        rows.append(dict(uid=f"{domain}-{split}-{i}", h=h, messages=msgs, data_source=r.data_source,
                         ground_truth=jsonable(r.reward_model)["ground_truth"], extra_info=jsonable(r.extra_info) or {}))
    return rows


def pool_of(split, h):
    if split == "train":
        return "sft" if (h % 1000) < config.TRAIN_SFT_SHARE * 1000 else "heldout"
    return "dev" if h % 2 == 0 else "test"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=list(config.PRESETS))
    args = ap.parse_args()
    P = config.PRESETS[args.preset]
    rd = config.run_dir(config.RUN_NAME)
    tdir = os.path.join(rd, "tasks", "rollout", "todo")
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(os.path.join(rd, "out", "rollout"), exist_ok=True)
    ppath = os.path.join(rd, "pools.jsonl")
    pools_out = read_jsonl(ppath) if os.path.exists(ppath) else []
    have = {r["uid"] for r in pools_out}
    n_tasks = 0

    for domain, D in config.DOMAINS.items():
        snaps = list(D["snapshots"])
        tok = AutoTokenizer.from_pretrained(D["snapshots"]["base"])   # RL checkpoints keep the base tokenizer
        new = []
        for split in ("train", "test"):
            wanted = {p: config.pool_size(P, p, domain) for p in P["pools"] if config.POOL_SOURCE[p] == split}
            wanted = {p: n for p, n in wanted.items() if n > 0}
            if not wanted:
                continue
            rows = load_split(domain, split, D[split])
            by_pool = defaultdict(list)
            for r in stratified_order(rows, domain):
                by_pool[pool_of(split, r["h"])].append(r)
            for pool, n in wanted.items():
                taken = 0
                for r in by_pool[pool]:
                    if taken >= n:
                        break
                    if r["uid"] in have:
                        taken += 1
                        continue
                    text = render_chat(tok, r["messages"], enable_thinking=True)
                    ids = tok(text, add_special_tokens=False)["input_ids"]
                    if len(ids) > D["max_prompt"]:
                        continue     # verl would reject it (truncation=error)
                    r.update(pool=pool, domain=domain, split=split, prompt_ids=ids,
                             snapshot=snaps[stable_hash("snap|" + r["uid"]) % len(snaps)],
                             task=tok.decode(ids, skip_special_tokens=True))   # what IntrinsicRewardWorker sees
                    new.append(r)
                    taken += 1
            del rows
        by_snap = defaultdict(list)
        for r in new:
            by_snap[r["snapshot"]].append(r)
        for snap, rs in by_snap.items():
            for s in range(0, len(rs), SHARD_PROMPTS):
                part = rs[s:s + SHARD_PROMPTS]
                name = f"{domain}__{snap}__{args.preset}__{s // SHARD_PROMPTS:04d}"
                task = dict(kind="rollout", name=name, model=D["snapshots"][snap], domain=domain, snapshot=snap,
                            n=config.ROLLOUTS_PER_PROMPT, max_tokens=D["max_response"],
                            max_model_len=D["max_prompt"] + D["max_response"],
                            items=[dict(uid=r["uid"], prompt_ids=r["prompt_ids"]) for r in part],
                            out=os.path.join(rd, "out", "rollout", name + ".jsonl"))
                with open(os.path.join(tdir, name + ".json"), "w") as f:
                    json.dump(task, f)
                n_tasks += 1
        for r in new:
            r.pop("h"), r.pop("prompt_ids")
            pools_out.append(r)
        cnt = defaultdict(int)
        for r in pools_out:
            if r["domain"] == domain:
                cnt[r["pool"]] += 1
        print(f"{domain}: +{len(new)} new prompts; now " + ", ".join(f"{p}={c}" for p, c in sorted(cnt.items())), flush=True)

    write_jsonl_atomic(ppath, pools_out)
    print(f"pools.jsonl: {len(pools_out)} prompts; {n_tasks} new rollout shards")


if __name__ == "__main__":
    main()
