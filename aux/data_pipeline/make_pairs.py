"""Stage 2: candidate pairs + teacher task shards (incremental).

  build: for every scored group not yet paired, form all 28 pairs, add features and keep `PAIRS_PER_GROUP` of them
         (stratified over feature cells for sft, uniform for dev/test); RESPONSE 1/2 order and the swapped-order
         copies are fixed by hash. Then write judge shards for the votes each pair still lacks
         (stage judge_<mode>; dev/test pairs always get 8 non-thinking votes, as evaluation labels).
  extra: add votes for non-thinking pairs whose votes split, up to label_k + k_extra (stage judge_extra).
Votes already produced (e.g. by the pilot) or still queued are counted, so nothing is generated twice.

Usage: python make_pairs.py --preset pilot|full build|extra
"""
import argparse
import glob
import itertools
import json
import os
import time
from collections import Counter, defaultdict

from transformers import AutoTokenizer

import config
from common import judge_user_content, normalize_verdict, parse_strict, read_jsonl, stable_hash, write_jsonl_atomic

SHARD_SEQS = 768   # sequences per judge shard (pairs x votes), same in pilot and full so speeds carry over


def ctype(a, b):
    s = a["correct"] + b["correct"]
    return {2: "both_correct", 1: "one_correct", 0: "both_wrong"}[s]


def ans_rel(a, b):
    if a["answer"] is None or b["answer"] is None:
        return "na"
    return "same" if a["answer"] == b["answer"] else "diff"


def overlap_bucket(a, b):
    wa, wb = set(a["response"].split()), set(b["response"].split())
    j = len(wa & wb) / max(1, len(wa | wb))
    return "low" if j < 0.3 else ("high" if j > 0.6 else "mid"), round(j, 3)


def pick_stratified(pairs, cap, seed):
    """Round-robin over feature cells (hash order inside a cell) until `cap` pairs are taken."""
    cells = defaultdict(list)
    for p in pairs:
        cells[(p["ctype"], p["ans_rel"], p["overlap"])].append(p)
    for v in cells.values():
        v.sort(key=lambda p: stable_hash(f"{seed}|{p['pid']}"))
    keys = sorted(cells, key=lambda k: stable_hash(f"{seed}|{k}"))
    out = []
    while len(out) < cap and any(cells[k] for k in keys):
        for k in keys:
            if cells[k] and len(out) < cap:
                out.append(cells[k].pop(0))
    return out


def write_shards(rd, stage, items, mode, k, seed, tag):
    tdir = os.path.join(rd, "tasks", stage, "todo")
    odir = os.path.join(rd, "out", stage)
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(odir, exist_ok=True)
    items = sorted(items, key=lambda x: x["pid"])      # neighbours share a task + responses -> prefix cache hits
    per = max(1, SHARD_SEQS // k)
    for s in range(0, len(items), per):
        name = f"{stage}__{tag}__k{k}s{seed}__{s // per:05d}"
        task = dict(kind="judge", name=name, model=config.TEACHER, mode=mode, k=k, seed=seed,
                    domain=items[s]["pid"].split("-")[0],   # shards are sorted by pid, so nearly single-domain
                    max_model_len=config.TEACHER_MAX_MODEL_LEN, items=items[s:s + per],
                    out=os.path.join(odir, name + ".jsonl"))
        with open(os.path.join(tdir, name + ".json"), "w") as f:
            json.dump(task, f, ensure_ascii=False)
    print(f"{stage}: {len(items)} pairs x {k} votes in {(len(items) + per - 1) // per} shards")


def votes_have(rd, stage):
    """(pid -> votes produced) + (pid -> votes queued in todo/doing) for one judge stage."""
    have, queued = Counter(), Counter()
    for f in glob.glob(os.path.join(rd, "out", stage, "*.jsonl")):
        for r in read_jsonl(f):
            have[r["pid"]] += 1
    for f in glob.glob(os.path.join(rd, "tasks", stage, "todo", "*")) + glob.glob(os.path.join(rd, "tasks", stage, "doing", "*")):
        t = json.load(open(f))
        for it in t["items"]:
            queued[it["pid"]] += t["k"]
    return have, queued


def request_votes(rd, stage, mode, pairs, target, tag):
    """Queue shards so that each pair reaches target(pair) votes in `stage`."""
    have, queued = votes_have(rd, stage)
    need = defaultdict(list)
    for p in pairs:
        n = target(p) - have[p["pid"]] - queued[p["pid"]]
        if n > 0:
            need[(n, have[p["pid"]] + queued[p["pid"]])].append(dict(pid=p["pid"], content=p["content"]))
    for (n, already), items in sorted(need.items()):
        write_shards(rd, stage, items, mode, n, seed=1000 + already, tag=tag)   # new seed -> new samples


def build(preset):
    P = config.PRESETS[preset]
    rd = os.path.join(config.ROOT, config.RUN_NAME)
    pools = {r["uid"]: r for r in read_jsonl(os.path.join(rd, "pools.jsonl"))}
    ppath = os.path.join(rd, "pairs.jsonl")
    pairs = read_jsonl(ppath) if os.path.exists(ppath) else []
    paired = {p["uid"] for p in pairs}
    groups = defaultdict(list)
    scored = {}
    for r in read_jsonl(os.path.join(rd, "rollouts_scored.jsonl")):
        scored[(r["uid"], r["k"])] = r
        if r["uid"] not in paired:
            groups[r["uid"]].append(r)
    for p in pairs:   # refresh features of existing pairs (scores can be redone, e.g. the Codeforces fix)
        a, b = scored[(p["uid"], p["i"])], scored[(p["uid"], p["j"])]
        p.update(ctype=ctype(a, b), ans_rel=ans_rel(a, b), any_truncated=a["truncated"] or b["truncated"])
    jt = AutoTokenizer.from_pretrained(config.JUDGE_TOKENIZER)

    new = []
    for uid, rs in groups.items():
        meta = pools[uid]
        if meta["pool"] == "sft":
            # a response cut off at max length is not a real answer; keep it out of training pairs
            rs = [r for r in rs if not r["truncated"]]
            if len(rs) < 2:
                continue
        rs.sort(key=lambda r: r["k"])
        cand = []
        for a, b in itertools.combinations(rs, 2):
            ob, jac = overlap_bucket(a, b)
            cand.append(dict(pid=f"{uid}:{a['k']}-{b['k']}", uid=uid, domain=meta["domain"], pool=meta["pool"],
                             snapshot=meta["snapshot"], i=a["k"], j=b["k"], ctype=ctype(a, b), ans_rel=ans_rel(a, b),
                             overlap=ob, jaccard=jac,
                             len_ratio=round(min(a["n_tokens"], b["n_tokens"]) / max(1, a["n_tokens"], b["n_tokens"]), 3),
                             any_truncated=a["truncated"] or b["truncated"]))
        if meta["pool"] in ("dev", "test"):       # natural distribution
            cand.sort(key=lambda p: stable_hash(p["pid"]))
            keep = cand[:config.PAIRS_PER_GROUP]
        else:
            cap = config.PAIRS_PER_GROUP_SFT.get(meta["domain"], config.PAIRS_PER_GROUP) if meta["pool"] == "sft" \
                else config.PAIRS_PER_GROUP
            keep = pick_stratified(cand, cap, seed=0)
        by_k = {r["k"]: r for r in rs}
        for p in keep:
            swap = stable_hash("order|" + p["pid"]) % 2 == 1          # random RESPONSE 1 / 2 order
            r1, r2 = (by_k[p["j"]], by_k[p["i"]]) if swap else (by_k[p["i"]], by_k[p["j"]])
            p["order"] = "ji" if swap else "ij"
            p["content"] = judge_user_content(meta["task"], r1["response"], r2["response"], jt)
            new.append(p)
            if stable_hash("swapcopy|" + p["pid"]) % 1000 < P["swap_frac"] * 1000:   # position-bias check
                new.append(dict(p, pid=p["pid"] + "#swap", order="ij" if swap else "ji",
                                content=judge_user_content(meta["task"], r2["response"], r1["response"], jt)))
    pairs += new
    write_jsonl_atomic(ppath, pairs)
    print(f"+{len(new)} new pairs; total", dict(Counter((p["domain"], p["pool"]) for p in pairs)))
    tag = f"{preset}{int(time.time())}"
    for mode, k in P["label_k"].items():
        target = (lambda p, k=k: max(k, 8) if (mode == "nothink" and p["pool"] in ("dev", "test")) else k)
        request_votes(rd, f"judge_{mode}", mode, pairs, target, tag)


def extra(preset):
    P = config.PRESETS[preset]
    rd = os.path.join(config.ROOT, config.RUN_NAME)
    votes = defaultdict(list)
    for stage in ("judge_nothink", "judge_extra"):
        for f in glob.glob(os.path.join(rd, "out", stage, "*.jsonl")):
            for r in read_jsonl(f):
                v = r["verdict"] if r["verdict"] != -1 else parse_strict(normalize_verdict(r["text"]))["verdict"]
                if v != -1:
                    votes[r["pid"]].append(v)
    split = {pid for pid, v in votes.items() if 0 < sum(v) < len(v) or len(v) < 2}
    cap = P["label_k"]["nothink"] + P["k_extra"]
    have_nt, _ = votes_have(rd, "judge_nothink")
    pairs = [p for p in read_jsonl(os.path.join(rd, "pairs.jsonl")) if p["pid"] in split]
    request_votes(rd, "judge_extra", "nothink", pairs, lambda p: max(0, cap - have_nt[p["pid"]]),
                  f"{preset}{int(time.time())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=list(config.PRESETS))
    ap.add_argument("cmd", choices=["build", "extra"])
    a = ap.parse_args()
    build(a.preset) if a.cmd == "build" else extra(a.preset)
