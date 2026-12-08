"""Stage 1b (CPU): score every rollout with CaIR's RL rewards (rl/cair/reward_score.py).
Run with PYTHONPATH=<repo>/rl (see run_pipeline.sh).
Writes <run>/rollouts_scored.jsonl: one row per rollout with correct (0/1) and final answer. Incremental: rollouts
already in that file are not scored again.

Usage: python score_rollouts.py [--workers 48]
"""
import argparse
from collections import Counter
import glob
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402
from common import final_answer, read_jsonl, write_jsonl_atomic  # noqa: E402

CODE_DOMAINS = {"codeforces"}


def score_text(row, g):
    """math / SuperGPQA: the RL reward in this process (pure Python, fast)."""
    from cair.reward_score import compute_score
    return int(compute_score(g["data_source"], row["response"], g["ground_truth"], g["extra_info"]) > 0)


def score_code(row, g, per_test_timeout=5):
    """Codeforces: the code after the last ```python must pass all tests, run isolated (rl/cair/code_exec.py) with
    5 s per test. Unlike the RL reward (6 s for all tests), all tests together may take 5 s each + 20 s, at most
    10 min, so that slow but correct solutions still count as correct; memory is capped at 4 GB."""
    from cair.code_exec import extract_code, run_tests
    in_outs = g["ground_truth"] if isinstance(g["ground_truth"], dict) else json.loads(g["ground_truth"])
    budget = min(600, per_test_timeout * len(in_outs["inputs"]) + 20)
    return int(run_tests(extract_code(row["response"]), in_outs, timeout=per_test_timeout, memory_gb=4,
                         total_timeout=budget)), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--redo_domains", nargs="*", default=[], help="drop and re-score these domains")
    args = ap.parse_args()
    rd = os.path.join(config.ROOT, config.RUN_NAME)
    spath = os.path.join(rd, "rollouts_scored.jsonl")
    old = read_jsonl(spath) if os.path.exists(spath) else []
    old = [r for r in old if r["domain"] not in args.redo_domains]
    done = {(r["uid"], r["k"]) for r in old}
    pools = {r["uid"]: r for r in read_jsonl(os.path.join(rd, "pools.jsonl"))}
    gt = {u: dict(data_source=r["data_source"], ground_truth=r["ground_truth"], extra_info=r["extra_info"])
          for u, r in pools.items()}
    rows = []
    for f in sorted(glob.glob(os.path.join(rd, "out", "rollout", "*.jsonl"))):
        rows += [r for r in read_jsonl(f) if (r["uid"], r["k"]) not in done]
    print(f"{len(old)} rollouts already scored; scoring {len(rows)} rollouts of {len({r['uid'] for r in rows})} prompts", flush=True)

    results = {}
    code = [r for r in rows if r["domain"] in CODE_DOMAINS]
    text = [r for r in rows if r["domain"] not in CODE_DOMAINS]
    for r in text:
        try:
            results[(r["uid"], r["k"])] = dict(correct=score_text(r, gt[r["uid"]]))
        except Exception as e:  # noqa: BLE001
            results[(r["uid"], r["k"])] = dict(correct=0, score_error=repr(e)[:200])
    print(f"scored {len(text)} math/QA rollouts; running {len(code)} code rollouts with {args.workers} processes",
          flush=True)
    with ThreadPoolExecutor(args.workers) as ex:   # threads only wait on subprocesses
        futs = {ex.submit(score_code, r, gt[r["uid"]]): r for r in code}
        for i, f in enumerate(as_completed(futs)):
            r = futs[f]
            c, err = f.result()
            results[(r["uid"], r["k"])] = dict(correct=c, **({"score_error": err} if err else {}))
            if (i + 1) % 500 == 0:
                print(f"  code {i + 1}/{len(code)}", flush=True)

    out = list(old)
    for r in rows:
        s = results[(r["uid"], r["k"])]
        r = dict(r, correct=s["correct"], answer=final_answer(r["domain"], r["response"]))
        r.pop("score_error", None)
        if "score_error" in s:
            r["score_error"] = s["score_error"]
        out.append(r)
    write_jsonl_atomic(spath, out)
    n_err = sum("score_error" in r for r in out[len(old):])
    for d in config.DOMAINS:
        sub = [r for r in out if r["domain"] == d]
        if sub:
            print(f"{d}: {len(sub)} rollouts, correct {100 * sum(r['correct'] for r in sub) / len(sub):.1f}%, "
                  f"truncated {100 * sum(r['truncated'] for r in sub) / len(sub):.1f}%")
    errs = Counter(str(r.get("score_error"))[:40] for r in out[len(old):] if "score_error" in r)
    print(f"scorer errors/timeouts: {n_err} {dict(errs.most_common(5))}")


if __name__ == "__main__":
    main()
