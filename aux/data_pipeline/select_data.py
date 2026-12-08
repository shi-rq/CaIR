"""Stage 4 + 5: aggregate teacher votes, select the balanced SFT set and the DEV / TEST sets, write parquet files and a report.

Outputs in <run>/final/:
  sft.parquet  prompt=[{role:user, content}], response=teacher text (verdict = vote majority, strict format)
  dev.parquet  prompt, p_yes, label, votes, meta   (test-split half A, natural distribution, checkpoint selection)
  test.parquet same as dev                         (test-split half B, final evaluation only)
  report.md    balance tables and teacher-quality statistics
Usage: python select_data.py --preset pilot|full
"""
import argparse
import os
from collections import Counter, defaultdict

import pandas as pd

import config
from common import normalize_verdict, parse_strict, read_jsonl, stable_hash

S = config.SELECT


def load_votes(rd):
    by = defaultdict(lambda: defaultdict(list))   # pid -> mode -> rows
    for stage in sorted(os.listdir(os.path.join(rd, "out"))):
        if not stage.startswith("judge_"):
            continue
        for f in sorted(os.listdir(os.path.join(rd, "out", stage))):
            for r in read_jsonl(os.path.join(rd, "out", stage, f)):
                t = normalize_verdict(r["text"])
                r["bare"] = t != r["text"]
                if r["bare"]:       # "[Judgement]\nYES" -> "[Judgement]\n[YES]"; counts as a vote and as a target
                    r.update(text=t, **parse_strict(t))
                by[r["pid"]][r["mode"]].append(r)
    return by


def vote_stats(rows):
    v = [r["verdict"] for r in rows if r["verdict"] != -1]
    m, y = len(v), sum(v)
    if m == 0:
        return dict(m=0, y=0, p_yes=None, label=None, agree=None, pair_agree=None)
    pair_agree = (y * (y - 1) + (m - y) * (m - y - 1)) / (m * (m - 1)) if m > 1 else None
    return dict(m=m, y=y, p_yes=y / m, label=int(y * 2 > m) if y * 2 != m else None, agree=max(y, m - y) / m,
                pair_agree=pair_agree)


def is_hard(p, label):
    return (label == 1 and p["ans_rel"] == "diff") or (label == 0 and p["ans_rel"] == "same")


def allocate(items, n, levels, used, cap):
    """Hierarchical quota sampling. levels: [(key_fn, shares dict or None=equal)]. Leftover quota of a short cell
    goes to cells that still have items. `used` counts pairs taken per group (uid), at most `cap`."""
    if n <= 0 or not items:
        return []
    if not levels:
        out = []
        for p in sorted(items, key=lambda p: stable_hash(p["pid"])):
            if len(out) >= n:
                break
            if used[p["uid"]] < cap:
                used[p["uid"]] += 1
                out.append(p)
        return out
    key, shares = levels[0]
    cells = defaultdict(list)
    for p in items:
        cells[key(p)].append(p)
    ks = sorted(cells)
    w = {k: (shares.get(k, 0.0) if shares else 1.0) for k in ks}
    if sum(w.values()) == 0:
        w = {k: 1.0 for k in ks}
    target, remaining, active = {k: 0 for k in ks}, n, [k for k in ks if w[k] > 0]
    while remaining > 0 and active:   # water-filling against availability
        tot = sum(w[k] for k in active)
        give = {k: max(1, int(round(remaining * w[k] / tot))) for k in active}
        for k in active:
            g = min(give[k], len(cells[k]) - target[k], remaining)
            target[k] += g
            remaining -= g
        active = [k for k in active if target[k] < len(cells[k])]
    out = []
    for k in ks:
        out += allocate(cells[k], target[k], levels[1:], used, cap)
    return out


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "—"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True, choices=list(config.PRESETS))
    args = ap.parse_args()
    rd = os.path.join(config.ROOT, config.RUN_NAME)
    fd = os.path.join(rd, "final")
    os.makedirs(fd, exist_ok=True)
    pairs = read_jsonl(os.path.join(rd, "pairs.jsonl"))
    votes = load_votes(rd)
    for p in pairs:
        st = vote_stats(votes[p["pid"]].get("nothink", []))
        p.update({f"nt_{k}": v for k, v in st.items()})
    base = [p for p in pairs if not p["pid"].endswith("#swap")]
    R = [f"# Aux judge data after preset `{args.preset}`\n"]

    # ---------- teacher quality ----------
    R.append(f"## Teacher ({config.TEACHER}) behaviour\n")
    R.append("| domain | pool | pairs | YES share of votes | unanimous | mean pairwise vote agreement | strict format ok | bare YES/NO (brackets added) | RL-parser misread |")
    R.append("|---|---|---|---|---|---|---|---|---|")
    for d in config.DOMAINS:
        for pool in ("sft", "dev", "test"):
            ps = [p for p in base if p["domain"] == d and p["pool"] == pool and p["nt_m"]]
            if not ps:
                continue
            rows = [r for p in ps for r in votes[p["pid"]]["nothink"]]
            yes = sum(p["nt_y"] for p in ps) / sum(p["nt_m"] for p in ps)
            una = sum(p["nt_agree"] == 1.0 for p in ps)
            pa = [p["nt_pair_agree"] for p in ps if p["nt_pair_agree"] is not None]
            fok = sum(r["format_ok"] for r in rows)
            bare = sum(r["bare"] for r in rows)
            mis = sum(r["verdict"] != -1 and not r["bare"] and r["rl_verdict"] != r["verdict"] for r in rows)
            R.append(f"| {d} | {pool} | {len(ps)} | {100 * yes:.1f}% | {pct(una, len(ps))} | "
                     f"{100 * sum(pa) / max(1, len(pa)):.1f}% | {pct(fok, len(rows))} | {pct(bare, len(rows))} | "
                     f"{pct(mis, len(rows))} |")
    swaps = [p for p in pairs if p["pid"].endswith("#swap")]
    if swaps:
        orig = {p["pid"]: p for p in base}
        both = [(orig[s["pid"][:-5]], s) for s in swaps if s["pid"][:-5] in orig]
        same = [a["nt_label"] == b["nt_label"] for a, b in both if a["nt_label"] is not None and b["nt_label"] is not None]
        R.append(f"\nSwapped order (same pair, RESPONSE 1/2 exchanged): majority label unchanged in "
                 f"{pct(sum(same), len(same))} of {len(same)} pairs.")

    # ---------- SFT ----------
    sft_all = []
    for d in config.DOMAINS:
        cands = []
        for p in base:
            if (p["domain"] != d or p["pool"] != "sft" or p["any_truncated"] or p["nt_label"] is None
                    or p["nt_agree"] < S["min_vote_agreement"]):
                continue
            ok = [r for r in votes[p["pid"]]["nothink"] if r["verdict"] == p["nt_label"] and r["format_ok"]
                  and not r["truncated"] and r["n_tokens"] <= S["max_target_tokens"]]
            if ok:
                ok.sort(key=lambda r: stable_hash(f"{p['pid']}|{r['k']}|{r['seed']}"))
                cands.append(dict(p, target=ok[0]["text"]))
        yes = [p for p in cands if p["nt_label"] == 1]
        no = [p for p in cands if p["nt_label"] == 0]
        # The scarce label picks first (both labels share the per-group cap, and NO pairs cluster in few groups),
        # up to half of sft_per_domain; the other label fills the rest, at most max_label_skew (e.g. 60:40).
        used, short = Counter(), None
        for lab, items in sorted(((1, yes), (0, no)), key=lambda x: len(x[1])):
            levels = [(lambda p: p["ctype"], S["correctness_shares"]),
                      (lambda p, lab=lab: "hard" if is_hard(p, lab) else "easy",
                       {"hard": S["hard_share"], "easy": 1 - S["hard_share"]}),
                      (lambda p: p["snapshot"], None)]
            if short is None:
                n = S["sft_per_domain"] // 2
            else:
                n = min(S["sft_per_domain"] - short,
                        max(short, int(short * S["max_label_skew"] / (1 - S["max_label_skew"]))))
            take = allocate(items, n, levels, used, S["max_pairs_per_group"])
            if len(take) < n:   # quotas ignore the per-group cap; fill what it left open from any cell
                have = {p["pid"] for p in take}
                take += allocate([p for p in items if p["pid"] not in have], n - len(take), [], used,
                                 S["max_pairs_per_group"])
            sft_all += take
            short = len(take) if short is None else short
    dev_all = [p for p in base if p["pool"] == "dev" and p["nt_p_yes"] is not None]
    test_all = [p for p in base if p["pool"] == "test" and p["nt_p_yes"] is not None]

    keep = ["pid", "uid", "domain", "snapshot", "ctype", "ans_rel", "overlap", "jaccard", "len_ratio",
            "any_truncated", "order"]
    def frame(ps, extra):  # noqa: E306
        return pd.DataFrame([dict({k: p[k] for k in keep}, prompt=[{"role": "user", "content": p["content"]}],
                                  data_source="aux_judge_v2", **extra(p)) for p in ps])
    if sft_all:
        frame(sft_all, lambda p: dict(response=p["target"], label=p["nt_label"], p_yes=p["nt_p_yes"])
              ).to_parquet(os.path.join(fd, "sft.parquet"))
    for name, ps in (("dev", dev_all), ("test", test_all)):
        if ps:
            frame(ps, lambda p: dict(label=p["nt_label"] if p["nt_label"] is not None else -1, p_yes=p["nt_p_yes"],
                                     votes=p["nt_m"])).to_parquet(os.path.join(fd, f"{name}.parquet"))

    # ---------- balance report ----------
    for name, ps, labkey in (("SFT", sft_all, "nt_label"), ("DEV", dev_all, "nt_label"), ("TEST", test_all, "nt_label")):
        R.append(f"\n## {name} set: {len(ps)} pairs\n")
        if not ps:
            continue
        R.append("| domain | pairs | YES | both correct | one correct | both wrong | hard cases | snapshots |")
        R.append("|---|---|---|---|---|---|---|---|")
        for d in config.DOMAINS:
            q = [p for p in ps if p["domain"] == d]
            if not q:
                continue
            ylab = (sum(p[labkey] == 1 for p in q) if labkey else sum(p["nt_p_yes"] >= 0.5 for p in q))
            hard = sum(p["nt_label"] is not None and is_hard(p, p["nt_label"]) for p in q)
            snaps = ", ".join(f"{k} {v}" for k, v in sorted(Counter(p["snapshot"] for p in q).items()))
            c = Counter(p["ctype"] for p in q)
            R.append(f"| {d} | {len(q)} | {pct(ylab, len(q))} | {pct(c['both_correct'], len(q))} | "
                     f"{pct(c['one_correct'], len(q))} | {pct(c['both_wrong'], len(q))} | {pct(hard, len(q))} | {snaps} |")
    open(os.path.join(fd, "report.md"), "w").write("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main()
