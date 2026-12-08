"""Evaluate a judge model on dev/test the way CaIR's IntrinsicRewardWorker uses it at RL time:
the stored user message in the model's own chat template with thinking off, greedy decoding, at most 2048 new tokens,
verdict read by the RL-time parser ("[YES]" anywhere -> YES). Reference = teacher majority vote (ties already
dropped by data/prepare_data.py); p_yes = teacher YES vote share.

Main metric: balanced accuracy (mean of recall on teacher-YES and recall on teacher-NO pairs) per domain, and its
mean over domains. A missing verdict counts as wrong.

Usage: python eval/eval_judge.py --model <HF dir or id> --data <dev.parquet> --out <dir> --name <short name>
           [--gpu 0] [--gpu_mem 0.85] [--max_num_seqs 256] [--normalize_bare_verdict]
Writes <out>/<name>__<split>.jsonl (one row per pair) and <out>/<name>__<split>.json (metrics); prints a table.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from aux_judge.verdict import normalize_verdict, parse_strict, rl_parser_verdict  # noqa: E402


def kappa(pairs):
    n = len(pairs)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in pairs) / n
    pa, pb = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def metrics(rows):
    got = [r for r in rows if r["pred"] != -1]
    yes = [r for r in rows if r["label"] == 1]
    no = [r for r in rows if r["label"] == 0]
    rec = lambda rs, v: sum(r["pred"] == v for r in rs) / len(rs) if rs else float("nan")  # noqa: E731
    return dict(
        n=len(rows),
        acc=sum(r["pred"] == r["label"] for r in rows) / max(1, len(rows)),
        bal_acc=(rec(yes, 1) + rec(no, 0)) / 2,
        recall_yes=rec(yes, 1), recall_no=rec(no, 0),
        kappa=kappa([(r["pred"], r["label"]) for r in got]),
        pred_yes=sum(r["pred"] == 1 for r in got) / max(1, len(got)),
        teacher_yes=len(yes) / max(1, len(rows)),
        # probability that the judge agrees with one random teacher vote
        vote_agree=sum((r["p_yes"] if r["pred"] == 1 else 1 - r["p_yes"]) for r in got) / max(1, len(rows)),
        no_verdict=sum(r["pred"] == -1 for r in rows) / max(1, len(rows)),
        strict_format=sum(r["format_ok"] for r in rows) / max(1, len(rows)),
        mean_tokens=sum(r["n_tokens"] for r in rows) / max(1, len(rows)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="dev.parquet or test.parquet from data/prepare_data.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--max_num_seqs", type=int, default=256)   # hybrid models need one Mamba cache block per sequence
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--normalize_bare_verdict", action="store_true",
                    help="read a bare final 'YES'/'NO' as a verdict (for the teacher, which often drops the brackets)")
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    import pandas as pd
    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams

    df = pd.read_parquet(args.data)
    if args.limit:
        df = df.iloc[:args.limit]
    split = os.path.splitext(os.path.basename(args.data))[0]
    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [tok.apply_chat_template(list(p), tokenize=False, add_generation_prompt=True, enable_thinking=False)
               for p in df["prompt"]]
    kw = {}
    if getattr(AutoConfig.from_pretrained(args.model), "vision_config", None) is not None:
        kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}
    llm = LLM(model=args.model, dtype="bfloat16", tensor_parallel_size=1, gpu_memory_utilization=args.gpu_mem,
              max_model_len=max(len(tok(p)["input_ids"]) for p in prompts) + args.max_tokens + 16,
              enable_prefix_caching=True, max_num_seqs=args.max_num_seqs, **kw)
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=args.max_tokens))

    rows = []
    for (_, r), o in zip(df.iterrows(), outs):
        t = o.outputs[0].text
        read = normalize_verdict(t) if args.normalize_bare_verdict else t
        ei = r["extra_info"]
        rows.append(dict(pid=ei["pid"], domain=ei["domain"], snapshot=ei["snapshot"], ctype=ei["ctype"],
                         label=int(r["reward_model"]["ground_truth"]), p_yes=float(ei["p_yes"]),
                         pred=rl_parser_verdict(read), format_ok=parse_strict(t)["format_ok"],
                         n_tokens=len(o.outputs[0].token_ids), truncated=o.outputs[0].finish_reason == "length",
                         text=t))
    domains = sorted({r["domain"] for r in rows})
    res = {d: metrics([r for r in rows if r["domain"] == d]) for d in domains}
    res["all"] = metrics(rows)
    res["macro_bal_acc"] = sum(res[d]["bal_acc"] for d in domains) / len(domains)

    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, f"{args.name}__{split}")
    with open(base + ".jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump(dict(model=args.model, data=args.data, metrics=res), open(base + ".json", "w"), indent=1)
    print(f"\n{args.name} on {split}: macro balanced acc {100 * res['macro_bal_acc']:.1f}%")
    print("| domain | n | acc | bal acc | recall YES | recall NO | kappa | judge YES | teacher YES | no verdict | strict format |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for d in domains + ["all"]:
        m = res[d]
        print(f"| {d} | {m['n']} | {100 * m['acc']:.1f}% | {100 * m['bal_acc']:.1f}% | {100 * m['recall_yes']:.1f}% | "
              f"{100 * m['recall_no']:.1f}% | {m['kappa']:.2f} | {100 * m['pred_yes']:.1f}% | {100 * m['teacher_yes']:.1f}% | "
              f"{100 * m['no_verdict']:.1f}% | {100 * m['strict_format']:.1f}% |")


if __name__ == "__main__":
    main()
