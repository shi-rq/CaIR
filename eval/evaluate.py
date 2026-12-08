"""Pass@k evaluation of a policy on one dataset, with generation and scoring overlapped.

    python eval/evaluate.py --model <hf folder> --data <test.parquet> --out_dir <dir> [--n 64]

- Generation: one vLLM engine per GPU group, fed dynamically (rl/cair/vllm_dispatch.py). A prompt's n samples are
  split into requests of --samples_per_request samples, so the last prompts spread over all engines.
- Scoring: every finished request goes straight to CPU workers while the engines keep generating: \\boxed{} answers
  (math, SuperGPQA) in a process pool, Codeforces code in isolated subprocesses (rl/cair/code_exec.py). The rewards
  are those of training (rl/cair/reward_score.py).
- Output: <out_dir>/generations.jsonl, one line per prompt once all its samples are scored (responses, correctness,
  finish reasons, lengths); an interrupted run resumes from it. <out_dir>/metrics.json: Pass@k for k = 1, 2, 4, ...,
  n (unbiased estimator of Chen et al. 2021), per data source and overall, with standard errors.

Defaults are the paper's: temperature 0.6, top-p 0.9, n = 64 (1024 for AIME2025 in the paper), at most 6000 new
tokens in an 8192-token context.
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rl"))  # for cair
from cair.code_exec import extract_code, run_tests  # noqa: E402
from cair.reward_score import CODE_SOURCES, compute_score  # noqa: E402


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Pass@k from n samples with c correct: 1 - C(n-c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def score_texts(data_source: str, texts: list[str], ground_truth) -> list[bool]:
    """Non-code rewards of a batch of responses (runs in a worker process)."""
    return [compute_score(data_source, t, ground_truth) > 0 for t in texts]


def _summary(rec: dict) -> dict:
    """The fields of a generations.jsonl line that the metrics use."""
    return {k: rec[k] for k in ("data_source", "correct", "finish_reasons", "n_tokens")}


def compute_metrics(records: list[dict], n: int) -> dict:
    ks = [k for k in (2 ** i for i in range(30)) if k <= n]
    groups = {"all": records}
    for r in records:
        groups.setdefault(r["data_source"], []).append(r)
    metrics = {}
    for name, recs in groups.items():
        m = {"prompts": len(recs)}
        for k in ks:
            scores = np.array([pass_at_k(len(r["correct"]), sum(r["correct"]), k) for r in recs])
            m[f"pass@{k}"] = float(scores.mean())
            m[f"pass@{k}_stderr"] = float(scores.std(ddof=1) / np.sqrt(len(scores))) if len(scores) > 1 else 0.0
        m["mean_response_tokens"] = float(np.mean([t for r in recs for t in r["n_tokens"]]))
        m["truncated_frac"] = float(np.mean([f == "length" for r in recs for f in r["finish_reasons"]]))
        metrics[name] = m
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="verl RL parquet (prompt, data_source, reward_model.ground_truth)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n", type=int, default=64, help="samples per prompt")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--max_tokens", type=int, default=6000, help="max new tokens per sample")
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--gpus", default=None, help="comma-separated GPU ids (default: all visible)")
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size per engine")
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    ap.add_argument("--enforce_eager", action="store_true", help="disable CUDA graphs")
    ap.add_argument("--samples_per_request", type=int, default=16)
    ap.add_argument("--seed", type=int, default=None,
                    help="fix the sampling seeds (default: random). vLLM is not batch-invariant, so outputs still "
                         "drift between runs; set VLLM_BATCH_INVARIANT=1 (slower) for identical outputs")
    ap.add_argument("--limit", type=int, default=None, help="only the first LIMIT prompts")
    ap.add_argument("--code_workers", type=int, default=None, help="concurrent code runs (default: CPUs / 2, <= 64)")
    ap.add_argument("--score_workers", type=int, default=None, help="processes for answer matching (default: 16)")
    ap.add_argument("--no_responses", action="store_true", help="do not keep the response texts")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from cair.vllm_dispatch import VLLMDispatch

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "generations.jsonl")
    cpus = len(os.sched_getaffinity(0))
    code_workers = args.code_workers or max(1, min(64, cpus // 2))
    score_workers = args.score_workers or 16

    df = pd.read_parquet(args.data)
    if args.limit:
        df = df.iloc[: args.limit]
    done = {}   # index -> what the metrics need (the responses stay on disk only)
    if os.path.exists(out_path):
        good_bytes = 0
        with open(out_path, "rb") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:   # a line cut off when the previous run was killed; dropped below
                    break
                good_bytes += len(line)
                assert len(r["correct"]) == args.n, f"{out_path} was made with n={len(r['correct'])}, not {args.n}"
                done[r["index"]] = _summary(r)
        if good_bytes < os.path.getsize(out_path):
            print(f"dropping an incomplete last line of {out_path}", flush=True)
            with open(out_path, "r+b") as f:
                f.truncate(good_bytes)
    todo = [i for i in range(len(df)) if i not in done]
    print(f"{args.data}: {len(df)} prompts, {len(done)} already done, {len(todo)} to generate, n={args.n}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    rows = {}
    for i in todo:
        row = df.iloc[i]
        text = tok.apply_chat_template(list(row["prompt"]), tokenize=False, add_generation_prompt=True)
        rows[i] = dict(data_source=row["data_source"], ground_truth=row["reward_model"]["ground_truth"],
                       prompt_ids=tok(text, add_special_tokens=False)["input_ids"])

    # requests: (prompt index, first sample slot) with up to samples_per_request samples; long prompts first
    units = []
    for i in sorted(todo, key=lambda i: -len(rows[i]["prompt_ids"])):
        for start in range(0, args.n, args.samples_per_request):
            m = min(args.samples_per_request, args.n - start)
            seed = None if args.seed is None else args.seed * 1_000_003 + i * 4099 + start
            units.append([((i, start), {"prompt_token_ids": rows[i]["prompt_ids"]}, m, seed)])

    gpus = args.gpus.split(",") if args.gpus else [str(g) for g in range(_visible_gpu_count())]
    shards = [list(map(int, gpus[j:j + args.tp])) for j in range(0, len(gpus) - args.tp + 1, args.tp)]
    cache_root = os.environ.get("VLLM_CACHE_ROOT", os.path.expanduser("~/.cache/vllm"))
    dispatch = VLLMDispatch(
        units, shards,
        llm_kwargs=dict(model=args.model, tensor_parallel_size=args.tp, gpu_memory_utilization=args.gpu_memory_utilization,
                        max_model_len=args.max_model_len, trust_remote_code=True, enable_prefix_caching=True,
                        enforce_eager=args.enforce_eager),
        sampling_kwargs=dict(temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens),
        waiting_buffer=max(64, args.samples_per_request),
        # one compile cache per engine: engines starting together do not race on the same files
        env={"VLLM_CACHE_ROOT": os.path.join(cache_root, "cair_eval_engine{shard}")},
    )

    # state of prompts in flight; a prompt is written once all n samples are scored
    state = {i: dict(texts=[None] * args.n, correct=[None] * args.n, finish=[None] * args.n, n_tokens=[None] * args.n,
                     left=args.n) for i in todo}
    lock = threading.Lock()
    out = open(out_path, "a")
    t0 = time.time()
    n_written = [0]

    def record_scores(i, start, verdicts):
        with lock:
            st = state[i]
            st["correct"][start:start + len(verdicts)] = [bool(v) for v in verdicts]
            st["left"] -= len(verdicts)
            if st["left"] == 0:
                rec = dict(index=i, data_source=rows[i]["data_source"], correct=st["correct"],
                           finish_reasons=st["finish"], n_tokens=st["n_tokens"])
                if not args.no_responses:
                    rec["responses"] = st["texts"]
                out.write(json.dumps(rec) + "\n")
                out.flush()
                done[i] = _summary(rec)
                del state[i]
                n_written[0] += 1
                if n_written[0] % max(1, len(todo) // 20) == 0 or n_written[0] == len(todo):
                    print(f"  {n_written[0]}/{len(todo)} prompts scored ({time.time() - t0:.0f}s)", flush=True)

    futures = []
    t_gen = 0.0
    # spawn: the main process has threads (queues, pools), so it is not forked
    with ProcessPoolExecutor(score_workers, mp_context=mp.get_context("spawn")) as score_pool, \
            ThreadPoolExecutor(code_workers) as code_pool:
        for (i, start), outputs in (dispatch if todo else []):
            st, src, gt = state[i], rows[i]["data_source"], rows[i]["ground_truth"]
            texts = [o["text"] for o in outputs]
            with lock:
                st["texts"][start:start + len(outputs)] = texts
                st["finish"][start:start + len(outputs)] = [o["finish_reason"] for o in outputs]
                st["n_tokens"][start:start + len(outputs)] = [o["n_tokens"] for o in outputs]
            if src in CODE_SOURCES:      # one isolated run per sample; threads only wait on subprocesses
                for j, t in enumerate(texts):
                    f = code_pool.submit(run_tests, extract_code(t), gt)
                    f.add_done_callback(lambda f, i=i, s=start + j: record_scores(i, s, [f.result()]))
                    futures.append(f)
            else:
                f = score_pool.submit(score_texts, src, texts, gt)
                f.add_done_callback(lambda f, i=i, s=start: record_scores(i, s, f.result()))
                futures.append(f)
        t_gen = time.time() - t0
        if todo:
            print(f"generation done ({t_gen:.0f}s); waiting for {sum(not f.done() for f in futures)} scoring jobs; "
                  f"engines: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                           for k, v in dispatch.stats.items()), flush=True)
        wait(futures)
        for f in futures:
            f.result()   # surface scoring errors
    out.close()
    t_all = time.time() - t0
    assert not state, f"{len(state)} prompts incomplete"

    records = [done[i] for i in range(len(df))]
    metrics = compute_metrics(records, args.n)
    metrics["_run"] = dict(model=args.model, data=args.data, n=args.n, temperature=args.temperature, top_p=args.top_p,
                           max_tokens=args.max_tokens, max_model_len=args.max_model_len,
                           generation_s=round(t_gen, 1) if todo else None, total_s=round(t_all, 1) if todo else None,
                           scoring_tail_s=round(t_all - t_gen, 1) if todo else None, engines=dispatch.stats)
    json.dump(metrics, open(os.path.join(args.out_dir, "metrics.json"), "w"), indent=1)
    for name, m in metrics.items():
        if not name.startswith("_"):
            print(f"{name}: " + ", ".join(f"{k}={100 * v:.1f}%" for k, v in m.items()
                                           if k.startswith("pass@") and not k.endswith("stderr")), flush=True)


def _visible_gpu_count() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        return len(visible.split(","))
    import subprocess
    return len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())


if __name__ == "__main__":
    main()
