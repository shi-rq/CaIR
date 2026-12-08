"""One process per GPU. Claims task shards from <run>/tasks/<stage>/todo by atomic rename, runs them with vLLM
(TP=1), writes <task.out>, and moves the shard to done/. Exits when nothing is left to claim, so more workers can be
started on newly free GPUs at any time.

Task kinds:
  rollout: policy rollouts; items = [{uid, prompt_ids}]
  judge:   teacher judgments; items = [{pid, content}] (content = judge user message), plus mode/k
Usage: CUDA device is chosen with --gpu; python gpu_worker.py --run pilot --stage rollout --gpu 4
"""
import argparse
import gc
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--stage", required=True)
ap.add_argument("--gpu", required=True, type=int)
args = ap.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

import config  # noqa: E402
from common import parse_strict, render_chat, rl_parser_verdict, verdict_token_prob, write_jsonl_atomic  # noqa: E402

from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.inputs import TokensPrompt  # noqa: E402

base = os.path.join(config.ROOT, args.run, "tasks", args.stage)
TODO, DOING, DONE = (os.path.join(base, d) for d in ("todo", "doing", "done"))
for d in (DOING, DONE):
    os.makedirs(d, exist_ok=True)


def log(msg):
    print(f"{time.strftime('%F %T')} [gpu{args.gpu}] {msg}", flush=True)


def claim(prefer_model):
    names = sorted(os.listdir(TODO))
    if prefer_model:   # keep the loaded engine if possible
        names.sort(key=lambda n: 0 if prefer_model in open(os.path.join(TODO, n)).read(4096) else 1)
    for n in names:
        dst = os.path.join(DOING, f"{n}.gpu{args.gpu}.pid{os.getpid()}")
        try:
            os.rename(os.path.join(TODO, n), dst)
            return n, dst
        except FileNotFoundError:
            continue
    return None, None


engine, engine_key, tok = None, None, None


def get_engine(task):
    global engine, engine_key, tok
    key = (task["model"], task["max_model_len"])
    if engine_key == key:
        return engine
    if engine is not None:
        del engine
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    log(f"loading {task['model']} (max_model_len {task['max_model_len']})")
    kw = dict(model=task["model"], tensor_parallel_size=1, dtype="bfloat16", trust_remote_code=True,
              gpu_memory_utilization=0.88, max_model_len=task["max_model_len"], enable_prefix_caching=True,
              seed=task.get("seed", 0),
              disable_log_stats=False)   # periodic "Avg generation throughput" lines -> steady-state speed (estimate_time.py)
    if task["kind"] == "judge":
        kw["limit_mm_per_prompt"] = {"image": 0, "video": 0}   # Qwen3.8 is multimodal; text only here
    engine = LLM(**kw)
    tok = AutoTokenizer.from_pretrained(task["model"])
    engine_key = key
    return engine


def run_rollout(task):
    llm = get_engine(task)
    sp = SamplingParams(n=task["n"], temperature=1.0, top_p=1.0, max_tokens=task["max_tokens"],
                        seed=task.get("seed", 0))
    outs = llm.generate([TokensPrompt(prompt_token_ids=it["prompt_ids"]) for it in task["items"]], sp)
    rows = []
    for it, o in zip(task["items"], outs):
        for k, c in enumerate(o.outputs):
            rows.append(dict(uid=it["uid"], k=k, snapshot=task["snapshot"], domain=task["domain"],
                             response=tok.decode(c.token_ids, skip_special_tokens=True),   # as verl decodes it
                             n_tokens=len(c.token_ids), truncated=c.finish_reason == "length"))
    return rows


def run_judge(task):
    llm = get_engine(task)
    S = config.TEACHER_SAMPLING[task["mode"]]
    prompts = [render_chat(tok, [{"role": "user", "content": it["content"]}], enable_thinking=S["enable_thinking"],
                           **S.get("chat_kwargs", {}))
               for it in task["items"]]
    sp = SamplingParams(n=task["k"], temperature=S["temperature"], top_p=S["top_p"], max_tokens=S["max_tokens"],
                        logprobs=S["logprobs"], seed=task.get("seed", 0))
    outs = llm.generate(prompts, sp)
    rows = []
    for it, o in zip(task["items"], outs):
        for k, c in enumerate(o.outputs):
            p = parse_strict(c.text)
            pyes = None
            if S["logprobs"] and c.logprobs:
                toks = [lp[t].decoded_token for t, lp in zip(c.token_ids, c.logprobs)]
                tops = [{v.decoded_token: v.logprob for v in lp.values()} for lp in c.logprobs]
                pyes = verdict_token_prob(toks, tops, c.text)
            rows.append(dict(pid=it["pid"], mode=task["mode"], k=k, seed=task.get("seed", 0), text=c.text,
                             verdict=p["verdict"], format_ok=p["format_ok"], rl_verdict=rl_parser_verdict(c.text),
                             p_yes_token=pyes, n_tokens=len(c.token_ids), truncated=c.finish_reason == "length"))
    return rows


def main():
    log(f"start stage {args.stage}")
    while True:
        prefer = engine_key[0] if engine_key else None
        name, path = claim(prefer)
        if name is None:
            log("no shard left; exit")
            return
        task = json.load(open(path))
        t0 = time.time()
        get_engine(task)
        t1 = time.time()   # generation starts (model load excluded)
        rows = run_rollout(task) if task["kind"] == "rollout" else run_judge(task)
        t2 = time.time()
        write_jsonl_atomic(task["out"], rows)
        os.rename(path, os.path.join(DONE, name))
        rec = dict(stage=args.stage, gpu=args.gpu, shard=name, model=task["model"], domain=task.get("domain"),
                   load_s=round(t1 - t0, 1), gen_start=t1, gen_end=t2, n_seqs=len(rows),
                   out_tokens=sum(r["n_tokens"] for r in rows))
        with open(os.path.join(config.ROOT, args.run, "logs", "shard_times.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"done {name}: {len(task['items'])} items, {len(rows)} rows, load {t1 - t0:.0f}s, gen {t2 - t1:.0f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
