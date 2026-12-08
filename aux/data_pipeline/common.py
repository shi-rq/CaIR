"""Helpers shared by the pipeline stages. The judge prompt is built exactly like
IntrinsicRewardWorker.create_comparison_prompt (rl/cair/intrinsic_reward/intrinsic_reward_worker.py)."""
import hashlib
import json
import math
import os
import re

import config

_TEMPLATE = None


def template() -> str:
    global _TEMPLATE
    if _TEMPLATE is None:
        _TEMPLATE = open(config.TEMPLATE, encoding="utf-8").read()
    return _TEMPLATE


def stable_hash(s: str) -> int:
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest()[:12], 16)


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl_atomic(path: str, rows) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def truncate_tokens(text: str, tok, max_len: int) -> str:
    ids = tok.encode(text)
    if len(ids) <= max_len:
        return text
    return tok.decode(ids[:max_len], skip_special_tokens=True)


def judge_user_content(task: str, r1: str, r2: str, judge_tok) -> str:
    """The user message the judge sees (before its own chat template)."""
    r1 = truncate_tokens(r1, judge_tok, config.MAX_JUDGED_RESPONSE_TOKENS)
    r2 = truncate_tokens(r2, judge_tok, config.MAX_JUDGED_RESPONSE_TOKENS)
    return template().replace("<TASK>", task).replace("<RESPONSE_1>", r1).replace("<RESPONSE_2>", r2)


def render_chat(tok, messages, **kwargs) -> str:
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)


# ---------------- verdict parsing (shared with training and eval) ----------------
from aux_judge.verdict import (  # noqa: E402,F401
    SECTIONS, VERDICT_RE, normalize_verdict, parse_strict, rl_parser_verdict, strip_thinking)


def verdict_token_prob(token_texts: list[str], top_logprobs: list[dict], text: str):
    """P(YES) / (P(YES) + P(NO)) at the verdict token after the last [Judgement], from the top-k logprobs.
    token_texts[i]: decoded sampled token i; top_logprobs[i]: {decoded_token: logprob}. Returns None if not found."""
    j = text.rfind("[Judgement]")
    if j < 0:
        return None
    off = 0
    for t, top in zip(token_texts, top_logprobs):
        start = off
        off += len(t)
        if start < j + len("[Judgement]"):
            continue
        if "YES" in t or "NO" in t:
            py = sum(math.exp(lp) for s, lp in top.items() if "YES" in s)
            pn = sum(math.exp(lp) for s, lp in top.items() if "NO" in s and "YES" not in s)
            return py / (py + pn) if py + pn > 0 else None
    return None


# ---------------- final answers (for pair features) ----------------
def _last_boxed(s: str):
    i = max(s.rfind("\\boxed"), s.rfind("\\fbox"))
    if i < 0:
        return None
    b = s.find("{", i)
    if b < 0:
        return None
    depth = 0
    for k in range(b, len(s)):
        if s[k] == "{":
            depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0:
                return s[b + 1:k].strip()
    return None


def final_answer(domain: str, response: str):
    body = strip_thinking(response)
    if domain == "math":
        m = re.findall(r"Answer\s*:\s*(.+)", body)
        a = m[-1].strip() if m else _last_boxed(body)
        return re.sub(r"\s+|\$", "", a) if a else None
    if domain == "supergpqa":
        a = _last_boxed(body)
        if a:
            m = re.search(r"[A-J]", a)
            return m.group(0) if m else a
        m = re.findall(r"answer is\s*\(?([A-J])\b", body)
        return m[-1] if m else None
    return None   # code: no comparable final answer
