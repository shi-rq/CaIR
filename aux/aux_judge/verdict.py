"""Reading the judge's verdict.

The judge answers in five sections ([TASK], [RESPONSE_1], [RESPONSE_2], [Comparison], [Judgement]) and ends with
[YES] (same pattern) or [NO] (different patterns); see prompts/compare_template.txt.

Two readers are kept on purpose:
- `rl_parser_verdict` is exactly what CaIR's IntrinsicRewardWorker does at RL time: YES if "[YES]" appears anywhere
  in the text, else NO if "[NO]" appears anywhere. Training rewards and evaluation use this reader, because it is the
  one that decides the intrinsic reward.
- `parse_strict` checks the format we want the judge to learn: the five sections in order and exactly one verdict
  marker, inside the last [Judgement] section. A text that passes it is read the same way by both readers.
"""
import re

SECTIONS = ["[TASK]", "[RESPONSE_1]", "[RESPONSE_2]", "[Comparison]", "[Judgement]"]
VERDICT_RE = re.compile(r"\[(YES|NO)\]|\{(YES|NO)\}")
BARE_VERDICT_RE = re.compile(r"(\[Judgement\]\s*)(YES|NO)(\s*)$")


def rl_parser_verdict(text: str) -> int:
    """1 = YES, 0 = NO, -1 = no verdict. Same rule as IntrinsicRewardWorker.parse_consistency_judgments."""
    if "[YES]" in text or "{YES}" in text:
        return 1
    if "[NO]" in text or "{NO}" in text:
        return 0
    return -1


def strip_thinking(text: str) -> str:
    i = text.rfind("</think>")
    return text[i + len("</think>"):] if i >= 0 else text


def parse_strict(text: str) -> dict:
    """{"verdict": 1/0/-1 read from the last [Judgement] section, "format_ok": bool}."""
    body = strip_thinking(text)
    j = body.rfind("[Judgement]")
    sec = body[j:] if j >= 0 else ""
    marks = [m.group(1) or m.group(2) for m in VERDICT_RE.finditer(sec)]
    verdict = -1
    if marks and all(m == marks[0] for m in marks):
        verdict = 1 if marks[0] == "YES" else 0
    pos, ordered = -1, True
    for s in SECTIONS:
        p = body.find(s, pos + 1)
        if p < 0:
            ordered = False
            break
        pos = p
    n_all = len(VERDICT_RE.findall(body))
    return {"verdict": verdict, "format_ok": ordered and verdict != -1 and n_all == 1 and len(marks) == 1}


def normalize_verdict(text: str) -> str:
    """Add the brackets to a bare final "[Judgement]\\nYES" (the teacher writes this in about 1/3 of its answers).
    Used only when reading teacher outputs; the student is trained to write the bracketed form."""
    return BARE_VERDICT_RE.sub(r"\1[\2]\3", text)
