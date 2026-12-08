"""Print the chat template the SFT run needs for this student, or nothing if its own template works as is.

verl's SFT dataset renders each turn separately and checks that the concatenation equals the whole conversation.
Qwen3's template (also of the -Base models) puts the empty thinking block "<think>\\n\\n</think>\\n\\n" only in front
of an assistant turn that follows a user turn, so an assistant turn rendered on its own lacks it and the check fails.
The fix renders it there too: a single-line change that only affects conversations without a user message, so the
judge prompt CaIR builds at RL time (user turn + generation prompt) is rendered exactly as before.

    python aux/scripts/sft_chat_template.py <student model> <sft_train.parquet>
"""

import sys

import pandas as pd
from transformers import AutoTokenizer

QWEN3_LAST_TURN = "loop.index0 > ns.last_query_index"


def concat_matches(tok, messages, enable_thinking) -> bool:
    """Same check as verl's MultiTurnSFTDataset.sanity_check, on text."""
    kw = dict(tokenize=False, enable_thinking=enable_thinking)
    whole = tok.apply_chat_template(messages, **kw)
    try:
        turns = "".join(tok.apply_chat_template([m], **kw) for m in messages)
    except Exception:  # templates that need a user turn (Qwen3.5): verl renders the turn after a dummy user turn
        return True
    return turns == whole


def main():
    model, data = sys.argv[1], sys.argv[2]
    row = pd.read_parquet(data).iloc[0]
    messages = [dict(m) for m in row["messages"]]
    enable_thinking = bool(row["enable_thinking"]) if "enable_thinking" in row else None
    tok = AutoTokenizer.from_pretrained(model)
    if concat_matches(tok, messages, enable_thinking):
        return
    template = tok.chat_template
    if template.count(QWEN3_LAST_TURN) != 1:
        sys.exit(f"{model}: verl's turn-by-turn rendering differs from the whole conversation and the template is "
                 "not Qwen3's; set model.custom_chat_template for this student by hand")
    patched = template.replace(QWEN3_LAST_TURN, "loop.index0 >= ns.last_query_index")
    fixed = AutoTokenizer.from_pretrained(model)
    fixed.chat_template = patched
    assert concat_matches(fixed, messages, enable_thinking)
    for conv, gen in ((messages[:1], True), (messages, False)):   # RL-time prompt and whole sample unchanged
        kw = dict(add_generation_prompt=gen, tokenize=False, enable_thinking=enable_thinking)
        assert tok.apply_chat_template(conv, **kw) == fixed.apply_chat_template(conv, **kw)
    sys.stdout.write(patched)


if __name__ == "__main__":
    main()
