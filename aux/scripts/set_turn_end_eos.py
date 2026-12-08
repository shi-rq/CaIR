"""Make the token that ends an assistant turn the end-of-sequence token of a trained judge.

The judge learns to end its answer with the chat template's turn-end token (Qwen: <|im_end|>). A judge trained from a
base model keeps the base model's end-of-sequence token (Qwen3-*-Base: <|endoftext|>), so vLLM would not stop after
the verdict and would generate up to max_tokens. This sets the turn-end token as the tokenizer's eos_token and puts it
first in generation_config's eos_token_id, as the instruct models do. No change if it already is the eos token.

    python aux/scripts/set_turn_end_eos.py <judge folder>
"""

import json
import os
import sys

from transformers import AutoTokenizer


def turn_end_token(tok) -> str:
    """The special token the chat template puts right after an assistant message."""
    text = tok.apply_chat_template([{"role": "user", "content": "x"}, {"role": "assistant", "content": "ANSWER"}],
                                   tokenize=False)
    ids = tok(text[text.rindex("ANSWER") + len("ANSWER"):], add_special_tokens=False)["input_ids"]
    special = set(tok.all_special_ids) | {i for i, t in tok.added_tokens_decoder.items() if t.special}
    return next(tok.convert_ids_to_tokens(i) for i in ids if i in special)


def main():
    path = sys.argv[1]
    tok = AutoTokenizer.from_pretrained(path)
    end = turn_end_token(tok)
    end_id = tok.convert_tokens_to_ids(end)
    gen_path = os.path.join(path, "generation_config.json")
    gen = json.load(open(gen_path)) if os.path.exists(gen_path) else {}
    eos = gen.get("eos_token_id", tok.eos_token_id)
    eos = eos if isinstance(eos, list) else [eos]
    if tok.eos_token == end and eos[0] == end_id:
        return
    tok.eos_token = end
    tok.save_pretrained(path)
    gen["eos_token_id"] = [end_id] + [i for i in eos if i is not None and i != end_id]
    with open(gen_path, "w") as f:
        json.dump(gen, f, indent=2)
    print(f"{path}: eos_token -> {end}, generation_config eos_token_id -> {gen['eos_token_id']}")


if __name__ == "__main__":
    main()
