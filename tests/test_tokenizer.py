"""Checks the tokenizer's laws.  Run: pixi run test"""

from daedalus_slm.tokenizer import CharTokenizer

text = "ROMEO:\nWhat, ho! Juliet?"
tok = CharTokenizer.from_text(text)

# 1. Decoding undoes encoding.
assert tok.decode(tok.encode(text)) == text

# 2. Ids are 0..n-1 in sorted character order, so the same text always gives the same ids.
assert tok.tokens == sorted(set(text))
assert sorted(set(tok.encode(text))) == list(range(len(tok.tokens)))
assert CharTokenizer.from_text(text[::-1]).tokens == tok.tokens

# 3. Empty text encodes to no ids.
assert tok.encode("") == [] and tok.decode([]) == ""

# 4. A character outside the vocabulary is an error, not silently dropped.
try:
    tok.encode("ROMEO: zz")
    raise AssertionError("expected ValueError")
except ValueError as e:
    assert "'z'" in str(e), e

print("all tests passed")
