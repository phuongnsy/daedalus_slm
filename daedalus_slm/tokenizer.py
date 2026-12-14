"""Character tokenizer: every distinct character is one token."""


class CharTokenizer:
    def __init__(self, tokens):
        self.tokens = list(tokens)                     # token id i is tokens[i]
        self._ids = {t: i for i, t in enumerate(self.tokens)}

    @classmethod
    def from_text(cls, text):
        """Build the vocabulary from text, sorted so the same text always gives the same ids."""
        return cls(sorted(set(text)))

    def encode(self, text):
        unknown = sorted(set(text) - self._ids.keys())
        if unknown:
            raise ValueError(f"characters not in the vocabulary: {''.join(unknown)!r}")
        return [self._ids[ch] for ch in text]

    def decode(self, ids):
        return "".join(self.tokens[i] for i in ids)
