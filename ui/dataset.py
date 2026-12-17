"""Is a text a good dataset?  Each check says what it found and, when something is off, how to fix it.

clean() makes the fixes that need no judgment about the writing.
"""

import html
import re
import unicodedata
from collections import Counter

from scripts.train import SPLIT

# Measured: llama, 1,500 steps on the first N characters of Tiny Shakespeare. At 100,000 the loss was
# 0.22 on the train part and 3.42 on the test part (memorized); at 600,000 it was 1.26 and 1.52.
SMALL, ENOUGH = 100_000, 500_000
RARE = 20  # a character seen fewer times than this is hardly learned, but still takes a place in the vocabulary
LOOKALIKES = {"“": '"', "”": '"', "‘": "'", "’": "'", "…": "...", "–": "-", "\u00a0": " ", "\t": "    "}
STRAY = {"\ufeff": "byte order mark", "\ufffd": "broken character (wrong encoding)", "\u200b": "zero-width space"}
JOINERS = "\u200c\u200d"  # invisible, but they change how Persian, Hindi and emoji are written
MARKUP = re.compile(r"</?[a-zA-Z][^<>\n]{0,200}>|https?://|&[a-z]{2,6};")

# Only real HTML tags are removed, so "<name>" or "a < b" in the writing survives.
HIDDEN = re.compile(r"<!--.*?-->|<!doctype[^<>]*>|<(script|style)\b[^<>]*>.*?</\1\s*>", re.I | re.S)
BLOCK = re.compile(
    r"</?(?:html|head|body|title|meta|link|main|header|footer|nav|section|article|aside|div|p|br|hr|h[1-6]|ul|ol|li|dl"
    r"|dt|dd|table|thead|tbody|tfoot|tr|blockquote|pre|figure|figcaption|form)(?:\s[^<>]*)?/?>",
    re.I,
)
CELL = re.compile(r"</?(?:td|th)(?:\s[^<>]*)?/?>", re.I)
INLINE = re.compile(
    r"</?(?:a|abbr|b|big|button|center|cite|code|em|font|i|iframe|img|input|label|mark|q|s|small|span|strong|sub|sup|tt"
    r"|u)(?:\s[^<>]*)?/?>",
    re.I,
)
ENTITY = re.compile(r"&(?:#\d{1,7}|#x[0-9a-f]{1,6}|[a-z][a-z0-9]{1,30});", re.I)
LINK = re.compile(r"https?://\S*[\w/]")


def is_stray(c):
    return c in STRAY or (not c.isprintable() and c not in "\n\t\u00a0" + JOINERS)


def some(chars, n=12):
    return " ".join(c if c.isprintable() and not c.isspace() else f"U+{ord(c):04X}" for c in chars[:n]) + (
        " …" if len(chars) > n else ""
    )


def check(text):
    """[{level: good | warn | bad, title, found, fix}] for a text, in the order to fix them."""
    out = []

    def add(level, title, found, fix=""):
        out.append({"level": level, "title": title, "found": found, "fix": "" if level == "good" else fix})

    cut = int(SPLIT * len(text))
    train, test = text[:cut], text[cut:]
    counts = Counter(text)

    n = len(text)
    add(
        "good" if n >= ENOUGH else "warn" if n >= SMALL else "bad",
        "Enough text",
        f"{n:,} characters.",
        f"Add more of the same kind of writing: aim for {ENOUGH:,} or more. With less, the model memorizes it.",
    )

    stray = {c: counts[c] for c in counts if is_stray(c)}
    markup = MARKUP.findall(text)
    gutenberg = "PROJECT GUTENBERG" in text.upper()
    junk = [f"{STRAY.get(c, f'control character U+{ord(c):04X}')} × {k:,}" for c, k in stray.items()]
    junk += [f"{len(markup):,} HTML tags or web links, such as {markup[0][:40]}"] if len(markup) > 5 else []
    junk += ["the Project Gutenberg notice"] if gutenberg else []
    add(
        "bad" if "\ufffd" in stray else "warn" if junk else "good",
        "Only the writing itself",
        "; ".join(junk) + "." if junk else "No web tags, links, notices or broken characters found.",
        "Delete them, or the model learns to write them too. For broken characters, save the file as UTF-8 again.",
    )

    rare = [c for c, k in counts.most_common() if k < RARE]
    twins = [c for c in LOOKALIKES if c in counts]
    add(
        "warn" if len(rare) > 10 or twins else "good",
        "A small alphabet",
        f"{len(counts)} different characters, {len(rare)} of them seen fewer than {RARE} times"
        + (f": {some(rare)}" if rare else "")
        + "."
        + (f" Fancy versions of plain characters: {some(twins)}." if twins else ""),
        "Each different character is one more thing to learn. "
        + (
            f"Replace {', '.join(f'{some([c])} with {LOOKALIKES[c].strip() or "spaces"}' for c in twins)}. "
            if twins
            else ""
        )
        + ("Remove or replace the rare ones." if len(rare) > 10 else ""),
    )

    # Sample the test part: is a piece of it, word for word, in the train part too?
    size = 100
    starts = range(0, max(1, len(test) - size), max(size, len(test) // 200))
    copied = sum(test[s : s + size] in train for s in starts) / len(starts)
    add(
        "bad" if copied > 0.2 else "warn" if copied > 0.02 else "good",
        "No repeats across the cut",
        f"{copied:.0%} of the test part is also in the train part, word for word.",
        "Remove duplicate pieces. Otherwise the test is an exam whose answers the model has already read.",
    )

    # How much the two parts' letters differ: 0 is the same mix, 1 is nothing in common.
    a, b = Counter(train), Counter(test)
    differ = sum(abs(a[c] / max(1, len(train)) - b[c] / max(1, len(test))) for c in counts) / 2
    unseen = [c for c in b if c not in a]
    add(
        "warn" if differ > 0.1 or unseen else "good",
        "The end is like the rest",
        f"The letter mix of the last 10% differs from the first 90% by {differ:.0%}."
        + (f" Characters only in the last 10%, so never trained on: {some(unseen)}." if unseen else ""),
        "The last 10% is the test, so it must be the same kind of writing. Shuffle whole pieces (poems, chapters, "
        "chats), never single lines.",
    )
    return out


def clean(text):
    """(cleaned text, [what changed]).

    Left for a person, because each needs a look at the writing: repeated pieces, notices, page numbers,
    rare characters, and broken characters, whose original is already lost.
    """
    changes = []

    def note(n, one, many):
        if n:
            changes.append(f"{n:,} {one if n == 1 else many}")

    text = re.sub(r"\r\n?|[\u2028\u2029]", "\n", text)

    tags = 0
    for pattern, instead in ((HIDDEN, "\n"), (BLOCK, "\n"), (CELL, " "), (INLINE, "")):
        text, n = pattern.subn(instead, text)
        tags += n
    note(tags, "web tag removed", "web tags removed")
    text, n = ENTITY.subn(lambda m: html.unescape(m[0]), text)
    note(n, "web code such as &amp; turned into its character", "web codes such as &amp; turned into their characters")
    text, n = LINK.subn("", text)
    note(n, "web link removed", "web links removed")

    counts = Counter(text)
    note(
        sum(counts[c] for c in LOOKALIKES),
        "fancy quote, dash, tab or space made plain",
        "fancy quotes, dashes, tabs or spaces made plain",
    )
    stray = [c for c in counts if is_stray(c) and c != "\ufffd" and c not in LOOKALIKES]
    note(sum(counts[c] for c in stray), "invisible character removed", "invisible characters removed")
    # A wide or thin space still separates words, so it becomes a plain one.
    plain = {c: " " if unicodedata.category(c) == "Zs" else "" for c in stray}
    text = text.translate(str.maketrans(LOOKALIKES | plain))

    text, n = re.subn(r" +(?=\n|\Z)", "", text)
    note(n, "line with spaces at its end trimmed", "lines with spaces at their end trimmed")
    text, n = re.subn(r"\n{3,}", "\n\n", text)
    note(n, "run of blank lines cut to one", "runs of blank lines cut to one")
    return text.strip("\n") + "\n", changes
