"""Text normalisation shared by training and inference.

Every message must go through `normalize()` both when building the training data
and before calling the model, otherwise the model sees a different input
distribution in production than in training.

Usage:
    python -m banking77.preprocessing "Why is there a £1.50 top-up fee?"
    echo "Why is there a £1.50 top-up fee?" | python -m banking77.preprocessing
"""

import re
import sys
import unicodedata

NUMBER_TOKEN = "<number>"
CURRENCY_TOKEN = "<currency>"
# Register these as special tokens in the tokenizer so BPE never splits them.
SPECIAL_TOKENS = (NUMBER_TOKEN, CURRENCY_TOKEN)

_CURRENCY_RE = re.compile(r"[$£€¥¢₹₽₩₺₿]")
# One number, including decimal/thousand separators: 1.50, 1,000, 1,000.25
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
# '.', ',' and hyphen/dash variants (NFKC does not fold en/em dashes into '-')
_PUNCT_RE = re.compile(r"[.,\-‐‑‒–—]")
_ARTICLE_RE = re.compile(r"\b(?:a|an|the)\b")
_WHITESPACE_RE = re.compile(r"\s+")


def _collapse_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalize(text: str) -> str:
    """Normalise one user message. Deterministic and idempotent."""
    # 1. Unicode NFKC (e.g. non-breaking space -> space, '…' -> '...'), lowercase, collapse whitespace
    text = _collapse_whitespace(unicodedata.normalize("NFKC", text).lower())
    # 2. Numbers and currencies -> placeholders. Must run before step 3,
    #    otherwise '1.50' would be split into two numbers.
    text = _CURRENCY_RE.sub(f" {CURRENCY_TOKEN} ", text)
    text = _NUMBER_RE.sub(f" {NUMBER_TOKEN} ", text)
    # 3. '.', ',', '-' -> space ('top-up' and 'top up' become the same text)
    text = _PUNCT_RE.sub(" ", text)
    # 4. Drop articles
    text = _ARTICLE_RE.sub(" ", text)
    # Steps 2-4 leave extra spaces behind
    return _collapse_whitespace(text)


if __name__ == "__main__":
    lines = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else sys.stdin.read().splitlines()
    for line in lines:
        print(normalize(line))
