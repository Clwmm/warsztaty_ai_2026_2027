import pytest

from banking77.preprocessing import normalize


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # 1. NFKC + lowercase + whitespace
        ("\n\nI can't use my card\n\n\n", "i can't use my card"),
        ("My  cash   withdrawal\twas declined", "my cash withdrawal was declined"),
        ("my card", "my card"),  # non-breaking space
        ("ｃａｒｄ", "card"),  # full-width letters
        ("Change my PIN via Apple Pay", "change my pin via apple pay"),
        # 2. Numbers and currencies
        ("Why is there a £1.50 charge?", "why is there <currency> <number> charge?"),
        ("I paid 1£ extra", "i paid <number> <currency> extra"),
        ("I sent $1,000.25", "i sent <currency> <number>"),
        ("Is 16 too young?", "is <number> too young?"),
        ("What is the 1st step", "what is <number> st step"),
        # 3. Punctuation
        ("My top-up failed.", "my top up failed"),
        ("Hi, my card, it broke", "hi my card it broke"),
        ("Wait… what?", "wait what?"),
        ("Top–up failed", "top up failed"),  # en dash
        # Kept as-is: '?', '!' and apostrophes
        ("Why can't I pay?!", "why can't i pay?!"),
        # 4. Articles, as whole words only, any case
        ("The card is a gift for an aunt", "card is gift for aunt"),
        ("A card at THE atm", "card at atm"),
        ("Cancel an anthem theme", "cancel anthem theme"),
        # Edge cases
        ("", ""),
        ("   ", ""),
        ("The", ""),
    ],
)
def test_normalize(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize("raw", ["Why is there a £1.50 top-up fee?", "\nThe card… 1,000€ - lost!"])
def test_normalize_is_idempotent(raw):
    once = normalize(raw)
    assert normalize(once) == once
