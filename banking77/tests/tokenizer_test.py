from banking77.preprocessing import normalize
from banking77.tokenizer import train_bpe

TEXTS = [normalize(t) for t in [
    "Why is there a £1.50 charge on my card?", "My top-up of $20 failed", "When will my card arrive?",
    "I was charged 5 euros twice", "How do I top up by card?", "My card payment was declined",
] * 20]


def test_placeholders_are_single_tokens():
    tok = train_bpe(TEXTS, vocab_size=300)
    enc = tok.encode(normalize("I paid £5 twice"))
    placeholders = [k for k, i in enumerate(enc.ids) if i in (tok.token_to_id("<currency>"), tok.token_to_id("<number>"))]
    assert len(placeholders) == 2
    assert all(enc.tokens[k - 1] != "Ġ" for k in placeholders)  # the space before a placeholder is not a token of its own


def test_unseen_words_do_not_produce_unknown_tokens():
    tok = train_bpe(TEXTS, vocab_size=300)
    assert tok.token_to_id("<unk>") not in tok.encode("contanctless wroking").ids
