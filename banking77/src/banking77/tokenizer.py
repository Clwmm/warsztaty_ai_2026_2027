"""Byte-level BPE tokenizer for the from-scratch model."""
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers

from .preprocessing import SPECIAL_TOKENS

MODEL_TOKENS = ("<pad>", "<unk>", "<cls>")


def train_bpe(texts, vocab_size):
    """Train byte-level BPE on texts already passed through `preprocessing.normalize`.

    Byte-level means no out-of-vocabulary tokens. `<number>` / `<currency>` are special tokens, so they are never split;
    lstrip makes each one absorb the space before it instead of leaving a lone space token.
    """
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2,
        special_tokens=[*MODEL_TOKENS, *(AddedToken(t, lstrip=True) for t in SPECIAL_TOKENS)],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    return tok
