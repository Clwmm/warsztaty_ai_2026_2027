"""TF-IDF features shared by the classical models (eda.ipynb, merge_analysis.ipynb). They read raw text."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_union


def word_tfidf() -> TfidfVectorizer:
    """Word 1–2-gram TF-IDF with sublinear term frequency."""
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)


def tfidf_features() -> FeatureUnion:
    """Word 1–2-gram + within-word character 2–5-gram TF-IDF; the character n-grams tolerate typos."""
    return make_union(word_tfidf(), TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True))
