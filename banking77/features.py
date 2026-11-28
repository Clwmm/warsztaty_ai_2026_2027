"""Text features shared by the classical models (eda.ipynb baseline, merge_analysis.ipynb)."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_union


def tfidf_features() -> FeatureUnion:
    """Word 1–2-gram + character 2–5-gram TF-IDF; character n-grams make it robust to typos."""
    return make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                      TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True))
