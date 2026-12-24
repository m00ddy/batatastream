"""TF-IDF text features as Spark ML pipeline stages.

Everything is a Spark ML stage, so the fitted ``PipelineModel`` carries its own feature
extraction and can be loaded unchanged by the streaming job (``serving/``): one model for
batch and for streaming.

* unigrams without stop words plus bigrams with stop words kept, so that phrases such as
  "ignore previous" or "you are" survive;
* ``HashingTF`` instead of ``CountVectorizer``: no vocabulary pass over the data, which
  matters at scale (the price is rare hash collisions);
* ``IDF`` down-weights terms that appear in many prompts.

Only the first ``max_chars`` characters of a prompt are tokenised, which bounds the cost of
the very long role-play prompts.
"""

from __future__ import annotations

from pyspark.ml import Estimator, Pipeline, Transformer
from pyspark.ml.feature import (
    IDF,
    HashingTF,
    NGram,
    RegexTokenizer,
    SQLTransformer,
    StopWordsRemover,
)

DEFAULT_NUM_FEATURES = 1 << 16
DEFAULT_MAX_CHARS = 4000


def feature_stages(
    num_features: int = DEFAULT_NUM_FEATURES,
    bigrams: bool = True,
    min_doc_freq: int = 3,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[Estimator | Transformer]:
    """Stages that turn the ``text`` column into a ``features`` vector.

    Args:
        num_features: size of the hashed feature space (a power of two is recommended).
        bigrams: also use word pairs as features.
        min_doc_freq: ignore terms that appear in fewer prompts than this.
        max_chars: only the first ``max_chars`` characters of each prompt are used.
    """
    if num_features < 1 or max_chars < 1:
        raise ValueError("num_features and max_chars must be positive")
    stages: list[Estimator | Transformer] = [
        SQLTransformer(
            statement=f"SELECT *, substring(text, 1, {int(max_chars)}) AS head FROM __THIS__"
        ),
        RegexTokenizer(inputCol="head", outputCol="tokens", pattern=r"(?U)\W+", minTokenLength=2),
        StopWordsRemover(inputCol="tokens", outputCol="unigrams"),
    ]
    terms = "unigrams"
    if bigrams:
        stages += [
            NGram(n=2, inputCol="tokens", outputCol="bigrams"),
            SQLTransformer(statement="SELECT *, concat(unigrams, bigrams) AS terms FROM __THIS__"),
        ]
        terms = "terms"
    stages += [
        HashingTF(inputCol=terms, outputCol="tf", numFeatures=num_features),
        IDF(inputCol="tf", outputCol="features", minDocFreq=min_doc_freq),
    ]
    return stages


def build_pipeline(classifier: Estimator, **feature_kwargs) -> Pipeline:
    """Feature stages followed by ``classifier`` (which reads ``features``)."""
    return Pipeline(stages=[*feature_stages(**feature_kwargs), classifier])
