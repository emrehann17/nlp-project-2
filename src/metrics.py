"""Reference-based BLEU, chrF and Turkish-adapted METEOR; no inference."""

import re
import statistics
import unicodedata
from importlib.metadata import version

import snowballstemmer
from nltk.translate.meteor_score import meteor_score
from sacrebleu.metrics import BLEU, CHRF

BLEU_OPTIONS = {
    "tokenize": "13a", "lowercase": False, "smooth_method": "exp",
    "smooth_value": None, "max_ngram_order": 4,
}
CHRF_OPTIONS = {
    "char_order": 6, "word_order": 0, "beta": 2,
    "lowercase": False, "whitespace": False, "eps_smoothing": False,
}
METEOR_OPTIONS = {"alpha": 0.9, "beta": 3.0, "gamma": 0.5}
TOKEN_PATTERN = r"\w+(?:['’]\w+)*|[^\w\s]"


class TurkishStemmer:
    """Adapt Snowball's stemWord method to the NLTK stem(word) interface."""

    def __init__(self):
        self.stemmer = snowballstemmer.stemmer("turkish")

    def stem(self, word):
        return self.stemmer.stemWord(word)


class NoWordNet:
    """Disable synonym expansion without loading any WordNet corpus."""

    def synsets(self, word):
        return ()


TURKISH_STEMMER = TurkishStemmer()
NO_WORDNET = NoWordNet()


def turkish_lower(text):
    """Apply NFC and Turkish I/İ mapping to a metric-only copy of text."""
    return unicodedata.normalize("NFC", text).translate(str.maketrans({"I": "ı", "İ": "i"})).lower()


def meteor_tokens(text):
    """Keep Unicode word runs, internal apostrophes, and separate punctuation."""
    return re.findall(TOKEN_PATTERN, turkish_lower(text), flags=re.UNICODE)


def identity(token):
    """Avoid NLTK's default English-oriented str.lower preprocessing."""
    return token


def validate_pair(hypothesis, reference):
    if not isinstance(hypothesis, str) or not isinstance(reference, str):
        raise TypeError("Hypothesis and reference must be strings")
    if not reference.strip():
        raise ValueError("A nonempty reference is required")


def meteor_sentence(hypothesis, reference):
    """Return raw 0–1 Turkish METEOR, including NLTK fragmentation penalty."""
    validate_pair(hypothesis, reference)
    return meteor_score(
        [meteor_tokens(reference)], meteor_tokens(hypothesis), preprocess=identity,
        stemmer=TURKISH_STEMMER, wordnet=NO_WORDNET, **METEOR_OPTIONS,
    )


def sentence_scores(hypothesis, reference):
    """Use effective BLEU order so short sentences need no absent 4-grams."""
    validate_pair(hypothesis, reference)
    meteor_raw = meteor_sentence(hypothesis, reference)
    return {
        "bleu": BLEU(**BLEU_OPTIONS, effective_order=True).sentence_score(hypothesis, [reference]).score,
        "meteor_raw": meteor_raw, "meteor": 100 * meteor_raw,
        "chrf": CHRF(**CHRF_OPTIONS).sentence_score(hypothesis, [reference]).score,
    }


def corpus_scores(hypotheses, references):
    """Pool BLEU/chrF statistics; use the sentence METEOR macro-average."""
    if isinstance(hypotheses, str) or isinstance(references, str):
        raise TypeError("Corpus inputs must be sequences of strings, not single strings")
    hypotheses, references = list(hypotheses), list(references)
    if not hypotheses or len(hypotheses) != len(references):
        raise ValueError("Corpora must be nonempty and have equal lengths")
    for hypothesis, reference in zip(hypotheses, references):
        validate_pair(hypothesis, reference)
    meteor_raw = statistics.mean(meteor_sentence(h, r) for h, r in zip(hypotheses, references))
    return {
        "bleu": BLEU(**BLEU_OPTIONS, effective_order=False).corpus_score(hypotheses, [references]).score,
        "meteor_raw": meteor_raw, "meteor": 100 * meteor_raw,
        "chrf": CHRF(**CHRF_OPTIONS).corpus_score(hypotheses, [references]).score,
    }


def metric_settings(references):
    """Obtain signatures using the actual single-reference evaluation corpus."""
    references = list(references)
    if not references or any(not isinstance(r, str) or not r.strip() for r in references):
        raise ValueError("Settings require nonempty reference texts")
    return {
        "libraries": {name: version(name) for name in ("sacrebleu", "nltk", "snowballstemmer")},
        "reference_count": 1,
        "bleu": {**BLEU_OPTIONS, "corpus_effective_order": False, "sentence_effective_order": True,
                 "aggregation": "Direct corpus_score; never the mean of sentence BLEU",
                 "short_sentence_policy": "Sentence BLEU uses only available n-gram orders up to four"},
        "chrf": {**CHRF_OPTIONS, "aggregation": "Direct corpus_score",
                 "variant": "chrF2 (character-only), not chrF++",
                 "smoothing": "SacreBLEU standard effective-order smoothing; eps_smoothing=False"},
        "signatures": {
            "bleu_corpus": str(BLEU(**BLEU_OPTIONS, effective_order=False, references=[references]).get_signature()),
            "bleu_sentence": str(BLEU(**BLEU_OPTIONS, effective_order=True, references=[references]).get_signature()),
            "chrf_corpus": str(CHRF(**CHRF_OPTIONS, references=[references]).get_signature()),
        },
        "meteor": {
            **METEOR_OPTIONS, "implementation": "nltk.translate.meteor_score.meteor_score",
            "variant": "Turkish adaptation; not standard English METEOR",
            "tokenizer": {"implementation": "Python re.findall with re.UNICODE", "pattern": TOKEN_PATTERN,
                          "unicode_version": unicodedata.unidata_version,
                          "punctuation": "Each non-word, non-whitespace character is a separate token, "
                          "except ASCII/curly apostrophes inside word runs; those stay inside the word. "
                          "Punctuation participates in METEOR matching. Unicode word runs include digits and underscores."},
            "case_normalization": "NFC, then I→ı and İ→i, then str.lower; metric-only copies",
            "nltk_preprocess": "identity (tokens already normalized)",
            "stemmer": "snowballstemmer.stemmer('turkish') through stem(word) adapter",
            "wordnet": "Disabled: NoWordNet.synsets always returns an empty tuple; no downloads or corpus access",
            "aggregation": "Unweighted macro-average of all expected sentence scores, including empty hypotheses",
            "raw_scale": [0, 1], "display_scale": [0, 100], "scale_factor": 100,
        },
        "case_policy": "BLEU/chrF are case-sensitive; Turkish lowercase is applied only inside METEOR",
        "scale_note": "BLEU, chrF and scaled METEOR share a 0–100 range, not a common definition of quality",
    }
