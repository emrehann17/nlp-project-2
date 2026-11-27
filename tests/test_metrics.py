"""Offline metric and pilot-integrity tests; fixtures are not experiment results."""

import copy
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nltk.corpus.util import LazyCorpusLoader
from nltk.translate.meteor_score import meteor_score
from sacrebleu.metrics import BLEU, CHRF

from src.evaluate_metrics import (
    check_csv_copy, evaluation_hypothesis, render_review, validate_records,
    MANUAL_START, MANUAL_END,
)
from src.metrics import (
    BLEU_OPTIONS, CHRF_OPTIONS, METEOR_OPTIONS, NO_WORDNET, TURKISH_STEMMER,
    corpus_scores, identity, meteor_sentence, meteor_tokens, metric_settings,
    sentence_scores, turkish_lower,
)


class MetricTests(unittest.TestCase):
    def test_exact_match(self):
        text = "Bugün güzel bir kitap okuyorum."
        scores = sentence_scores(text, text)
        self.assertAlmostEqual(scores["bleu"], 100)
        self.assertAlmostEqual(scores["chrf"], 100)
        self.assertGreater(scores["meteor_raw"], 0.9)
        self.assertLess(scores["meteor_raw"], 1)

    def test_unrelated_text(self):
        scores = sentence_scores("şşş üüü ööö ççç", "abc def ghi jkl")
        self.assertEqual(scores, {"bleu": 0, "chrf": 0, "meteor_raw": 0, "meteor": 0})

    def test_empty_hypothesis(self):
        for scores in (sentence_scores("", "Bu bir referans cümlesidir."),
                       corpus_scores([""], ["Bu bir referans cümlesidir."])):
            self.assertTrue(all(score == 0 for score in scores.values()))

    def test_short_sentence_and_fragmentation(self):
        scores = sentence_scores("Merhaba", "Merhaba")
        self.assertAlmostEqual(scores["bleu"], 100)
        self.assertAlmostEqual(scores["meteor_raw"], 0.5)

    def test_turkish_suffix_matching(self):
        self.assertEqual(TURKISH_STEMMER.stem("kitaplar"), TURKISH_STEMMER.stem("kitap"))
        self.assertGreater(meteor_sentence("kitaplar", "kitap"), 0)
        class IdentityStemmer:
            def stem(self, word):
                return word
        baseline = meteor_score([["kitap"]], ["kitaplar"], preprocess=identity,
                                stemmer=IdentityStemmer(), wordnet=NO_WORDNET, **METEOR_OPTIONS)
        self.assertEqual(baseline, 0)

    def test_turkish_dotted_and_dotless_i(self):
        self.assertEqual(turkish_lower("I İ ı i"), "ı i ı i")
        self.assertEqual(meteor_tokens("IŞIK İNCİ"), ["ışık", "inci"])
        self.assertEqual(meteor_sentence("IŞIK", "ışık"), 0.5)
        self.assertEqual(meteor_sentence("İNCİ", "inci"), 0.5)
        self.assertEqual(meteor_sentence("I", "i"), 0)

    def test_unicode_and_punctuation_policy(self):
        self.assertEqual(meteor_tokens("İstanbul'a, IŞIK!"), ["istanbul'a", ",", "ışık", "!"])
        self.assertEqual(meteor_tokens("I\u0307stanbul"), meteor_tokens("İstanbul"))
        self.assertEqual(meteor_tokens("Ankara’ya..."), ["ankara’ya", ".", ".", "."])

    def test_meteor_scale_conversion(self):
        for scores in (sentence_scores("kitaplar", "kitap"), corpus_scores(["kitaplar"], ["kitap"])):
            self.assertEqual(scores["meteor"], scores["meteor_raw"] * 100)
            self.assertTrue(0 <= scores["meteor_raw"] <= 1)

    def test_no_wordnet_or_network_access(self):
        with patch.object(LazyCorpusLoader, "_LazyCorpusLoader__load", side_effect=AssertionError("Corpus access")), \
             patch("nltk.download", side_effect=AssertionError("Download")), \
             patch("socket.create_connection", side_effect=AssertionError("Network")):
            # Unmatched words force NLTK to reach the synonym stage.
            self.assertEqual(meteor_sentence("şşş", "abc"), 0)
            self.assertEqual(meteor_sentence("kitaplar", "kitap"), 0.5)
        self.assertEqual(NO_WORDNET.synsets("book"), ())

    def test_corpus_bleu_is_not_sentence_average(self):
        hypotheses = ["Merhaba", "Güzel günler"]
        references = hypotheses.copy()
        sentence_mean = sum(sentence_scores(h, r)["bleu"] for h, r in zip(hypotheses, references)) / 2
        corpus = corpus_scores(hypotheses, references)["bleu"]
        self.assertAlmostEqual(sentence_mean, 100)
        self.assertEqual(corpus, 0)
        self.assertEqual(corpus, BLEU(**BLEU_OPTIONS, effective_order=False).corpus_score(hypotheses, [references]).score)

    def test_corpus_chrf_is_pooled(self):
        hypotheses = ["kitap", "bugün tamamen başka bir cümle"]
        references = ["kitap", "bu örnek uzun bir referanstır"]
        self.assertEqual(corpus_scores(hypotheses, references)["chrf"],
                         CHRF(**CHRF_OPTIONS).corpus_score(hypotheses, [references]).score)

    def test_meteor_macro_average_includes_empty(self):
        hypotheses, references = ["kitap", ""], ["kitap", "ev"]
        self.assertEqual(corpus_scores(hypotheses, references)["meteor_raw"], 0.25)

    def test_metric_parameters_and_signatures(self):
        settings = metric_settings(["Bu bir referans cümlesidir."])
        self.assertIn("eff:no", settings["signatures"]["bleu_corpus"])
        self.assertIn("eff:yes", settings["signatures"]["bleu_sentence"])
        self.assertIn("nw:0", settings["signatures"]["chrf_corpus"])
        self.assertIn("space:no", settings["signatures"]["chrf_corpus"])
        self.assertFalse(settings["chrf"]["eps_smoothing"])

    def test_invalid_corpora_rejected(self):
        for hypotheses, references in [([], []), (["a"], []), (["a"], [""]), ("a", ["a"])]:
            with self.subTest(hypotheses=hypotheses), self.assertRaises((ValueError, TypeError)):
                corpus_scores(hypotheses, references)


class PilotIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.dev = [{"sample_id": f"dev_{i:03d}", "source": f"Synthetic source {i}",
                     "reference": f"Yapay referans {i}"} for i in range(1, 11)]
        self.rows = [{**sample, "temperature": t, "translation": "Yapay test çıktısı",
                      "success": True, "error": None, "done_reason": "stop", "eval_count": 10}
                     for sample in self.dev for t in (0.1, 0.7, 1.2)]

    def test_valid_matrix(self):
        self.assertEqual(len(validate_records(self.rows, self.dev)), 30)

    def test_missing_sample_id(self):
        with self.assertRaisesRegex(ValueError, "Missing sample_id"):
            validate_records(self.rows[:-1], self.dev)

    def test_duplicate_sample_id(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_records(self.rows[:-1] + [self.rows[0]], self.dev)

    def test_reference_mismatch_between_temperatures(self):
        self.rows[1]["reference"] = "Başka referans"
        with self.assertRaisesRegex(ValueError, "reference mismatch"):
            validate_records(self.rows, self.dev)

    def test_consistent_but_wrong_references_rejected(self):
        for row in self.rows[:3]:
            row["reference"] = "Tüm sıcaklıklarda yanlış referans"
        with self.assertRaisesRegex(ValueError, "reference mismatch"):
            validate_records(self.rows, self.dev)

    def test_source_mismatch(self):
        self.rows[0]["source"] = "Wrong source"
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            validate_records(self.rows, self.dev)

    def test_different_sample_set_rejected(self):
        self.rows[-1]["sample_id"] = "dev_011"
        with self.assertRaisesRegex(ValueError, "Unexpected sample_id"):
            validate_records(self.rows, self.dev)

    def test_failed_empty_and_truncated_outputs_retained(self):
        changes = [{"success": False, "error": "timeout"}, {"translation": None},
                   {"translation": " \n"}, {"done_reason": "length"},
                   {"eval_count": 128}, {"done_reason": None}]
        for change in changes:
            with self.subTest(change=change):
                rows = copy.deepcopy(self.rows)
                rows[0].update(change)
                self.assertEqual(len(validate_records(rows, self.dev)), 30)
                hypothesis, reasons = evaluation_hypothesis(rows[0], 128)
                self.assertEqual(hypothesis, "")
                self.assertTrue(reasons)

    def test_valid_output_is_not_changed(self):
        self.rows[0]["translation"] = "  Yazım hatsaı.\n"
        hypothesis, reasons = evaluation_hypothesis(self.rows[0], 128)
        self.assertEqual(hypothesis, "  Yazım hatsaı.\n")
        self.assertEqual(reasons, [])

    def test_csv_jsonl_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
                writer.writeheader()
                writer.writerows(self.rows)
            check_csv_copy(path, self.rows)
            self.rows[0]["translation"] = "Changed output"
            with self.assertRaisesRegex(ValueError, "CSV/JSONL content mismatch"):
                check_csv_copy(path, self.rows)

    def test_manual_review_preserved_only_for_same_fingerprint(self):
        previous = f"<!-- EVALUATION_FINGERPRINT: abc -->\n{MANUAL_START}\nHuman note\n{MANUAL_END}"
        self.assertIn("Human note", render_review([], [], "abc", previous))
        self.assertNotIn("Human note", render_review([], [], "changed", previous))


if __name__ == "__main__":
    unittest.main()
