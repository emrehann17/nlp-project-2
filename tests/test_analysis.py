"""Offline checks for paired analysis, preservation and actual figure artifacts."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from src import config
from src.analyze_results import (
    HUMAN_FIELDS, METRICS, aligned_rows, bootstrap_indices, comparison_normalize,
    diversity_statistics, load_run, metric_correlations, paired_bootstrap,
    preserve_human_review, read_csv, read_json, save_table,
)
from src.generate_figures import FIGURE_NAMES
from src.metrics import corpus_scores, sentence_scores
from src.prepare_dataset import sha256_file

MAIN = config.ROOT_DIR / "results/main/20261126T114412_767767Z_736f0c9c"
PILOT = config.ROOT_DIR / "results/pilot/20261126T112108_715958Z"


def fixture_rows():
    """Use deliberately unequal lengths and errors, repeated across temperatures."""
    pairs = [("Bir güzel gün.", "Bir güzel gün."),
             ("Bu oldukça uzun cümle farklı kelimeler içeriyor.", "Kısa cevap."),
             ("Bugün seni okulda gördüm.", "Dün seni okulda gördüm.")]
    return [{"sample_id": f"s{i}", "temperature": t, "source": f"Source {i}",
             "reference": reference, "translation": hypothesis, "scoring_hypothesis": hypothesis,
             "eval_count": 5+i, **sentence_scores(hypothesis, reference)}
            for t in config.TEMPERATURES for i, (reference, hypothesis) in enumerate(pairs)]


def fixture_corpus(rows):
    return [{"temperature": t, **corpus_scores(
        [r["scoring_hypothesis"] for r in rows if r["temperature"] == t],
        [r["reference"] for r in rows if r["temperature"] == t])} for t in config.TEMPERATURES]


class AnalysisFunctionsTests(unittest.TestCase):
    def setUp(self):
        self.rows = fixture_rows()

    def test_alignment_ignores_file_order(self):
        self.assertEqual(aligned_rows(self.rows), aligned_rows(list(reversed(self.rows))))

    def test_missing_pair_rejected(self):
        with self.assertRaises(ValueError):
            aligned_rows(self.rows[:-1])

    def test_duplicate_pair_rejected(self):
        with self.assertRaises(ValueError):
            aligned_rows(self.rows + [self.rows[0]])

    def test_wrong_temperature_rejected(self):
        self.rows[0]["temperature"] = 0.5
        with self.assertRaises(ValueError):
            aligned_rows(self.rows)

    def test_wrong_reference_rejected(self):
        self.rows[0]["reference"] = "Incorrect reference"
        with self.assertRaises(ValueError):
            aligned_rows(self.rows)

    def test_normalization_only_affects_comparison(self):
        self.rows[0]["translation"] = "s\u0327imdi   gel"
        self.rows[3]["translation"] = "şimdi gel"
        self.rows[6]["translation"] = "şimdi gel"
        before = copy.deepcopy(self.rows)
        diversity, _, _ = diversity_statistics(self.rows)
        counts = {(r["normalization"], r["comparison"]): r["count"] for r in diversity
                  if r["statistic"] == "unique_translation_count"}
        self.assertEqual(counts[("raw", "2")], 1)
        self.assertEqual(counts[("nfc_whitespace", "1")], 3)
        self.assertNotEqual(comparison_normalize("İyi."), comparison_normalize("iyi"))
        self.assertEqual(self.rows, before)

    def test_pairwise_competitions_keep_every_source(self):
        self.rows[0]["bleu"] += 1
        _, _, competitions = diversity_statistics(self.rows)
        for row in competitions:
            reverse = next(r for r in competitions if r["metric"] == row["metric"] and
                           r["temperature"] == row["opponent"] and r["opponent"] == row["temperature"])
            self.assertEqual(row["wins"] + row["losses"] + row["ties"], 3)
            self.assertEqual(row["wins"], reverse["losses"])
            self.assertEqual(row["ties"], reverse["ties"])

    def test_correlations_match_known_scores_and_average_tie_ranks(self):
        for row in self.rows:
            i = int(row["sample_id"][1:])
            row.update(bleu=[1, 1, 3][i], meteor=[2, 4, 6][i], chrf=[6, 4, 2][i])
        correlations = metric_correlations(self.rows)
        expected = np.corrcoef([1.5, 1.5, 3], [1, 2, 3])[0, 1]
        for row in correlations:
            self.assertEqual(row["sample_count"], 3)
            if row["method"] == "spearman" and row["metric_a"] == "bleu" and row["metric_b"] == "meteor":
                self.assertAlmostEqual(row["coefficient"], expected)
            if row["metric_a"] == "meteor":
                self.assertAlmostEqual(row["coefficient"], -1)
        self.assertEqual(correlations, metric_correlations(list(reversed(self.rows))))

    def test_constant_scores_have_undefined_correlation(self):
        for row in self.rows:
            row["bleu"] = 0
        self.assertTrue(all(r["coefficient"] is None for r in metric_correlations(self.rows) if r["metric_a"] == "bleu"))

    def test_bootstrap_seed_reproducible_source_draws(self):
        indices = bootstrap_indices(150)
        self.assertEqual(indices.shape, (1000, 150))
        np.testing.assert_array_equal(indices, bootstrap_indices(150))
        self.assertFalse(np.array_equal(indices, bootstrap_indices(150, seed=2027)))
        self.assertTrue(np.all((indices >= 0) & (indices < 150)))
        self.assertLess(len(set(indices[0])), 150)

    def test_bootstrap_pairs_identical_temperature_outputs(self):
        result, digest = paired_bootstrap(self.rows, fixture_corpus(self.rows), repetitions=20)
        repeated, repeated_digest = paired_bootstrap(self.rows, fixture_corpus(self.rows), repetitions=20)
        self.assertEqual((result, digest), (repeated, repeated_digest))
        for row in result:
            if row["estimate_type"] == "paired_difference":
                self.assertEqual((row["ci_lower"], row["ci_upper"]), (0, 0))

    def test_bootstrap_uses_corpus_scores_for_resampled_corpus(self):
        chosen = np.array([[0, 0, 1]])
        with patch("src.analyze_results.bootstrap_indices", return_value=chosen):
            results, _ = paired_bootstrap(self.rows, fixture_corpus(self.rows), repetitions=1)
        group = self.rows[:3]
        expected = corpus_scores([group[i]["translation"] for i in chosen[0]],
                                 [group[i]["reference"] for i in chosen[0]])
        for result in results:
            if result["estimate_type"] == "score":
                self.assertAlmostEqual(result["ci_lower"], expected[result["metric"]])
                self.assertEqual(result["ci_lower"], result["ci_upper"])
        for metric in ("bleu", "chrf"):
            sentence_mean = np.mean([group[i][metric] for i in chosen[0]])
            self.assertNotAlmostEqual(expected[metric], sentence_mean)

    def test_new_human_fields_are_empty_and_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "human_review.csv"
            preserve_human_review(path, self.rows[:1])
            row = read_csv(path)[0]
            self.assertEqual(row["review_status"], "pending")
            self.assertTrue(all(row[f] == "" for f in HUMAN_FIELDS[:-1]))

    def test_student_edits_preserved_exactly_and_new_rows_appended(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "human_review.csv"
            preserve_human_review(path, self.rows[:1])
            old = read_csv(path)
            old[0].update(human_adequacy_score="4", human_explanation="Student-only test fixture", review_status="reviewed")
            save_table(path, old)
            before = path.read_bytes()
            preserve_human_review(path, self.rows[:1])
            self.assertEqual(path.read_bytes(), before)
            preserve_human_review(path, self.rows[:2])
            self.assertEqual(read_csv(path)[0], old[0])
            self.assertEqual(read_csv(path)[1]["review_status"], "pending")

    def test_conflicting_review_preserved_on_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "human_review.csv"
            preserve_human_review(path, self.rows[:1])
            before = path.read_bytes()
            self.rows[0]["translation"] = "Conflicting candidate"
            with self.assertRaises(ValueError):
                preserve_human_review(path, self.rows[:1])
            self.assertEqual(path.read_bytes(), before)


class RealArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        paths = list(config.DATA_DIR.glob("*")) + [config.ROOT_DIR / "src/metrics.py"]
        for directory in (MAIN, PILOT):
            paths += list(directory.glob("*")) + list((directory / "evaluation").glob("*"))
        cls.protected = {p: sha256_file(p) for p in paths if p.is_file()}
        cls.data = load_run(MAIN)

    @classmethod
    def tearDownClass(cls):
        changed = [str(p) for p, digest in cls.protected.items() if sha256_file(p) != digest]
        if changed:
            raise AssertionError(f"Protected files changed: {changed}")

    def test_real_150_sources_and_450_records_group_correctly(self):
        ids, groups = aligned_rows(self.data["sentences"])
        self.assertEqual(len(set(ids)), 150)
        self.assertEqual(len(self.data["records"]), 450)
        for t, group in zip(config.TEMPERATURES, groups):
            self.assertEqual(len(group), 150)
            self.assertEqual({r["temperature"] for r in group}, {t})

    def test_real_diversity_counts_total_150(self):
        diversity, lengths, _ = diversity_statistics(self.data["sentences"])
        for policy in ("raw", "nfc_whitespace"):
            counts = [r["count"] for r in diversity if r["normalization"] == policy and r["statistic"] == "unique_translation_count"]
            self.assertEqual(sum(counts), 150)
            self.assertEqual(counts, [20, 57, 73])
        self.assertEqual([r["token_observations"] for r in lengths], [150]*3)

    def test_reported_main_scores_verified_from_files(self):
        expected = [(6.8781404061, 35.1955587030, 32.2224095137),
                    (6.8642024435, 35.9329311778, 32.3075168929),
                    (7.5022793319, 34.9653508102, 32.4337332250)]
        for row, values in zip(self.data["corpus"], expected):
            for metric, value in zip(METRICS, values):
                self.assertAlmostEqual(row[metric], value, places=8)

    def test_pngs_are_valid_300_dpi_and_nonempty(self):
        for name in FIGURE_NAMES:
            with self.subTest(name=name), Image.open(MAIN / "figures" / f"{name}.png") as image:
                self.assertEqual(image.format, "PNG")
                self.assertTrue(all(dpi >= 299.9 for dpi in image.info["dpi"]))
                self.assertGreater(min(image.size), 1000)
                self.assertGreater(np.asarray(image).std(), 10)
            with Image.open(MAIN / "figures" / f"{name}.png") as image:
                image.verify()

    def test_pdfs_are_nonempty_vector_documents(self):
        for name in FIGURE_NAMES:
            with self.subTest(name=name):
                contents = (MAIN / "figures" / f"{name}.pdf").read_bytes()
                self.assertTrue(contents.startswith(b"%PDF-"))
                self.assertTrue(contents.rstrip().endswith(b"%%EOF"))
                self.assertGreater(len(contents), 5000)
                self.assertNotIn(b"/Subtype /Image", contents)
                self.assertIn(b"/Type /Page", contents)

    def test_figures_use_real_artifact_provenance(self):
        manifest = read_json(MAIN / "figures/figure_manifest.json")
        self.assertEqual(manifest["main_input_hashes"], self.data["hashes"])
        for name, digest in manifest["pilot_input_hashes"].items():
            self.assertEqual(sha256_file(PILOT / name), digest)
        for name, digest in manifest["analysis_input_hashes"].items():
            if name == "analysis_summary.json":
                # Preserve the actual figure-generation input, while permitting
                # only the later student evaluation section in the current summary.
                snapshot = config.ROOT_DIR / "docs/human_evaluation_originals" / name
                self.assertEqual(sha256_file(snapshot), digest)
                current = read_json(MAIN / "analysis" / name)
                current.pop("human_evaluation", None)
                self.assertEqual(current, read_json(snapshot))
            else:
                self.assertEqual(sha256_file(MAIN / "analysis" / name), digest)
        for name, digest in manifest["output_hashes"].items():
            self.assertEqual(sha256_file(MAIN / "figures" / name), digest)

    def test_bootstrap_cache_has_correct_draw_and_input_provenance(self):
        import hashlib
        settings = read_json(MAIN / "analysis/bootstrap_settings.json")
        self.assertEqual(settings["specification"]["input_hashes"], self.data["hashes"])
        self.assertEqual(settings["resampling_indices_sha256"], hashlib.sha256(bootstrap_indices(150).astype("<i8").tobytes()).hexdigest())
        self.assertEqual(settings["results_sha256"], sha256_file(MAIN / "analysis/bootstrap_results.csv"))

    def test_candidate_records_match_original_outputs(self):
        candidates = read_csv(MAIN / "analysis/error_candidates.csv")
        indexed = {(r["sample_id"], r["temperature"]): r for r in self.data["sentences"]}
        self.assertGreaterEqual(len({r["sample_id"] for r in candidates}), 15)
        for row in candidates:
            original = indexed[(row["sample_id"], float(row["temperature"]))]
            for field in ("source", "reference", "translation"):
                self.assertEqual(row[field], original[field])
            for metric in METRICS:
                self.assertEqual(float(row[metric]), original[metric])
            self.assertEqual(row["assessment_status"], "agent_preliminary_not_human_validated")


if __name__ == "__main__":
    unittest.main()
