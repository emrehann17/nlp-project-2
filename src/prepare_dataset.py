"""Prepare deterministic development/test samples without running inference."""

import argparse
import csv
import hashlib
import json
import platform
import random
import sys
from collections import Counter
from importlib.metadata import version

from src import config

# Import after config so Hugging Face uses the project-local cache.
from datasets import load_dataset, load_dataset_builder
from huggingface_hub import HfApi


def sha256_file(path):
    """Hash the exact bytes written to disk."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_whitespace(text):
    """Collapse whitespace without changing spelling, punctuation, or case."""
    return " ".join(text.split())


def filter_rows(dataset, excluded_sources=()):
    """Keep the first eligible occurrence of each exact normalized source."""
    seen = set()
    excluded = set(excluded_sources)
    rows = []
    counts = Counter({"input": len(dataset)})
    for index, item in enumerate(dataset):
        translation = item.get("translation")
        if not isinstance(translation, dict) or not {"en", "tr"} <= translation.keys():
            raise ValueError(f"Invalid translation schema at dataset_index={index}")
        source, reference = translation["en"], translation["tr"]
        if source is None or reference is None:
            counts["empty"] += 1
            continue
        if not isinstance(source, str) or not isinstance(reference, str):
            raise ValueError(f"Non-string translation at dataset_index={index}")
        source, reference = map(normalize_whitespace, (source, reference))
        if not source or not reference:
            counts["empty"] += 1
        elif not 5 <= len(source.split()) <= 25:
            counts["source_length"] += 1
        elif not 3 <= len(reference.split()) <= 30:
            counts["reference_length"] += 1
        elif source in seen:
            counts["duplicate_source"] += 1
        elif source in excluded:
            counts["development_overlap"] += 1
        else:
            seen.add(source)
            rows.append({"dataset_index": index, "source": source, "reference": reference})
    counts["eligible"] = len(rows)
    return rows, dict(counts)


def select_rows(rows, size, prefix):
    """Sample without replacement with a separate seeded RNG for each split."""
    if len(rows) < size:
        raise ValueError(f"Need {size} {prefix} rows; only {len(rows)} are eligible")
    selected = random.Random(config.SEED).sample(rows, size)
    return [dict(sample_id=f"{prefix}_{i:03d}", **row)
            for i, row in enumerate(selected, start=1)]


def validate_rows(rows, size, prefix):
    """Validate the serialized sample contract, including unique sources."""
    if len(rows) != size:
        raise ValueError(f"{prefix}: expected {size} rows, got {len(rows)}")
    sources, indices = set(), set()
    for i, row in enumerate(rows, start=1):
        if set(row) != set(config.CSV_FIELDS) or row["sample_id"] != f"{prefix}_{i:03d}":
            raise ValueError(f"{prefix}: invalid fields or sample_id at row {i}")
        index = int(row["dataset_index"])
        if index < 0 or index in indices:
            raise ValueError(f"{prefix}: invalid or duplicate dataset_index")
        indices.add(index)
        for field, lower, upper in (("source", 5, 25), ("reference", 3, 30)):
            value = row[field]
            if not isinstance(value, str) or value != normalize_whitespace(value):
                raise ValueError(f"{prefix}: invalid {field} at row {i}")
            if not lower <= len(value.split()) <= upper:
                raise ValueError(f"{prefix}: invalid {field} length at row {i}")
        if row["source"] in sources:
            raise ValueError(f"{prefix}: duplicate source at row {i}")
        sources.add(row["source"])
    return sources


def validate_saved_dataset():
    """Verify both CSVs and hashes; return only development rows for the pilot."""
    metadata = json.loads((config.DATA_DIR / "dataset_metadata.json").read_text())
    if (metadata["dataset_name"], metadata["configuration"], metadata["seed"]) != (
        config.DATASET_NAME, config.DATASET_CONFIG, config.SEED
    ):
        raise ValueError("Dataset metadata does not match the experiment")
    datasets = {}
    sources = {}
    for filename, size, prefix, split in (
        ("dev_20.csv", config.DEV_SIZE, "dev", "validation"),
        ("test_150.csv", config.TEST_SIZE, "test", "test"),
    ):
        path = config.DATA_DIR / filename
        info = metadata["files"][filename]
        if info["sha256"] != sha256_file(path):
            raise ValueError(f"SHA-256 mismatch: {filename}")
        if info["split"] != split or info["sample_count"] != size:
            raise ValueError(f"Invalid file metadata: {filename}")
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != config.CSV_FIELDS:
                raise ValueError(f"Invalid CSV columns: {filename}")
            datasets[prefix] = list(reader)
        sources[prefix] = validate_rows(datasets[prefix], size, prefix)
    if sources["dev"] & sources["test"]:
        raise ValueError("Development/test source overlap")
    return datasets["dev"]


def prepare(revision=None):
    """Inspect the pinned repository, load two splits, then sample and save."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    metadata_path = config.DATA_DIR / "dataset_metadata.json"
    if revision is None and metadata_path.exists():
        revision = json.loads(metadata_path.read_text())["revision"]
    repo = HfApi().dataset_info(config.DATASET_NAME, revision=revision or "main", timeout=30)
    if not repo.sha:
        raise ValueError("The dataset repository did not provide an immutable revision")
    builder = load_dataset_builder(
        config.DATASET_NAME, name=config.DATASET_CONFIG, revision=repo.sha,
        cache_dir=str(config.CACHE_DIR / "datasets"),
    )
    split_info = builder.info.splits
    if not split_info or not {"validation", "test"} <= split_info.keys():
        raise ValueError(f"Required splits unavailable: {split_info}")
    features = builder.info.features
    if features is None or "translation" not in features:
        raise ValueError(f"Missing translation column: {features}")
    if set(getattr(features["translation"], "languages", ())) != {"en", "tr"}:
        raise ValueError(f"Unexpected translation languages: {features}")
    print(f"Verified revision={repo.sha}, splits={list(split_info)}, features={features}", flush=True)
    # Restrict data_files as well as splits to avoid downloading/preparing train.
    data_files = {name: builder.config.data_files[name] for name in ("validation", "test")}
    dataset = load_dataset(
        config.DATASET_NAME, name=config.DATASET_CONFIG, revision=repo.sha,
        data_files=data_files, cache_dir=str(config.CACHE_DIR / "datasets"),
    )
    for name in ("validation", "test"):
        if len(dataset[name]) != split_info[name].num_examples:
            raise ValueError(f"Loaded split size differs from repository metadata: {name}")
    dev_candidates, dev_counts = filter_rows(dataset["validation"])
    dev = select_rows(dev_candidates, config.DEV_SIZE, "dev")
    test_candidates, test_counts = filter_rows(dataset["test"], (r["source"] for r in dev))
    test = select_rows(test_candidates, config.TEST_SIZE, "test")
    if validate_rows(dev, config.DEV_SIZE, "dev") & validate_rows(test, config.TEST_SIZE, "test"):
        raise ValueError("Development/test overlap after selection")
    metadata = {
        "dataset_name": config.DATASET_NAME, "configuration": config.DATASET_CONFIG,
        "revision": repo.sha, "seed": config.SEED,
        "source_language": "en", "target_language": "tr",
        "available_splits": {name: info.num_examples for name, info in split_info.items()},
        "features": features.to_dict(),
        "selection": "random.Random(42).sample; independent RNG per split; dev selected first",
        "dataset_index": "Zero-based index in the original split, before filtering",
        "filter_rules": {
            "empty": "Remove null, empty, or whitespace-only source/reference",
            "word_count": "Whitespace-delimited tokens after str.split normalization",
            "source_words_inclusive": [5, 25], "reference_words_inclusive": [3, 30],
            "whitespace": "Join str.split() with one ASCII space; no other edits",
            "duplicates": "Exact case-sensitive normalized source; first eligible occurrence",
            "cross_split": "Exclude selected development sources from test candidates",
            "content_selection": "No difficulty, topic, or translation-quality filtering",
        },
        "filter_counts": {"validation": dev_counts, "test": test_counts},
        "environment": {"python": platform.python_version(), **{
            name: version(name) for name in ("datasets", "huggingface-hub", "requests")
        }},
        "files": {},
    }
    # Stage both files first; publish metadata last so interrupted writes fail hash validation.
    for filename, rows, split in (("dev_20.csv", dev, "validation"), ("test_150.csv", test, "test")):
        path = config.DATA_DIR / filename
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=config.CSV_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        metadata["files"][filename] = {
            "split": split, "sample_count": len(rows), "sha256": sha256_file(temporary),
            "dataset_indices": [r["dataset_index"] for r in rows],
        }
    for filename in metadata["files"]:
        path = config.DATA_DIR / filename
        path.with_suffix(".csv.tmp").replace(path)
    temporary = metadata_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(metadata_path)
    validate_saved_dataset()
    (config.DATA_DIR / "preparation_error.json").unlink(missing_ok=True)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print("First five development pairs:")
    for row in dev[:5]:
        print(json.dumps(row, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", help="Explicit dataset commit; otherwise reuse metadata or resolve main")
    parser.add_argument("--validate-only", action="store_true", help="Validate existing CSVs and hashes offline")
    args = parser.parse_args()
    try:
        if args.validate_only:
            validate_saved_dataset()
            print("Validated: 20 development rows, 150 test rows, no overlap, all references present.")
        else:
            prepare(args.revision)
        return 0
    except Exception as exc:
        error = {"status": "failed", "operation": "validate" if args.validate_only else "prepare",
                 "error": f"{type(exc).__name__}: {exc}"}
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        (config.DATA_DIR / "preparation_error.json").write_text(
            json.dumps(error, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(error["error"], file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
