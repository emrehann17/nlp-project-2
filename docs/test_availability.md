# Offline test availability

The publication selector runs 48 archive-independent tests. It does not silently skip failures or claim full-suite success.
The following 54 original tests are not run by that selector. Missing source modules and missing evidence are distinct limitations.

## test_experiment.py / MainExperimentTests (16)

Needs selected CSVs, pinned metadata and complete pilot artifacts

- `test_plan_has_450_unique_pairs`
- `test_six_permutations_are_balanced`
- `test_order_is_deterministic_and_seed_separate`
- `test_frozen_requests_and_no_references`
- `test_changed_generation_parameter_rejected`
- `test_pinned_dataset_hash_rejected`
- `test_missing_main_record`
- `test_duplicate_main_record`
- `test_wrong_main_reference`
- `test_preflight_blocks_all_inference`
- `test_warmup_failure_and_unique_directories`
- `test_interruption_retains_flushed_records`
- `test_full_mock_run_and_evaluation_with_failure`
- `test_mean_and_aggregate_rates_differ`
- `test_pilot_backward_compatibility_and_original_files_unchanged`
- `test_metric_signatures_remain_exact`

## test_analysis.py / RealArtifactTests (8)

Needs full main/pilot artifacts, historical snapshots and figure provenance

- `test_real_150_sources_and_450_records_group_correctly`
- `test_real_diversity_counts_total_150`
- `test_reported_main_scores_verified_from_files`
- `test_pngs_are_valid_300_dpi_and_nonempty`
- `test_pdfs_are_nonempty_vector_documents`
- `test_figures_use_real_artifact_provenance`
- `test_bootstrap_cache_has_correct_draw_and_input_provenance`
- `test_candidate_records_match_original_outputs`

## test_defense.py / DefenseTests (23)

Module withheld due held fragment assertion; needs datasets/cache, canonical runs and historical manifests

- `test_seed_plan_40_unique_measurements_and_repeat_labels`
- `test_seed_payload_changes_only_temperature_and_seed`
- `test_default_seed_and_config_remain_42`
- `test_ablation_exact_source_diff_and_10_measurements`
- `test_ablation_changes_only_system_message`
- `test_comparison_same_first_five_at_two_temperatures`
- `test_live_metrics_reuse_corpus_not_sentence_mean`
- `test_failure_scores_empty_but_preserves_original`
- `test_unseen_actual_selected_and_local_cache`
- `test_overlap_checker_detects_whitespace_case_variants`
- `test_unseen_has_no_references_or_scores`
- `test_seed_runner_separate_warmup_and_all_attempts`
- `test_cross_seed_does_not_double_count_seed42`
- `test_failed_outputs_do_not_count_as_matching_translations`
- `test_ablation_runner_and_analysis`
- `test_preflight_failure_produces_no_fake_measurements`
- `test_warmup_failure_blocks_measured_requests`
- `test_unique_run_directories`
- `test_real_recorded_disagreement_scores_and_ngrams`
- `test_recorded_demo_never_calls_live_inference`
- `test_live_comparison_mocked_end_to_end`
- `test_live_flag_keeps_recorded_and_fresh_outputs_separate`
- `test_main_data_metrics_and_human_review_hashes_unchanged`

## test_human_evaluation.py / HumanEvaluationTests (7)

Module withheld because it embeds original student comments; needs private reviews and snapshots

- `test_student_decisions_and_pending_rows_preserved`
- `test_summary_matches_csv_and_requested_totals`
- `test_english_translations_keep_original_comments_separate`
- `test_summary_recalculates_changed_fixture_score`
- `test_summary_rejects_changed_source_evidence`
- `test_full_analysis_rerun_preserves_reviews_and_uses_bootstrap_cache`
- `test_frozen_artifacts_match_pre_finalization_hashes`

The private full-suite run after the CLI revision executed 102 tests and reported two historical hash subtest failures plus one teardown error. Those assertions and historical manifests remain unchanged.
