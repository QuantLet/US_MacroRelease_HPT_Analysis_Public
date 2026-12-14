# Aggregate data inventory

CSV files are under **derived/aggregates/**. Table and figure dependencies are listed in [exhibits.json](exhibits.json). Table notes define the samples, units, and intervals used in the paper. Field names ending in _us are in microseconds, and _bp and _bps denote basis points. Generating the restricted intermediates listed in the exhibit index requires [authorized inputs](README.md#authorized-input-layout). The early Eurex component-count audit is under **derived/historical/**.

| File | Columns |
| --- | --- |
| annual.csv | venue, year, release, dates, active, records |
| arrival_scan.csv | sample, region, maximizing, eligible_dates, start_us, end_us, executions, dates_with_execution |
| break_model_baselines.csv | grid, model, test_events, test_event_mean_bits, test_pooled_bits, sample |
| break_model_cv.csv | grid, segments, mean_bits, paired_se_vs_best, gain_vs_best, sample |
| break_model_locations.csv | boundary, time_us, bootstrap_p025_us, bootstrap_p975_us, sample |
| break_model_scores.csv | grid, train_events, test_events, one_se_segments, best_cv_segments, breaks, test_gain_bits_per_trade, ci_low, ci_high, sample |
| calendar_recurrence.csv | period, release_dates, release_records, release_active, paired_dates, paired_release_records, paired_release_active, control_anchors, zero_control_anchors, control_records, control_active, control_max_records, control_max_dates |
| clock_audit.csv | venue, dates, min_ns, path_ns, below, below_dates |
| clock_shifts.csv | sample, venue, scope, outcome, term, model, events_available, events_with_outcome, zero_fe_removed, events_used, date_clusters, zero_outcomes, unit, status, shift_us, formula, coefficient, effect, ci_low, ci_high, p_value, fit_warnings |
| cme_early_score_diagnostic.csv | previous_retained_K, previous_pooled_bits, observed_early_pct, mixture_early_pct, acd_early_pct, early_log_score_gain |
| cme_full_80_20_amplitude_filter.csv | training_phase, mean_amplitude, retained, training_share, forecast_share |
| cme_full_80_20_component_support_0.csv | fold, phase, fold_phase, matched_shape_overlap, fold_peak_us, fold_share_pct, projected_gradient, min_ess, gradient_pass |
| cme_full_80_20_component_support_2.csv | sample, folds, events, components, cv_event_mean_bits, cv_difference_vs_best, paired_se, best_components, one_se_components |
| cme_full_80_20_component_support_3.csv | model, allowed_components, test_events, phases, weights, test_pooled_bits, test_mean_bits, paired_gain_over_frozen, ci_low, ci_high, paired_gain_over_all_reweighted, subset_ci_low, subset_ci_high |
| cme_full_80_20_modes.csv | peak_us, basin_left_us, basin_right_us, basin_mass, valley_ratio, source, coordinates, smoothing_log_sd, sample |
| cme_full_80_20_overlap.csv | phase_1, phase_2, shape_overlap, sample |
| cme_full_80_20_phases.csv | phase, training_phase, peak_linear_us, peak_log_density_us, peak_at_window_boundary, p10_us, median_us, p90_us, fitted_share_pct, expected_trades_per_event, amplitude_log_median, amplitude_log_sd, gamma_shape, gamma_power, closest_shape_phase, max_shape_overlap, share_below_0_1_pct, test_events, test_pooled_share_pct, test_event_mean_share_pct, test_share_ci_low_pct, test_share_ci_high_pct, test_assigned_trades, test_assigned_native_notional, test_assigned_mark_notional, test_assigned_gross_pnl, test_assigned_markout_bp, native_currency, sample |
| cme_full_80_20_profiles.csv | lower_us, upper_us, training_mass, heldout_mass, mixture, poisson_homogeneous, powerlaw_omori, hawkes, acd_weibull |
| cme_full_80_20_selection.csv | K, folds_converged, whole_set_grad_norm, reliable, mean_bits_per_trade, event_se, reference_k, timing_diff_vs_ref, paired_se, selected |
| common_break_boundaries.csv | venue, scope, grid, segments, boundary_order, estimate_us, bootstrap_p025_us, bootstrap_p975_us, draws |
| common_break_model_scores.csv | venue, scope, grid, model, train_events, test_events, scored_test_events, test_trades, selected_on_train, test_event_mean_bits, test_pooled_bits, pooled_density_tv, event_mean_gain_over_original, ci_low, ci_high |
| common_break_timing_profiles.csv | venue, scope, lo_us, hi_us, observed_test_density, optimized_train_density, original_cutoff_train_density |
| common_break_training_cv.csv | venue, scope, grid, segments, train_dates, cv_mean_bits, paired_se_to_best, cv_best_segments, one_se_segments |
| common_cross_series_timing_validation.csv | venue, train_series, test_series, train_events, test_events, test_events_with_trades, model, selected_training_segments, test_pooled_bits, test_event_mean_bits, event_mean_gain, ci_low, ci_high |
| control_levels.csv | cohort, offset, side, window, dates, active, records, mean_notional_m, eur_records, pooled_notional_per_trade_m, mark_dates, mean_bps |
| control_pairs.csv | comparison, unit, total_dates, dates_used, estimate, ci_low, ci_high, offset, cohort, actual_slice, control_slice |
| control_surprise.csv | sample, venue, scope, outcome, term, model, events_available, events_with_outcome, zero_fe_removed, events_used, date_clusters, zero_outcomes, unit, status, formula, coefficient, effect, ci_low, ci_high, p_value, fit_warnings, offset, window, metric |
| direction.csv | venue, sample, stratum, covered, matched, all_active, eligible_dates, active_dates, matching_direction, flat_imbalance_dates, share, ci_low, ci_high |
| early_eurex_component_sensitivity.csv | previous_k, selected_k, test_dates, test_executions, previous_retained_K, previous_pooled_bits, selected_pooled_bits |
| entry_markouts.csv | venue, scope, window, dates, active, records, notional_m, gross_pnl_k, marked_records, marked_dates, marked_notional_m, equal_date_bps, pooled_bps, pooled_ci_low, pooled_ci_high, complete_dates, complete_mean_bps |
| entry_sensitivity.csv | comparison, unit, total_dates, dates_used, estimate, ci_low, ci_high, venue, scope, cutoff, pooled_early, pooled_later |
| eurex_before_2021_amplitude_filter.csv | training_phase, mean_amplitude, retained, training_share, forecast_share |
| eurex_before_2021_component_support_0.csv | fold, phase, fold_phase, matched_shape_overlap, fold_peak_us, fold_share_pct, projected_gradient, min_ess, gradient_pass |
| eurex_before_2021_component_support_2.csv | sample, folds, events, components, cv_event_mean_bits, cv_difference_vs_best, paired_se, best_components, one_se_components |
| eurex_before_2021_component_support_3.csv | model, allowed_components, test_events, phases, weights, test_pooled_bits, test_mean_bits, paired_gain_over_frozen, ci_low, ci_high, paired_gain_over_all_reweighted, subset_ci_low, subset_ci_high |
| eurex_before_2021_modes.csv | peak_us, basin_left_us, basin_right_us, basin_mass, valley_ratio, source, coordinates, smoothing_log_sd, sample |
| eurex_before_2021_overlap.csv | phase_1, phase_2, shape_overlap, sample |
| eurex_before_2021_phases.csv | phase, training_phase, peak_linear_us, peak_log_density_us, peak_at_window_boundary, p10_us, median_us, p90_us, fitted_share_pct, expected_trades_per_event, amplitude_log_median, amplitude_log_sd, gamma_shape, gamma_power, closest_shape_phase, max_shape_overlap, share_below_0_1_pct, test_events, test_pooled_share_pct, test_event_mean_share_pct, test_share_ci_low_pct, test_share_ci_high_pct, test_assigned_trades, test_assigned_native_notional, test_assigned_mark_notional, test_assigned_gross_pnl, test_assigned_markout_bp, native_currency, sample |
| eurex_before_2021_profiles.csv | lower_us, upper_us, training_mass, heldout_mass, mixture, poisson_homogeneous, powerlaw_omori, hawkes, acd_weibull |
| eurex_from_2021_amplitude_filter.csv | training_phase, mean_amplitude, retained, training_share, forecast_share |
| eurex_from_2021_component_support_0.csv | fold, phase, fold_phase, matched_shape_overlap, fold_peak_us, fold_share_pct, projected_gradient, min_ess, gradient_pass |
| eurex_from_2021_component_support_2.csv | sample, folds, events, components, cv_event_mean_bits, cv_difference_vs_best, paired_se, best_components, one_se_components |
| eurex_from_2021_component_support_3.csv | model, allowed_components, test_events, phases, weights, test_pooled_bits, test_mean_bits, paired_gain_over_frozen, ci_low, ci_high, paired_gain_over_all_reweighted, subset_ci_low, subset_ci_high |
| eurex_from_2021_modes.csv | peak_us, basin_left_us, basin_right_us, basin_mass, valley_ratio, source, coordinates, smoothing_log_sd, sample |
| eurex_from_2021_overlap.csv | phase_1, phase_2, shape_overlap, sample |
| eurex_from_2021_phases.csv | phase, training_phase, peak_linear_us, peak_log_density_us, peak_at_window_boundary, p10_us, median_us, p90_us, fitted_share_pct, expected_trades_per_event, amplitude_log_median, amplitude_log_sd, gamma_shape, gamma_power, closest_shape_phase, max_shape_overlap, share_below_0_1_pct, test_events, test_pooled_share_pct, test_event_mean_share_pct, test_share_ci_low_pct, test_share_ci_high_pct, test_assigned_trades, test_assigned_native_notional, test_assigned_mark_notional, test_assigned_gross_pnl, test_assigned_markout_bp, native_currency, sample |
| eurex_from_2021_profiles.csv | lower_us, upper_us, training_mass, heldout_mass, mixture, poisson_homogeneous, powerlaw_omori, hawkes, acd_weibull, fixed_K7_sensitivity |
| eurex_from_2021_selection.csv | K, folds_converged, whole_set_grad_norm, reliable, mean_bits_per_trade, event_se, reference_k, timing_diff_vs_ref, paired_se, selected |
| fit_diagnostics.csv | sample, K, retained_K, period, venue, test_start, train_events, test_events, train_trades, test_trades, training_converged, training_grad_norm, training_warnings, training_min_ess, passes_cv_reliability_gate, fixed_candidate, rapid, refresh_converged, min_hessian_eigenvalue, phi, engine_converged |
| group_levels.csv | venue, scope, active, count_10us, count_100us, count_100ms, notional_100us, notional_100ms |
| historical_price_sign.csv | sample, venue, scope, outcome, term, model, events_available, events_with_outcome, zero_fe_removed, events_used, date_clusters, zero_outcomes, unit, status, traded_price_start, horizon_us, formula, coefficient, effect, ci_low, ci_high, p_value, fit_warnings |
| late_contrasts.csv | comparison, unit, total_dates, dates_used, estimate, ci_low, ci_high, venue, scope, metric, offset, actual_level, control_level |
| late_eurex_profiles.csv | group, outcome, release_dates, lower_ms, upper_ms, mean_per_release, ci_low, ci_high |
| late_search.csv | group, metric, release_dates, design, left_window_ms, peak_window_ms, right_window_ms, highest_sample_bin_ms, bootstrap_frequency_of_highest_bin, peak_minus_left, left_simultaneous_low, left_simultaneous_high, peak_minus_right, right_simultaneous_low, right_simultaneous_high, min_t, p_adjusted_within_profile, p_adjusted_across_group_outcomes |
| legacy_price_continuation.csv | venue, partition, observations, release_dates, rmse_bp, r2, slope, slope_ci_low, slope_ci_high, intercept, intercept_ci_low, intercept_ci_high |
| mirrored.csv | comparison, unit, total_dates, dates_used, estimate, ci_low, ci_high, venue, window, pre_records, post_records, pre_dates, post_dates |
| paired_outcomes.csv | comparison, unit, total_dates, dates_used, estimate, ci_low, ci_high, venue, scope, outcome |
| prepost.csv | comparison, unit, total_dates, dates_used, estimate, ci_low, ci_high, venue, pre, post |
| price_continuation.csv | venue, scope, early_end_us, initial_price_anchor, holdout_start, train_dates, test_dates, train_contract_rows, test_contract_rows, train_zero_initial, test_zero_initial, status, train_slope, train_slope_ci_low, train_slope_ci_high, holdout_association, holdout_slope_ci_low, holdout_slope_ci_high, model_rmse_bp, baseline_rmse_bp, oos_r2_pct, oos_r2_ci_low_pct, oos_r2_ci_high_pct |
| rank_blocks.csv | rank_start, mean_gross_markout, mean_markout_bp, marked_fills, mean_notional, notional_fills, venue, currency, rank_end |
| rank_profile.csv | rank, mean, n, low, high, venue, metric, median |
| ranking.csv | rank, product, notional_eur, executions, selected |
| release_comparisons.csv | sample, venue, scope, outcome, term, model, events_available, events_with_outcome, zero_fe_removed, events_used, date_clusters, zero_outcomes, unit, status, formula, coefficient, effect, ci_low, ci_high, p_value, fit_warnings |
| release_levels.csv | venue, release, releases, matched, nonzero, active_pre, active_10us, active_100us, active_late, active_1ms, active_late1ms, active_1to10, active_10to100, active_100ms, count_pre, count_10us, count_100us, count_late, count_1ms, count_late1ms, count_1to10, count_10to100, count_100ms, notional_m, mean_markout_bps, marked_dates |
| signed_flow.csv | sample, venue, scope, outcome, term, model, events_available, events_with_outcome, zero_fe_removed, events_used, date_clusters, zero_outcomes, unit, status, formula, coefficient, effect, ci_low, ci_high, p_value, fit_warnings, family, window, shift_us, control, active_dates, period, active_only |
| surprise_bins.csv | bin, mean, n, venue, measure |
| surprise_groups.csv | sample, venue, scope, outcome, term, model, events_available, events_with_outcome, zero_fe_removed, events_used, date_clusters, zero_outcomes, unit, status, formula, coefficient, effect, ci_low, ci_high, p_value, fit_warnings |
| surprise_primary.csv | sample, venue, scope, outcome, term, model, events_available, events_with_outcome, zero_fe_removed, events_used, date_clusters, zero_outcomes, unit, status, formula, coefficient, effect, ci_low, ci_high, p_value, fit_warnings, holm_p |
| surprise_robustness.csv | sample, venue, scope, outcome, term, model, events_available, events_with_outcome, zero_fe_removed, events_used, date_clusters, zero_outcomes, unit, status, formula, coefficient, effect, ci_low, ci_high, p_value, fit_warnings |
| timing_poisson_gains.csv | sample, model, gain, ci_low, ci_high |
| timing_scores.csv | sample, model, key, pooled, event_mean, tv, mixture_gain, ci_low, ci_high, test_dates, test_releases, test_executions, zero_bins_occupied |
| timing_sensitivity.csv | sample, K, fitted_K, pooled, event_mean, tv, gain_vs_selected, ci_low, ci_high, test_dates, test_executions, training_grad_norm, training_min_ess, training_warnings, engine_converged, refresh_converged |

## Cross-venue transmission aggregates

- \`direction_results.csv\` gives sign-agreement counts and date denominators by CME horizon, Eurex window, and notional convention. The manuscript table uses \`eur_notional\`. It includes the full eligible comparison, the opposite early Eurex flow subset, and the no-early-Eurex-trade subset.
- \`lag_139_results.csv\` gives aggregate lag shares, relative excess, nominal and scan-adjusted p-values, date coverage, permutation design, and seed for the 139 jointly active equity releases. Dates without a qualifying pair contribute zero pairs.
- \`distributed_lag_results.csv\` gives cluster-robust joint tests over lags from 1 to 60 ms and sample sizes for the count models. \`distributed_lag_curve.csv\` gives the estimated effects and 95% simultaneous confidence bands by lag. No row identifies a release or an execution.
