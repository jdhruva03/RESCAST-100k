from importlib import import_module


_EXPORTS = {
    "aggregate_domain_metrics": ("src_results.metrics_io", "aggregate_domain_metrics"),
    "collect_domain_metrics": ("src_results.metrics_io", "collect_domain_metrics"),
    "create_all_domain_heatmap_pdfs": ("src_results.domain_heatmaps", "create_all_domain_heatmap_pdfs"),
    "create_attention_head_pdfs": ("src_results.attention_plotting", "create_attention_head_pdfs"),
    "create_domain_heatmap_pdf": ("src_results.domain_heatmaps", "create_domain_heatmap_pdf"),
    "create_state_map": ("src_results.state_maps", "create_state_map"),
    "discover_attention_splits_for_scope": ("src_results.domain_splits", "discover_attention_splits_for_scope"),
    "discover_attention_train_filters": ("src_results.domain_splits", "discover_attention_train_filters"),
    "load_domain_splits": ("src_results.domain_splits", "load_domain_splits"),
    "load_metrics_data": ("src_results.metrics_io", "load_metrics_data"),
    "run_real_data_evaluation_and_print_tables": ("src_results.real_data_eval", "run_real_data_evaluation_and_print_tables"),
    "compare_real_vs_synth_distributions": ("src_results.real_vs_synth_dist", "compare_real_vs_synth_distributions"),
    "run_dwba_results_analysis": ("src_results.dwba_analysis", "run_dwba_results_analysis"),
    "run_model_competition": ("src_results.model_competition", "run_model_competition"),
    "save_domain_metric_summaries": ("src_results.metrics_io", "save_domain_metric_summaries"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
