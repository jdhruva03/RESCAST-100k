from pathlib import Path

import yaml

from src_results.constants import ATTENTION_MAPS_ROOT_DIR, DOMAIN_PREFIXES


def load_domain_splits(filters_cfg_path: Path) -> dict:
    """
    Build a domain -> split_names mapping from config/filters.yaml using split prefixes.
    """
    with open(filters_cfg_path, "r") as f:
        cfg = yaml.safe_load(f) or {}

    all_filters = cfg.get("filters", {})
    domain_splits = {}
    for domain, prefix in DOMAIN_PREFIXES.items():
        splits = sorted([name for name in all_filters.keys() if name.startswith(prefix)])
        domain_splits[domain] = splits
    return domain_splits


def discover_attention_splits_for_scope(
    domain_splits: dict,
    task: str,
    model: str,
    train_filter: str,
) -> dict:
    """
    Discover available attention-map test splits for one scope and group them by domain.
    Falls back to a "custom" domain for split names outside configured domain prefixes.
    """
    train_scope_dir = ATTENTION_MAPS_ROOT_DIR / task / model / train_filter
    npz_files = sorted(train_scope_dir.glob("*.npz"))
    if not npz_files:
        return {}

    available_splits = [p.stem for p in npz_files]
    available_set = set(available_splits)
    scoped_splits = {}
    used_splits = set()

    for domain, splits in domain_splits.items():
        matched = [split for split in splits if split in available_set]
        if matched:
            scoped_splits[domain] = matched
            used_splits.update(matched)

    custom_splits = [split for split in available_splits if split not in used_splits]
    if custom_splits:
        scoped_splits["custom"] = custom_splits

    return scoped_splits


def discover_attention_train_filters(task: str, model: str) -> list[str]:
    """
    Discover available attention-map train filters for one (task, model) scope.
    """
    model_dir = ATTENTION_MAPS_ROOT_DIR / task / model
    if not model_dir.exists():
        return []

    return sorted([path.name for path in model_dir.iterdir() if path.is_dir()])

