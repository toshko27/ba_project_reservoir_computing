"""Readout variants and ranking for saved classification configurations."""

# Family order determines MIT sweep order. Within a family, ties go to the first variant.
READOUT_FAMILIES = {
    "linear": ("linear", "linear_unscaled"),
    "rf": ("rf",),
    "svm": ("svm_scaled", "svm_unscaled"),
}
READOUT_KEYS = {
    "linear": ("beta",),
    "svm": ("C",),
    "rf": ("n_estimators", "max_depth", "min_samples_leaf"),
}
READOUT_SPECIFIC_KEYS = {
    variant: keys
    for family, keys in READOUT_KEYS.items()
    for variant in READOUT_FAMILIES[family]
}
READOUT_CHOICES = tuple(READOUT_SPECIFIC_KEYS)
READOUT_COLUMNS = tuple(key for keys in READOUT_KEYS.values() for key in keys)
COMPARISON_GROUPS = {
    variant: variants
    for variants in READOUT_FAMILIES.values()
    if len(variants) == 2
    for variant in variants
}


def readout_family(readout):
    return next(
        family for family, variants in READOUT_FAMILIES.items() if readout in variants
    )


def choose_f1_readout(configs, requested, group):
    """Choose a variant for a CSV group, using an empty tuple for readout-only."""
    if requested == "rf":
        return requested
    return max(
        COMPARISON_GROUPS[requested],
        key=lambda name: float(configs[(name, *group)]["mean_val_f1"]),
    )


def compare_variants(readout, left_row, right_row, metric):
    """Return the winning variant and score for two rows in family order."""
    left, right = COMPARISON_GROUPS[readout]
    left_score = float(left_row[metric])
    right_score = float(right_row[metric])
    return (left, left_score) if left_score >= right_score else (right, right_score)
