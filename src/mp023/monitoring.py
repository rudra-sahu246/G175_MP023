import numpy as np
import pandas as pd


def psi(reference, later, bins=10, epsilon=1e-6):
    """Compare distributions using reference quantiles and open-ended bins."""
    ref = reference.to_numpy(dtype=float, na_value=np.nan)
    current = later.to_numpy(dtype=float, na_value=np.nan)
    ref = ref[np.isfinite(ref)]
    current = current[np.isfinite(current)]
    if not len(ref) or not len(current):
        raise ValueError("PSI requires finite observations in both samples")

    cutoffs = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    if ref.min() == ref.max():
        cutoffs = np.array([ref[0], np.nextafter(ref[0], np.inf)])
    edges = np.r_[-np.inf, cutoffs, np.inf]
    ref_counts = np.histogram(ref, bins=edges)[0]
    later_counts = np.histogram(current, bins=edges)[0]
    ref_proportions = ref_counts / len(ref)
    later_proportions = later_counts / len(current)
    p = np.where(ref_counts == 0, epsilon, ref_proportions)
    q = np.where(later_counts == 0, epsilon, later_proportions)
    return {
        "psi": float(np.sum((q - p) * np.log(q / p))),
        "edges": [None, *cutoffs.tolist(), None],
        "effective_bins": len(ref_counts),
        "reference_counts": ref_counts.tolist(),
        "later_counts": later_counts.tolist(),
        "reference_proportions": ref_proportions.tolist(),
        "later_proportions": later_proportions.tolist(),
        "reference_missing_or_nonfinite": len(reference) - len(ref),
        "later_missing_or_nonfinite": len(later) - len(current),
    }


def zone_errors(later, target, predictions):
    errors = pd.DataFrame({
        "zone": later["zone"],
        "absolute_error": np.abs(later[target].to_numpy() - predictions),
    })
    return (
        errors.groupby("zone")["absolute_error"]
        .agg(mae="mean", count="size")
        .to_dict(orient="index")
    )
