"""Relative trajectory matching for HNEI with a few labeled reference batteries.

Use simultaneous measurements to reduce the effect of capacity rebounds at
similar ages. Only completed cycles enter a query. Reference trajectories
through the measured 80% crossing are available for calibration.
"""
import numpy as np


def _match(query, reference, life, issue):
    # Align the reference and query on raw cycle numbers. Estimate both a
    # sustained offset at the start and a recent shift relative to that offset.
    x, y = query[query[:, 0] < life].T
    residual = y - np.interp(x, reference[:, 0], reference[:, 1])
    start = np.median(residual[:10])
    recent = np.median(residual[-15:])
    ref_age, ref_level = np.median(reference[:10], axis=0)
    rate = (ref_level - 80.) / (life - ref_age)
    # Part of the initial gap may be a persistent difference in calibration.
    # Discount half of it early on. Trust the absolute level near crossing.
    discount = .5 * (1. - np.exp(-((life - x[-1]) / 50.) ** 2))
    remaining = life - issue + (recent - discount * start) / rate
    # If the reference has little future history left, fall back to the
    # query's own reserve at the reference's average rate.
    local = np.median((query[-5:, 1] - 80.) / rate + query[-5:, 0] - issue)
    trust = np.clip((life - issue) / 20., 0., 1.)
    return -.5 * (start / .5) ** 2, local + trust * (remaining - local)


def predict(histories, support, queries):
    """Return RUL in query order. Support maps independent cells to EOL."""
    queries = list(queries)
    if not support or any(c in support or issue < 50 for c, issue in queries):
        raise ValueError("Need independent references and queries starting at cycle 50")
    arrays = {c: histories[c][["raw_cycle", "observed_soh_pct"]].to_numpy(float)
              for c in set(support).union(c for c, _ in queries)}
    bank = [(arrays[c][arrays[c][:, 0] <= life], life) for c, life in support.items()]
    results = []
    for c, issue in queries:
        prefix = arrays[c][arrays[c][:, 0] < issue]
        logits, horizons = np.array([_match(prefix, ref, life, issue) for ref, life in bank]).T
        weights = np.exp(logits - logits.max())
        results.append(np.average(horizons, weights=weights))
    return np.maximum(results, 0.)
