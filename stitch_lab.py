"""STITCH census: what the abstract's numbers do and do not pin down.

Source: arXiv:2612.47830 (Fofadiya, Fofadiya, Jain, Tiwari; submitted
30 Dec 2026), official arXiv abstract only. The original system was not
run here. All arithmetic is exact (Fraction) unless a function says
otherwise.
"""
from fractions import Fraction
import math
from statistics import NormalDist

# --- Printed in the abstract -------------------------------------------------
EPISODES = 12_000            # simulated AgentSlips episodes
DOMAINS = 4
ERROR_TYPES = 9
AUROC = Fraction("0.975")    # STITCH alone, simulated errors
AUROC_FUSED = Fraction("0.982")
SCHEMA_GAIN_UP_TO = Fraction("0.20")   # held-out-domain AUROC, "up to"
SUCCESS_BEFORE_PCT = Fraction("64.1")  # closed loop, before alarms
SUCCESS_AFTER_PCT = Fraction("77.6")
WHO_WHEN_PCT = Fraction("39.9")        # decisive-step localisation
GPT4O_AT_MOST_PCT = Fraction("16.6")   # zero-shot GPT-4o, "at most"
TRAIL_JOINT = Fraction("0.211")        # joint location-category accuracy
GEMINI_JOINT = Fraction("0.183")       # Gemini-2.5-Pro
# Not printed: train/test split, steps per episode, error prevalence,
# denominators for every rate above, conformal false-alarm level or
# calibration size, exact parameter count ("sub-million"), latency/cost,
# per-domain/per-type results, confidence intervals or seeds.


def episodes_per_domain_if_balanced():
    return Fraction(EPISODES, DOMAINS)


def episodes_per_error_type_if_balanced():
    return Fraction(EPISODES, ERROR_TYPES)


def episodes_per_cell_if_balanced():
    """Per (domain, error type) cell under full balance: not an integer."""
    return Fraction(EPISODES, DOMAINS * ERROR_TYPES)


def auroc_gap_closed_share():
    """Share of the remaining AUROC gap to 1.0 that fusion closes."""
    return (AUROC_FUSED - AUROC) / (1 - AUROC)


def auroc_gain_rounding_bounds():
    """True fused-minus-alone gain compatible with 3-decimal rounding."""
    half = Fraction(1, 2000)
    return (AUROC_FUSED - half) - (AUROC + half), (AUROC_FUSED + half) - (AUROC - half)


def schema_gain_baseline_ceiling():
    """A +0.20 AUROC gain needs a baseline at or below this value."""
    return 1 - SCHEMA_GAIN_UP_TO


def success_gain_points():
    return SUCCESS_AFTER_PCT - SUCCESS_BEFORE_PCT


def failure_reduction_share():
    """Share of closed-loop failures removed, from the printed rates."""
    before = 100 - SUCCESS_BEFORE_PCT
    after = 100 - SUCCESS_AFTER_PCT
    return (before - after) / before


def who_when_ratio_floor():
    """39.9 / 16.6; a floor, because GPT-4o is 'at most' 16.6%."""
    return WHO_WHEN_PCT / GPT4O_AT_MOST_PCT


def trail_ratio():
    return TRAIL_JOINT / GEMINI_JOINT


def smallest_denominator_pct(pct, decimals=1, max_n=5000):
    """Smallest n with some k/n rounding (half-up) to the printed percent."""
    half = Fraction(1, 2 * 10 ** decimals)
    for n in range(1, max_n + 1):
        k = math.ceil((pct - half) * n / 100)
        if 0 <= k <= n and pct - half <= Fraction(k, n) * 100 < pct + half:
            return k, n
    return None


def smallest_joint_denominator_pct(pcts, decimals=1, max_n=5000):
    """Smallest shared n compatible with every printed percent at once."""
    half = Fraction(1, 2 * 10 ** decimals)
    for n in range(1, max_n + 1):
        ks = []
        for pct in pcts:
            k = math.ceil((pct - half) * n / 100)
            if not (0 <= k <= n and pct - half <= Fraction(k, n) * 100 < pct + half):
                break
            ks.append(k)
        else:
            return ks, n
    return None


def smallest_joint_denominator_unit(values, decimals=3, max_n=5000):
    """Same, for rates printed as fractions (0.211), not percents."""
    return smallest_joint_denominator_pct(
        [v * 100 for v in values], decimals=decimals - 2, max_n=max_n)


def wilson_interval_pct(k, n, z=1.959964):
    """95% Wilson interval for k/n, in percent (illustrative)."""
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half) * 100, (centre + half) * 100


def binormal_tpr_at_fpr(auroc, fpr):
    """Illustrative only: TPR at a given FPR under an equal-variance
    binormal ROC model. The abstract prints no ROC curve or operating
    point, so AUROC alone does not fix alarm precision or recall."""
    nd = NormalDist()
    d_prime = math.sqrt(2) * nd.inv_cdf(float(auroc))
    return nd.cdf(d_prime - nd.inv_cdf(1 - fpr))
