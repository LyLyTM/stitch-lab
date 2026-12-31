"""Print the census tables for the STITCH abstract (arXiv:2612.47830)."""
import stitch_lab as s


def main():
    print("== 1. AgentSlips balance ==")
    print(f"episodes {s.EPISODES}, domains {s.DOMAINS}, error types {s.ERROR_TYPES}")
    print(f"per domain if balanced: {s.episodes_per_domain_if_balanced()}")
    print(f"per error type if balanced: {s.episodes_per_error_type_if_balanced()}"
          f" = {float(s.episodes_per_error_type_if_balanced()):.2f} (not integer)")
    print(f"per (domain,type) cell: {s.episodes_per_cell_if_balanced()}"
          f" = {float(s.episodes_per_cell_if_balanced()):.2f} (not integer)")

    print("\n== 2. AUROC and fusion ==")
    print(f"alone {float(s.AUROC):.3f} -> fused {float(s.AUROC_FUSED):.3f}"
          f" (+{float(s.AUROC_FUSED - s.AUROC):.3f}, closes"
          f" {float(s.auroc_gap_closed_share()) * 100:.1f}% of remaining gap)")
    lo, hi = s.auroc_gain_rounding_bounds()
    print(f"rounding-compatible true gain: [{float(lo):.3f}, {float(hi):.3f}]")
    for fpr in (0.001, 0.01, 0.05):
        print(f"binormal illustration FPR {fpr:.1%}: TPR alone"
              f" {s.binormal_tpr_at_fpr(s.AUROC, fpr):.1%}, fused"
              f" {s.binormal_tpr_at_fpr(s.AUROC_FUSED, fpr):.1%}")

    print("\n== 3. Schema-agnostic 'up to +0.20' ==")
    print(f"baseline ceiling for a +0.20 gain: {float(s.schema_gain_baseline_ceiling()):.2f}")
    print("mean over held-out domains not printed; 'up to' is a maximum")

    print("\n== 4. Closed loop 64.1% -> 77.6% ==")
    print(f"gain {float(s.success_gain_points()):.1f} points, failure"
          f" 35.9% -> 22.4% (-{float(s.failure_reduction_share()) * 100:.1f}% of failures)")
    ks, n = s.smallest_joint_denominator_pct(
        [s.SUCCESS_BEFORE_PCT, s.SUCCESS_AFTER_PCT])
    print(f"smallest shared denominator: {ks} of {n}")
    for k, label in zip(ks, ("before", "after")):
        lo, hi = s.wilson_interval_pct(k, n)
        print(f"  {label} {k}/{n} Wilson 95% [{lo:.1f}, {hi:.1f}]%")

    print("\n== 5. Who&When 39.9% vs at most 16.6% ==")
    print(f"gap >= {float(s.WHO_WHEN_PCT - s.GPT4O_AT_MOST_PCT):.1f} points,"
          f" ratio >= {float(s.who_when_ratio_floor()):.3f}x")
    ks, n = s.smallest_joint_denominator_pct([s.WHO_WHEN_PCT, s.GPT4O_AT_MOST_PCT])
    print(f"smallest shared denominator: {ks} of {n}")

    print("\n== 6. TRAIL joint 0.211 vs 0.183 ==")
    print(f"gap {float(s.TRAIL_JOINT - s.GEMINI_JOINT):.3f},"
          f" ratio {float(s.trail_ratio()):.3f}x,"
          f" failure 78.9% vs 81.7%")
    ks, n = s.smallest_joint_denominator_unit([s.TRAIL_JOINT, s.GEMINI_JOINT])
    print(f"smallest shared denominator: {ks} of {n} (gap = {ks[0] - ks[1]} traces)")


if __name__ == "__main__":
    main()
