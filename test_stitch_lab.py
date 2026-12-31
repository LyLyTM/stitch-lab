import unittest
from fractions import Fraction

import stitch_lab as s


class TestStitchLab(unittest.TestCase):
    def test_balance_by_domain(self):
        self.assertEqual(s.episodes_per_domain_if_balanced(), 3000)

    def test_balance_by_type_not_integer(self):
        v = s.episodes_per_error_type_if_balanced()
        self.assertEqual(v, Fraction(4000, 3))
        self.assertNotEqual(v.denominator, 1)

    def test_balance_by_cell_not_integer(self):
        v = s.episodes_per_cell_if_balanced()
        self.assertEqual(v, Fraction(1000, 3))
        self.assertNotEqual(v.denominator, 1)

    def test_auroc_gain(self):
        self.assertEqual(s.AUROC_FUSED - s.AUROC, Fraction(7, 1000))

    def test_auroc_gap_closed(self):
        self.assertEqual(s.auroc_gap_closed_share(), Fraction(7, 25))  # 28%

    def test_auroc_gain_rounding_bounds(self):
        lo, hi = s.auroc_gain_rounding_bounds()
        self.assertEqual((lo, hi), (Fraction(6, 1000), Fraction(8, 1000)))

    def test_schema_gain_ceiling(self):
        self.assertEqual(s.schema_gain_baseline_ceiling(), Fraction(4, 5))

    def test_success_gain(self):
        self.assertEqual(s.success_gain_points(), Fraction("13.5"))

    def test_failure_reduction(self):
        # 35.9% -> 22.4% failure removes 13.5/35.9 of failures
        self.assertEqual(s.failure_reduction_share(), Fraction(135, 359))

    def test_who_when_ratio(self):
        self.assertEqual(s.who_when_ratio_floor(), Fraction(399, 166))
        self.assertGreater(float(s.who_when_ratio_floor()), 2.40)

    def test_trail_ratio_and_gap(self):
        self.assertEqual(s.TRAIL_JOINT - s.GEMINI_JOINT, Fraction(28, 1000))
        self.assertEqual(s.trail_ratio(), Fraction(211, 183))

    def test_closed_loop_smallest_shared_denominator(self):
        ks, n = s.smallest_joint_denominator_pct(
            [s.SUCCESS_BEFORE_PCT, s.SUCCESS_AFTER_PCT])
        self.assertEqual((ks, n), ([100, 121], 156))

    def test_who_when_smallest_shared_denominator(self):
        ks, n = s.smallest_joint_denominator_pct(
            [s.WHO_WHEN_PCT, s.GPT4O_AT_MOST_PCT])
        self.assertEqual((ks, n), ([65, 27], 163))

    def test_trail_smallest_shared_denominator(self):
        ks, n = s.smallest_joint_denominator_unit(
            [s.TRAIL_JOINT, s.GEMINI_JOINT])
        self.assertEqual((ks, n), ([15, 13], 71))

    def test_wilson_widens_at_small_n(self):
        lo_big, hi_big = s.wilson_interval_pct(776, 1000)
        lo_small, hi_small = s.wilson_interval_pct(121, 156)
        self.assertGreater(hi_small - lo_small, hi_big - lo_big)

    def test_binormal_illustration(self):
        # At 1% FPR the illustrative TPR is far from 97.5%
        self.assertAlmostEqual(s.binormal_tpr_at_fpr(s.AUROC, 0.01), 0.671, places=2)
        self.assertGreater(s.binormal_tpr_at_fpr(s.AUROC_FUSED, 0.01),
                           s.binormal_tpr_at_fpr(s.AUROC, 0.01))


if __name__ == "__main__":
    unittest.main()
