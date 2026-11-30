"""Synthetic timing cases: missing fiducials and token association are distinct."""
import unittest
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.reference.context_windows.audit_windows import beat_intervals, coverage, match_peaks, window_bounds


class WindowChecks(unittest.TestCase):
    def test_matching_is_one_to_one_and_bounded(self):
        self.assertEqual(match_peaks([500, 510, 1000, 1500], [502, 1003, 1700]), [(0, 0, 2), (2, 1, 3)])

    def test_missing_current_context_can_exist_in_another_token(self):
        lo, hi = window_bounds([500, 900], 150, 250)
        self.assertEqual(coverage((680, 720), lo, hi, 1), (False, True, True))
        self.assertEqual(coverage((100, 200), lo, hi, 0), (False, False, False))

    def test_union_coverage_need_not_be_an_intact_single_token(self):
        self.assertEqual(coverage((30, 70), np.array([0, 50]), np.array([50, 100]), 0), (False, False, True))

    def test_rounding_clipping_and_exclusive_end_match_model(self):
        lo, hi = window_bounds([100, 501, 4900], 150, 250)
        np.testing.assert_array_equal(lo, [0, 350, 4750])
        np.testing.assert_array_equal(hi, [350, 750, 5000])
        self.assertEqual(coverage((700, 750), lo, hi, 1)[0], False)

    def test_wave_pairing_keeps_unavailable_marks_unknown(self):
        points = {"r peak": [500, 1000], "qrs onset": [470, 975], "qrs offset": [540, 1040],
                  "p-wave onset": [300, 800], "p-wave peak": [330, 830], "p-wave offset": [360, 860],
                  "t-wave onset": [600], "t-wave peak": [650], "t-wave offset": [700]}
        self.assertEqual(beat_intervals(points, 1), {"qrs": (975, 1040), "p": (800, 860), "t": None})
        self.assertEqual(beat_intervals({"r peak": [500], "qrs offset": [540]}, 0), {"qrs": None, "p": None, "t": None})


if __name__ == "__main__":
    unittest.main()
