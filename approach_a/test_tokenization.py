"""Synthetic checks for lead consensus, boundaries, timing and voltage."""
import unittest
from unittest.mock import patch
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from approach_a.tokenization import consensus_qrs, detect_qrs, extract_windows, uniform_control


class TokenizationChecks(unittest.TestCase):
    def test_consensus_needs_distinct_leads_and_keeps_irregular_intervals(self):
        peaks, support = consensus_qrs([[100, 230, 800], [108, 235], [105, 810, 1300]])
        np.testing.assert_array_equal(peaks, [105, 232, 805])
        np.testing.assert_array_equal(support, [3, 2, 2])
        # A 130-sample (260 ms) interval is retained, rather than regularized away.

    def test_rr_uses_full_sequence_before_edge_removal(self):
        x = np.tile(np.arange(1000, dtype=np.float32), (12, 1))
        tokens = extract_windows(x, [100, 500, 1000, 4900], 2.0)
        self.assertEqual(tokens["beats"].shape, (2, 12, 80))
        np.testing.assert_array_equal(tokens["centres100"], [100, 200])
        np.testing.assert_array_equal(tokens["beats"][0], x[:, 70:150] / 2)
        np.testing.assert_allclose(tokens["timing"][:, :2], [[.8, 1.0], [1.0, 7.8]])
        np.testing.assert_array_equal(tokens["timing"][:, 3:], [[1, 1], [1, 1]])

    def test_boundary_windows_empty_sequences_and_uniform_control(self):
        x = np.ones((12, 1000), dtype=np.float32)
        tokens = extract_windows(x, [150, 4750], 0.25)
        self.assertEqual(tokens["beats"].shape, (2, 12, 80))
        np.testing.assert_array_equal(tokens["beats"], np.full((2, 12, 80), 4))
        empty = extract_windows(x, [], 0.25)
        self.assertEqual(empty["beats"].shape, (0, 12, 80))
        self.assertEqual(empty["timing"].shape, (0, 5))
        self.assertEqual(uniform_control(x, 7, .25)["beats"].shape, (7, 12, 80))

    def test_rejects_out_of_order_peaks_and_invalid_scale(self):
        x = np.ones((12, 1000), dtype=np.float32)
        for peaks, scale in [([500, 400], 1), ([500, 500], 1), ([500], 0), ([-1], 1)]:
            with self.assertRaises(ValueError):
                extract_windows(x, peaks, scale)

    def test_lead_ii_fallback_and_no_beats_are_explicit(self):
        empty = np.empty(0, dtype=np.int64)
        ii = np.array([500, 1000, 1500])
        with patch("approach_a.tokenization.detect_standardized", side_effect=[ii, empty, empty]):
            result = detect_qrs(np.zeros((5000, 3)))
        self.assertEqual(result["source"], "lead_ii_fallback")
        np.testing.assert_array_equal(result["qrs500"], ii)
        with patch("approach_a.tokenization.detect_standardized", side_effect=[empty, empty, empty]):
            result = detect_qrs(np.zeros((5000, 3)))
        self.assertEqual(result["source"], "few_or_no_beats")
        self.assertEqual(len(result["qrs500"]), 0)


if __name__ == "__main__":
    unittest.main()
