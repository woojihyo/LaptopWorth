"""Focused validation tests for the saved laptop price prediction services."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import price_service
import uncertainty_service


VALID_INPUT = {
    "Brand": "acer",
    "Model": "nitro",
    "CPU": "AMD Ryzen 5 7535HS",
    "GPU": "RTX 3050",
    "RAM": 16,
    "Storage": 1000,
    "Storage type": "ssd",
    "Screen": 15.6,
    "Touch": "no",
    "Status": "new",
}


class PricePredictionServiceTests(unittest.TestCase):
    def test_valid_gaming_laptop_returns_finite_positive_prediction(self):
        prediction = price_service.predict_laptop(VALID_INPUT)

        self.assertTrue(math.isfinite(prediction["predicted_price"]))
        self.assertGreater(prediction["predicted_price"], 0)
        expected_ensemble = (
            prediction["ridge_prediction"]
            + prediction["gradient_boosting_prediction"]
        ) / 2
        self.assertAlmostEqual(prediction["predicted_price"], expected_ensemble)

    def test_prediction_includes_ordered_empirical_price_ranges(self):
        prediction = uncertainty_service.predict_with_uncertainty(VALID_INPUT)
        predicted_price = prediction["predicted_price"]

        self.assertEqual(
            prediction["interval_type"],
            "empirical_reference_not_guaranteed",
        )
        self.assertTrue(math.isfinite(predicted_price))
        for percentile in ("80", "90", "95"):
            with self.subTest(percentile=percentile):
                price_range = prediction["empirical_price_ranges"][percentile]
                lower = price_range["lower_bound"]
                upper = price_range["upper_bound"]
                self.assertTrue(math.isfinite(lower))
                self.assertTrue(math.isfinite(upper))
                self.assertGreaterEqual(lower, 0)
                self.assertLessEqual(lower, predicted_price)
                self.assertGreaterEqual(upper, predicted_price)
                self.assertLess(lower, upper)

    def test_invalid_ram_values_raise_value_error(self):
        for value in (0, -1, float("nan"), float("inf"), True, None, "sixteen GB"):
            with self.subTest(ram=value):
                user_input = dict(VALID_INPUT, RAM=value)
                with self.assertRaisesRegex(ValueError, "RAM"):
                    price_service.predict_laptop(user_input)

    def test_missing_required_ram_raises_value_error(self):
        user_input = dict(VALID_INPUT)
        del user_input["RAM"]

        with self.assertRaisesRegex(ValueError, "RAM"):
            price_service.predict_laptop(user_input)


if __name__ == "__main__":
    unittest.main()
