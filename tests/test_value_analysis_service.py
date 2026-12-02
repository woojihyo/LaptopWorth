"""Focused tests for price differences and classifications in value_service."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uncertainty_service
import value_service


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


class ValueAnalysisServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prediction = uncertainty_service.predict_with_uncertainty(VALID_INPUT)
        cls.predicted_price = cls.prediction["predicted_price"]
        cls.reference_range = cls.prediction["empirical_price_ranges"]["90"]

    def test_price_difference_and_percentage_follow_sale_price_direction(self):
        sale_prices = (
            self.reference_range["lower_bound"] - 10,
            self.reference_range["upper_bound"] + 10,
        )
        for sale_price in sale_prices:
            with self.subTest(sale_price=sale_price):
                result = value_service.analyze_value(VALID_INPUT, sale_price)
                expected_difference = self.predicted_price - sale_price
                expected_percentage = (
                    expected_difference / self.predicted_price * 100
                )

                self.assertAlmostEqual(
                    result["price_difference"], expected_difference
                )
                self.assertAlmostEqual(
                    result["value_percentage"], expected_percentage
                )
                if sale_price < self.predicted_price:
                    self.assertGreater(result["price_difference"], 0)
                    self.assertGreater(result["value_percentage"], 0)
                    self.assertEqual(
                        result["value_classification"],
                        value_service.VALUE_BELOW_RANGE,
                    )
                else:
                    self.assertLess(result["price_difference"], 0)
                    self.assertLess(result["value_percentage"], 0)
                    self.assertEqual(
                        result["value_classification"],
                        value_service.VALUE_ABOVE_RANGE,
                    )

    def test_below_prediction_inside_reference_range_is_not_called_cheap(self):
        residual_quantile = self.reference_range[
            "absolute_oof_residual_quantile"
        ]
        offset = min(residual_quantile / 2, self.predicted_price / 2)
        sale_price = self.predicted_price - offset

        self.assertGreaterEqual(
            sale_price, self.reference_range["lower_bound"]
        )
        self.assertLessEqual(
            sale_price, self.reference_range["upper_bound"]
        )
        result = value_service.analyze_value(VALID_INPUT, sale_price)

        self.assertGreater(result["price_difference"], 0)
        self.assertEqual(
            result["value_classification"],
            value_service.VALUE_WITHIN_RANGE,
        )
        self.assertNotIn("저렴", result["explanation"])

    def test_zero_and_negative_sale_prices_are_rejected(self):
        for sale_price in (0, -1):
            with self.subTest(sale_price=sale_price):
                with self.assertRaisesRegex(ValueError, "actual_price"):
                    value_service.analyze_value(VALID_INPUT, sale_price)


if __name__ == "__main__":
    unittest.main()
