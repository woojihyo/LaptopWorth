"""Integration checks for adapters around the existing saved services."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import price_service
import uncertainty_service
from web import research_data, service_adapter


def _sample_input(row: pd.Series) -> dict:
    return {
        "Brand": row["Brand"],
        "Model": row["Model"],
        "CPU": price_service.cpu_input_from_features(
            row["cpu_family"], row["cpu_model"]
        ),
        "GPU": (
            None
            if str(row["gpu_model"]).casefold() == "unknown"
            else row["gpu_model"]
        ),
        "RAM": float(row["RAM"]),
        "Storage": float(row["Storage"]),
        "Storage type": row["Storage type"],
        "Screen": float(row["Screen"]),
        "Touch": row["Touch"],
        "Status": row["Status"],
    }


class ServiceAdapterIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = service_adapter._validated_catalog()
        cls.row = cls.catalog.iloc[0]
        cls.user_input = _sample_input(cls.row)

    def test_service_options_are_from_existing_gaming_data(self):
        options = service_adapter.get_options()
        self.assertEqual(len(options["brand_model_combinations"]), 29)
        self.assertEqual(len(options["cpu_options"]), 57)
        self.assertEqual(len(options["gpu_options"]), 21)
        self.assertEqual(options["price_unit"]["status"], "unconfirmed")

    def test_recommendation_options_describe_the_saved_catalog(self):
        options = service_adapter.get_recommendation_options()
        self.assertEqual(options["catalog_groups"], 372)
        self.assertIn("brand", options["filters"])
        self.assertIn("gpu_family", options["filters"])
        self.assertTrue(options["brand_model_combinations"])

    def test_catalog_has_unique_specification_groups_and_450_source_rows(self):
        self.assertEqual(len(self.catalog), 372)
        self.assertFalse(self.catalog["specification_key"].duplicated().any())
        self.assertEqual(int(self.catalog["source_observation_count"].sum()), 450)

    def test_prediction_matches_existing_uncertainty_service(self):
        expected = uncertainty_service.predict_with_uncertainty(self.user_input)
        actual = service_adapter.predict(self.user_input, 90)
        self.assertAlmostEqual(actual["predicted_price"], expected["predicted_price"])
        self.assertAlmostEqual(actual["ridge_prediction"], expected["ridge_prediction"])
        self.assertAlmostEqual(
            actual["gradient_boosting_prediction"],
            expected["gradient_boosting_prediction"],
        )

    def test_prediction_range_percentile_selection_is_nested(self):
        result = service_adapter.predict(self.user_input, 80)
        ranges = result["empirical_price_ranges"]
        self.assertGreaterEqual(
            ranges["90"]["absolute_oof_residual_quantile"],
            ranges["80"]["absolute_oof_residual_quantile"],
        )
        self.assertGreaterEqual(
            ranges["95"]["absolute_oof_residual_quantile"],
            ranges["90"]["absolute_oof_residual_quantile"],
        )
        self.assertEqual(result["selected_percentile"], 80)

    def test_prediction_rejects_unsupported_percentile(self):
        with self.assertRaises(ValueError):
            service_adapter.predict(self.user_input, 85)

    def test_value_service_matches_existing_service_formula(self):
        actual_price = float(self.row["observed_price_median"])
        result = service_adapter.analyze_value(self.user_input, actual_price)
        expected = (result["predicted_price"] - actual_price) / result[
            "predicted_price"
        ] * 100
        self.assertAlmostEqual(result["value_percentage"], expected)
        self.assertAlmostEqual(
            result["price_difference"], result["predicted_price"] - actual_price
        )

    def test_value_rejects_nonpositive_nonfinite_and_non_numeric_prices(self):
        invalid_prices = [0, -1, float("nan"), float("inf"), "-inf", "unknown", True]
        for value in invalid_prices:
            with self.subTest(value=repr(value)):
                with self.assertRaises(ValueError):
                    service_adapter.analyze_value(self.user_input, value)

    def test_value_range_lower_boundary_is_inclusive(self):
        prediction = service_adapter.predict(self.user_input)
        lower = prediction["empirical_price_ranges"]["90"]["lower_bound"]
        result = service_adapter.analyze_value(self.user_input, lower)
        self.assertEqual(result["value_classification"], "within_empirical_range")

    def test_value_range_upper_boundary_is_inclusive(self):
        prediction = service_adapter.predict(self.user_input)
        upper = prediction["empirical_price_ranges"]["90"]["upper_bound"]
        result = service_adapter.analyze_value(self.user_input, upper)
        self.assertEqual(result["value_classification"], "within_empirical_range")

    def test_value_below_reference_range_is_classified(self):
        prediction = service_adapter.predict(self.user_input)
        lower = prediction["empirical_price_ranges"]["90"]["lower_bound"]
        result = service_adapter.analyze_value(self.user_input, max(0.01, lower - 0.01))
        self.assertEqual(result["value_classification"], "below_empirical_range")

    def test_value_above_reference_range_is_classified(self):
        prediction = service_adapter.predict(self.user_input)
        upper = prediction["empirical_price_ranges"]["90"]["upper_bound"]
        result = service_adapter.analyze_value(self.user_input, upper + 0.01)
        self.assertEqual(result["value_classification"], "above_empirical_range")

    def test_recommendations_respect_observed_budget(self):
        budget = float(self.catalog["observed_price_median"].max())
        result = service_adapter.recommend(budget, limit=20)
        self.assertTrue(
            all(item["observed_price_median"] <= budget for item in result["recommendations"])
        )
        self.assertFalse(result["is_current_market_listing"])

    def test_recommendation_pages_have_no_duplicate_keys(self):
        result = service_adapter.recommend(
            float(self.catalog["observed_price_median"].max()), limit=12
        )
        keys = [item["specification_key"] for item in result["recommendations"]]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(result["has_more"])

    def test_oof_recommendation_sort_is_descending(self):
        result = service_adapter.recommend(
            float(self.catalog["observed_price_median"].max()),
            sort_by="oof",
            limit=30,
        )
        scores = [item["oof_value_percentage_median"] for item in result["recommendations"]]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_price_recommendation_sort_is_ascending(self):
        result = service_adapter.recommend(
            float(self.catalog["observed_price_median"].max()),
            sort_by="price",
            limit=30,
        )
        prices = [item["observed_price_median"] for item in result["recommendations"]]
        self.assertEqual(prices, sorted(prices))

    def test_brand_filter_is_applied(self):
        brand = str(self.row["Brand"])
        result = service_adapter.recommend(
            float(self.catalog["observed_price_median"].max()),
            filters={"brand": brand},
            limit=50,
        )
        self.assertTrue(all(item["Brand"].casefold() == brand.casefold() for item in result["recommendations"]))

    def test_minimum_ram_filter_is_applied(self):
        minimum = float(self.row["RAM"])
        result = service_adapter.recommend(
            float(self.catalog["observed_price_median"].max()),
            filters={"min_ram": minimum},
            limit=50,
        )
        self.assertTrue(all(float(item["RAM"]) >= minimum for item in result["recommendations"]))

    def test_screen_range_filter_is_applied(self):
        minimum = float(self.row["Screen"])
        result = service_adapter.recommend(
            float(self.catalog["observed_price_median"].max()),
            filters={"screen_min": minimum, "screen_max": minimum},
            limit=50,
        )
        self.assertTrue(
            all(float(item["Screen"]) == minimum for item in result["recommendations"])
        )

    def test_invalid_budget_and_sort_are_rejected(self):
        with self.assertRaises(ValueError):
            service_adapter.recommend(0)
        with self.assertRaises(ValueError):
            service_adapter.recommend(1000, sort_by="performance")

    def test_unknown_filter_is_rejected(self):
        with self.assertRaises(ValueError):
            service_adapter.recommend(1000, filters={"benchmark_score": 99})

    def test_empty_recommendations_do_not_relax_filters(self):
        result = service_adapter.recommend(
            0.01,
            filters={"min_ram": float(self.catalog["RAM"].max()) + 1000},
        )
        self.assertEqual(result["count"], 0)
        self.assertEqual(result["recommendations"], [])

    def test_pagination_has_disjoint_adjacent_pages(self):
        budget = float(self.catalog["observed_price_median"].max())
        first = service_adapter.recommend(budget, limit=5, offset=0)
        second = service_adapter.recommend(budget, limit=5, offset=5)
        first_keys = {item["specification_key"] for item in first["recommendations"]}
        second_keys = {item["specification_key"] for item in second["recommendations"]}
        self.assertFalse(first_keys & second_keys)

    def test_comparison_rejects_duplicate_and_excess_keys(self):
        keys = self.catalog["specification_key"].astype(str).tolist()
        with self.assertRaises(ValueError):
            service_adapter.compare([keys[0], keys[0]])
        with self.assertRaises(ValueError):
            service_adapter.compare(keys[:5])

    def test_comparison_returns_only_display_fields(self):
        keys = self.catalog["specification_key"].astype(str).iloc[:3].tolist()
        result = service_adapter.compare(keys)
        self.assertEqual(result["count"], 3)
        for item in result["comparisons"]:
            self.assertNotIn("development_row_ids", item)
            self.assertNotIn("oof_row_fold_group_mapping", item)
            self.assertNotIn("group_id", item)

    def test_unknown_comparison_key_is_rejected(self):
        with self.assertRaises(ValueError):
            service_adapter.compare(["not-a-catalog-key"])

    def test_research_page_uses_nine_aggregate_charts(self):
        bundle = research_data.get_research_bundle()
        self.assertEqual(len(bundle["charts"]), 9)
        self.assertEqual(bundle["cards"]["source_rows"], 2160)
        self.assertEqual(bundle["cards"]["algorithm_count"], 9)
        self.assertAlmostEqual(bundle["cards"]["r2"], 0.8262414176651656)

    def test_research_allowlist_excludes_individual_test_and_prediction_files(self):
        names = research_data.AGGREGATE_CSV_ALLOWLIST | research_data.AGGREGATE_JSON_ALLOWLIST
        self.assertNotIn("test.csv", names)
        self.assertNotIn("final_test_predictions.csv", names)
        self.assertNotIn("uncertainty_predictions.csv", names)

    def test_serialized_recommendations_do_not_contain_nonfinite_values(self):
        result = service_adapter.recommend(
            float(self.catalog["observed_price_median"].max()), limit=2
        )
        for item in result["recommendations"]:
            for key, value in item.items():
                if isinstance(value, float):
                    self.assertTrue(math.isfinite(value), key)


if __name__ == "__main__":
    unittest.main()
