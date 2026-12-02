import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import features
import recommendation_service
from web import service_adapter


class RecommendationServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = recommendation_service._load_saved_catalog()
        cls.max_budget = float(cls.catalog["observed_price_median"].max())

    def test_budget_and_minimum_ram_are_applied_together(self):
        minimum_ram = float(self.catalog["RAM"].median())

        result = recommendation_service.recommend_laptops(
            self.max_budget,
            filters={"min_ram": minimum_ram},
            catalog=self.catalog,
        )

        self.assertGreater(result["count"], 0)
        self.assertTrue(
            all(
                row["observed_price_median"] <= self.max_budget
                and row["RAM"] >= minimum_ram
                for row in result["recommendations"]
            )
        )

    def test_brand_and_gpu_filters_match_the_same_catalog_rows(self):
        candidate = self.catalog.dropna(subset=["Brand", "gpu_model"]).iloc[0]
        brand = features.normalize_text(candidate["Brand"])
        gpu_model = features.normalize_text(candidate["gpu_model"])

        result = recommendation_service.recommend_laptops(
            float(candidate["observed_price_median"]),
            filters={"brand": brand, "gpu_model": gpu_model},
            catalog=self.catalog,
        )

        self.assertGreater(result["count"], 0)
        self.assertEqual(result["optional_hard_filters"]["brand"], brand)
        self.assertEqual(result["optional_hard_filters"]["gpu_model"], gpu_model)
        self.assertTrue(
            all(
                features.normalize_text(row["Brand"]) == brand
                and features.normalize_text(row["gpu_model"]) == gpu_model
                for row in result["recommendations"]
            )
        )

    def test_missing_brand_gpu_pair_returns_empty_without_relaxing_filters(self):
        brands = {
            features.normalize_text(value)
            for value in self.catalog["Brand"].dropna().unique()
        }
        gpu_models = {
            features.normalize_text(value)
            for value in self.catalog["gpu_model"].dropna().unique()
        }
        available_pairs = {
            (
                features.normalize_text(row["Brand"]),
                features.normalize_text(row["gpu_model"]),
            )
            for _, row in self.catalog.dropna(
                subset=["Brand", "gpu_model"]
            ).iterrows()
        }
        missing_pair = next(
            (
                (brand, gpu_model)
                for brand in sorted(brands)
                for gpu_model in sorted(gpu_models)
                if (brand, gpu_model) not in available_pairs
            ),
            None,
        )
        self.assertIsNotNone(missing_pair, "개발 카탈로그에 없는 조합이 필요합니다.")
        brand, gpu_model = missing_pair

        result = recommendation_service.recommend_laptops(
            self.max_budget,
            filters={"brand": brand, "gpu_model": gpu_model},
            catalog=self.catalog,
        )

        self.assertEqual(result["count"], 0)
        self.assertEqual(result["recommendations"], [])
        self.assertEqual(
            result["optional_hard_filters"],
            {"brand": brand, "gpu_model": gpu_model},
        )
        self.assertIn("조건은 자동 완화하지 않았습니다.", result["message_ko"])

    def test_price_sorted_recommendations_can_be_compared_in_same_order(self):
        result = service_adapter.recommend(
            self.max_budget,
            sort_by="price",
            limit=3,
        )
        recommendations = result["recommendations"]
        self.assertEqual(len(recommendations), 3)

        prices = [row["observed_price_median"] for row in recommendations]
        self.assertEqual(prices, sorted(prices))

        keys = [row["specification_key"] for row in recommendations]
        comparison = service_adapter.compare(keys)
        self.assertEqual(comparison["count"], len(keys))
        compared_specs = [
            (
                row["Brand"],
                row["Model"],
                row["cpu_model"],
                row["gpu_model"],
                row["RAM"],
                row["Storage"],
                row["observed_price_median"],
            )
            for row in comparison["comparisons"]
        ]
        recommended_specs = [
            (
                row["Brand"],
                row["Model"],
                row["cpu_model"],
                row["gpu_model"],
                row["RAM"],
                row["Storage"],
                row["observed_price_median"],
            )
            for row in recommendations
        ]
        self.assertEqual(
            compared_specs,
            recommended_specs,
        )


if __name__ == "__main__":
    unittest.main()
