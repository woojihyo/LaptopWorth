"""Flask test-client checks for the local web interface and APIs."""

from __future__ import annotations

import importlib.util
import json
import unittest
from html.parser import HTMLParser


FLASK_AVAILABLE = importlib.util.find_spec("flask") is not None


class _DocumentAuditParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.described_by = []

    def handle_starttag(self, _tag, attrs):
        attributes = dict(attrs)
        if "id" in attributes:
            self.ids.append(attributes["id"])
        if "aria-describedby" in attributes:
            self.described_by.extend(attributes["aria-describedby"].split())


@unittest.skipUnless(FLASK_AVAILABLE, "Flask is not installed in the current environment")
class FlaskWebApplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from web import create_app
        from web import service_adapter

        cls.app = create_app({"TESTING": True})
        cls.client = cls.app.test_client()
        catalog = service_adapter._validated_catalog()
        row = catalog.iloc[0]
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        import price_service
        import uncertainty_service
        import value_service

        cls.price_service = price_service
        cls.uncertainty_service = uncertainty_service
        cls.value_service = value_service
        cls.catalog = catalog
        cls.row = row
        cls.user_input = {
            "Brand": row["Brand"],
            "Model": row["Model"],
            "CPU": price_service.cpu_input_from_features(row["cpu_family"], row["cpu_model"]),
            "GPU": None if str(row["gpu_model"]).casefold() == "unknown" else row["gpu_model"],
            "RAM": float(row["RAM"]),
            "Storage": float(row["Storage"]),
            "Storage type": row["Storage type"],
            "Screen": float(row["Screen"]),
            "Touch": row["Touch"],
            "Status": row["Status"],
        }

    def test_all_pages_render_and_share_navigation(self):
        pages = ["/", "/predict", "/value", "/recommend", "/compare", "/research", "/about"]
        nav_text = ["가격 예측", "가격 분석", "구매 추천", "연구 소개"]
        for path in pages:
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                text = response.get_data(as_text=True)
                for label in nav_text:
                    self.assertIn(label, text)

    def test_rendered_pages_have_unique_ids_and_resolved_error_descriptions(self):
        pages = ["/", "/predict", "/value", "/recommend", "/compare", "/research", "/about"]
        for path in pages:
            with self.subTest(path=path):
                parser = _DocumentAuditParser()
                parser.feed(self.client.get(path).get_data(as_text=True))
                self.assertEqual(len(parser.ids), len(set(parser.ids)))
                self.assertTrue(set(parser.described_by).issubset(set(parser.ids)))

    def test_cpu_and_gpu_fields_use_nearby_searchable_comboboxes(self):
        prediction_page = self.client.get("/predict").get_data(as_text=True)
        recommendation_page = self.client.get("/recommend").get_data(as_text=True)
        for page in (prediction_page, recommendation_page):
            self.assertIn('role="combobox"', page)
            self.assertIn('aria-controls=', page)
            self.assertIn('role="listbox"', page)
            self.assertEqual(page.count("data-combobox-count"), 2)
        self.assertNotIn("<datalist", prediction_page)

    def test_about_page_has_dataset_provenance(self):
        response = self.client.get("/about")
        text = response.get_data(as_text=True)
        self.assertIn("Juan Merino", text)
        self.assertIn("통화", text)
        self.assertIn("관측 시점", text)

    def test_price_displays_consistently_use_eur_estimate_caveat(self):
        for path in ["/predict", "/value", "/recommend", "/compare", "/research", "/about"]:
            with self.subTest(path=path):
                text = self.client.get(path).get_data(as_text=True)
                self.assertIn("EUR 추정", text)
                self.assertNotIn("USD", text)

    def test_research_page_has_nine_charts_and_limitations(self):
        response = self.client.get("/research")
        text = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(text.count('class="research-chart"'), 9)
        self.assertIn("정확도 백분율이 아닙니다", text)
        self.assertIn("독립 시험 RMSE", text)
        self.assertIn("EUR 추정*", text)
        self.assertIn("€", text)
        self.assertIn("두 모델을 같은 비중으로 결합", text)
        self.assertIn("주요 특성 중요도", text)
        self.assertIn("2,160", text)
        self.assertNotRegex(text, r"\b[\w-]+\.(?:json|csv)\b")

    def test_required_css_and_javascript_assets_load(self):
        assets = [
            "/static/css/tokens.css",
            "/static/css/layout.css",
            "/static/css/components.css",
            "/static/css/pages.css",
            "/static/js/common.js",
            "/static/js/predict.js",
            "/static/js/value.js",
            "/static/js/recommend.js",
            "/static/js/compare.js",
            "/static/js/research.js",
        ]
        for path in assets:
            with self.subTest(path=path):
                response = self.client.get(path)
                try:
                    self.assertEqual(response.status_code, 200)
                    self.assertGreater(len(response.data), 0)
                finally:
                    response.close()

    def test_ui_polish_uses_plain_sort_label_and_three_column_range_labels(self):
        responses = [
            self.client.get("/recommend"),
            self.client.get("/static/css/components.css"),
            self.client.get("/static/js/value.js"),
        ]
        try:
            recommend_page, styles_response, value_script_response = responses
            recommend_text = recommend_page.get_data(as_text=True)
            self.assertIn("과거 가격 비교 지표 높은 순", recommend_text)
            self.assertNotIn("OOF 기반 가격 경쟁력", recommend_text)

            styles = styles_response.get_data(as_text=True)
            self.assertIn("grid-template-columns: repeat(3, minmax(0, 1fr))", styles)

            value_script = value_script_response.get_data(as_text=True)
            self.assertNotIn("status.textContent = title", value_script)
        finally:
            for response in responses:
                response.close()

    def test_health_endpoint_returns_local_only_status(self):
        response = self.client.get("/api/health")
        payload = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["data"]["mode"], "local-only")
        self.assertFalse(payload["data"]["independent_test_data_used"])

    def test_options_endpoint_has_real_observed_inputs(self):
        payload = self.client.get("/api/options").get_json()
        self.assertTrue(payload["ok"])
        self.assertEqual(len(payload["data"]["brand_model_combinations"]), 29)
        self.assertEqual(len(payload["data"]["cpu_options"]), 57)
        self.assertEqual(len(payload["data"]["gpu_options"]), 21)

    def test_all_required_category_choices_have_real_values_and_korean_labels(self):
        response = self.client.get("/api/options")
        self.assertEqual(response.status_code, 200)
        categories = response.get_json()["data"]["categories"]
        expected = {
            "Status": {"new": "신품", "refurbished": "리퍼"},
            "Storage type": {"ssd": "SSD"},
            "Touch": {"no": "아니요", "yes": "예"},
        }
        for field, values in expected.items():
            with self.subTest(field=field):
                options = categories[field]
                self.assertTrue(options)
                self.assertEqual(
                    {option["value"]: option["label"] for option in options},
                    values,
                )

    def test_prediction_endpoint_matches_existing_python_service(self):
        response = self.client.post(
            "/api/predict",
            json={"user_input": self.user_input, "percentile": 90},
        )
        self.assertEqual(response.status_code, 200)
        actual = response.get_json()["data"]
        expected = self.uncertainty_service.predict_with_uncertainty(self.user_input)
        self.assertAlmostEqual(actual["predicted_price"], expected["predicted_price"])
        self.assertAlmostEqual(actual["ridge_prediction"], expected["ridge_prediction"])
        self.assertAlmostEqual(
            actual["gradient_boosting_prediction"],
            expected["gradient_boosting_prediction"],
        )

    def test_acer_nitro_example_keeps_existing_prediction_and_reference_range(self):
        user_input = {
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
        response = self.client.post(
            "/api/predict",
            json={"user_input": user_input, "percentile": 90},
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()["data"]
        self.assertAlmostEqual(data["predicted_price"], 1207.7842636919058, places=2)
        self.assertAlmostEqual(
            data["selected_empirical_price_range"]["lower_bound"], 700.55, places=2
        )
        self.assertAlmostEqual(
            data["selected_empirical_price_range"]["upper_bound"], 1715.02, places=2
        )

    def test_boolean_false_touch_is_not_treated_as_missing(self):
        user_input = dict(self.user_input)
        user_input["Touch"] = "no"
        false_response = self.client.post(
            "/api/predict",
            json={"user_input": {**user_input, "Touch": False}},
        )
        no_response = self.client.post("/api/predict", json={"user_input": user_input})
        self.assertEqual(false_response.status_code, 200)
        self.assertEqual(no_response.status_code, 200)
        self.assertAlmostEqual(
            false_response.get_json()["data"]["predicted_price"],
            no_response.get_json()["data"]["predicted_price"],
        )

    def test_recommendation_options_endpoint_has_372_groups(self):
        payload = self.client.get("/api/recommend/options").get_json()["data"]
        self.assertEqual(payload["catalog_groups"], 372)
        self.assertIn("gpu_model", payload["filters"])
        self.assertEqual(
            {item["value"]: item["label"] for item in payload["filters"]["status"]},
            {"new": "신품", "refurbished": "리퍼"},
        )
        self.assertTrue(payload["cpu_model_options"])
        self.assertTrue(payload["gpu_model_options"])

    def test_prediction_endpoint_matches_service_response_shape(self):
        response = self.client.post(
            "/api/predict",
            json={"user_input": self.user_input, "percentile": 90},
        )
        data = response.get_json()["data"]
        self.assertEqual(response.status_code, 200)
        self.assertIn("predicted_price", data)
        self.assertIn("ridge_prediction", data)
        self.assertIn("gradient_boosting_prediction", data)
        self.assertIn("selected_empirical_price_range", data)

    def test_prediction_endpoint_rejects_missing_fields(self):
        response = self.client.post("/api/predict", json={"user_input": {"Brand": "x"}})
        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.get_json()["ok"])

    def test_prediction_endpoint_rejects_non_json(self):
        response = self.client.post("/api/predict", data="not-json")
        self.assertEqual(response.status_code, 400)

    def test_prediction_endpoint_rejects_invalid_percentile(self):
        response = self.client.post(
            "/api/predict",
            json={"user_input": self.user_input, "percentile": 85},
        )
        self.assertEqual(response.status_code, 400)

    def test_value_endpoint_returns_existing_classification(self):
        actual_price = float(self.row["observed_price_median"])
        response = self.client.post(
            "/api/value",
            json={"user_input": self.user_input, "actual_price": actual_price},
        )
        self.assertEqual(response.status_code, 200)
        actual = response.get_json()["data"]
        expected = self.value_service.analyze_value(self.user_input, actual_price)
        self.assertEqual(
            actual["value_classification"], expected["value_classification"]
        )
        self.assertAlmostEqual(actual["predicted_price"], expected["predicted_price"])

    def test_boolean_false_touch_matches_no_for_value_analysis(self):
        user_input = dict(self.user_input)
        user_input["Touch"] = "no"
        false_response = self.client.post(
            "/api/value",
            json={"user_input": {**user_input, "Touch": False}, "actual_price": 1199},
        )
        no_response = self.client.post(
            "/api/value",
            json={"user_input": user_input, "actual_price": 1199},
        )
        self.assertEqual(false_response.status_code, 200)
        self.assertEqual(no_response.status_code, 200)
        false_data = false_response.get_json()["data"]
        no_data = no_response.get_json()["data"]
        self.assertEqual(
            false_data["value_classification"],
            no_data["value_classification"],
        )
        self.assertAlmostEqual(
            false_data["predicted_price"],
            no_data["predicted_price"],
        )

    def test_acer_nitro_1199_comparison_keeps_existing_classification_and_percentage(self):
        user_input = {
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
        response = self.client.post(
            "/api/value",
            json={"user_input": user_input, "actual_price": 1199},
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()["data"]
        self.assertEqual(data["value_classification"], "within_empirical_range")
        self.assertAlmostEqual(data["value_percentage"], 0.73, places=2)

    def test_value_endpoint_rejects_invalid_sale_price(self):
        invalid = [0, -1, "NaN", "Infinity", "unknown", True]
        for value in invalid:
            with self.subTest(value=repr(value)):
                response = self.client.post(
                    "/api/value",
                    json={"user_input": self.user_input, "actual_price": value},
                )
                self.assertEqual(response.status_code, 400)

    def test_recommendation_endpoint_respects_budget_and_pagination(self):
        response = self.client.post(
            "/api/recommend",
            json={"max_budget": 7150.47, "sort_by": "oof", "limit": 4, "offset": 0},
        )
        data = response.get_json()["data"]
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(data["recommendations"]), 4)
        self.assertTrue(all(row["observed_price_median"] <= 7150.47 for row in data["recommendations"]))

    def test_recommendation_endpoint_supports_budget_and_ram(self):
        response = self.client.post(
            "/api/recommend",
            json={"max_budget": 7150.47, "filters": {"min_ram": 16}},
        )
        data = response.get_json()["data"]
        self.assertEqual(response.status_code, 200)
        self.assertGreater(data["count"], 0)
        self.assertTrue(all(float(row["RAM"]) >= 16 for row in data["recommendations"]))

    def test_recommendation_endpoint_supports_gpu_and_combined_filters(self):
        response = self.client.post(
            "/api/recommend",
            json={
                "max_budget": float(self.row["observed_price_median"]),
                "filters": {
                    "brand": str(self.row["Brand"]),
                    "gpu_model": str(self.row["gpu_model"]),
                    "min_ram": float(self.row["RAM"]),
                },
            },
        )
        data = response.get_json()["data"]
        self.assertEqual(response.status_code, 200)
        self.assertGreater(data["count"], 0)
        for row in data["recommendations"]:
            self.assertEqual(row["Brand"], self.row["Brand"])
            self.assertEqual(row["gpu_model"], self.row["gpu_model"])
            self.assertGreaterEqual(float(row["RAM"]), float(self.row["RAM"]))

    def test_recommendation_touch_boolean_false_matches_source_no_value(self):
        budget = 7150.47
        false_response = self.client.post(
            "/api/recommend",
            json={"max_budget": budget, "filters": {"touch": False}},
        )
        no_response = self.client.post(
            "/api/recommend",
            json={"max_budget": budget, "filters": {"touch": "no"}},
        )
        self.assertEqual(false_response.status_code, 200)
        self.assertEqual(
            false_response.get_json()["data"]["count"],
            no_response.get_json()["data"]["count"],
        )

    def test_recommendation_endpoint_rejects_invalid_filters(self):
        response = self.client.post(
            "/api/recommend",
            json={"max_budget": 2000, "filters": {"benchmark_score": 999}},
        )
        self.assertEqual(response.status_code, 400)

    def test_apis_reject_unsupported_request_fields(self):
        requests = [
            ("/api/predict", {"user_input": {}, "file_path": "ignored"}),
            ("/api/recommend", {"max_budget": 1000, "data_path": "ignored"}),
            ("/api/compare", {"specification_keys": [], "file_path": "ignored"}),
        ]
        for path, body in requests:
            with self.subTest(path=path):
                response = self.client.post(path, json=body)
                self.assertEqual(response.status_code, 400)

    def test_recommendation_endpoint_rejects_oversized_filter_values(self):
        response = self.client.post(
            "/api/recommend",
            json={"max_budget": 2000, "filters": {"brand": "x" * 161}},
        )
        self.assertEqual(response.status_code, 400)

    def test_recommendation_endpoint_returns_empty_without_relaxing(self):
        response = self.client.post(
            "/api/recommend",
            json={"max_budget": 0.01, "filters": {"min_ram": 9999}},
        )
        data = response.get_json()["data"]
        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["count"], 0)
        self.assertEqual(data["recommendations"], [])

    def test_invalid_budget_returns_a_renderable_error_response(self):
        response = self.client.post("/api/recommend", json={"max_budget": "invalid"})
        payload = response.get_json()
        self.assertEqual(response.status_code, 400)
        self.assertFalse(payload["ok"])
        self.assertTrue(payload["error"]["message_ko"])
        page = self.client.get("/recommend").get_data(as_text=True)
        self.assertIn('id="recommend-status"', page)
        self.assertIn('aria-live="polite"', page)

    def test_comparison_endpoint_rejects_duplicate_keys(self):
        key = self.client.post(
            "/api/recommend",
            json={"max_budget": 7150.47, "limit": 1},
        ).get_json()["data"]["recommendations"][0]["specification_key"]
        response = self.client.post(
            "/api/compare", json={"specification_keys": [key, key]}
        )
        self.assertEqual(response.status_code, 400)

    def test_comparison_endpoint_rejects_more_than_four(self):
        payload = self.client.post(
            "/api/recommend",
            json={"max_budget": 7150.47, "limit": 5},
        ).get_json()["data"]
        keys = [row["specification_key"] for row in payload["recommendations"]]
        response = self.client.post(
            "/api/compare", json={"specification_keys": keys}
        )
        self.assertEqual(response.status_code, 400)

    def test_api_error_does_not_echo_untrusted_markup(self):
        unsafe = dict(self.user_input)
        unsafe["Brand"] = "<script>alert(1)</script>"
        response = self.client.post("/api/predict", json={"user_input": unsafe})
        self.assertEqual(response.status_code, 400)
        self.assertNotIn("<script>", response.get_data(as_text=True))

    def test_research_api_does_not_accept_file_path_selection(self):
        response = self.client.get("/api/research?path=../../data/processed/test.csv")
        text = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("test.csv", text)
        self.assertNotIn("development_row_ids", text)

    def test_oversized_json_request_is_rejected(self):
        response = self.client.post(
            "/api/compare",
            data=json.dumps({"specification_keys": [], "padding": "x" * 70_000}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 413)

    def test_unknown_api_route_uses_safe_json_error(self):
        response = self.client.get("/api/not-a-route")
        self.assertEqual(response.status_code, 404)
        self.assertFalse(response.get_json()["ok"])

    def test_security_headers_are_present(self):
        response = self.client.get("/")
        self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
        self.assertEqual(response.headers["X-Frame-Options"], "DENY")
        self.assertIn("frame-ancestors 'none'", response.headers["Content-Security-Policy"])

    def test_html_uses_automatic_escaping_and_no_inline_script(self):
        response = self.client.get("/")
        text = response.get_data(as_text=True)
        self.assertNotIn("<script>alert", text)
        self.assertNotIn("<script>", text)
        self.assertIn('src="/static/js/common.js"', text)


if __name__ == "__main__":
    unittest.main()
