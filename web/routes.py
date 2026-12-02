"""HTML pages and JSON APIs for the local LaptopWorth web application."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd
from flask import Blueprint, current_app, jsonify, render_template, request

from web import research_data, service_adapter


web_blueprint = Blueprint("web", __name__)


def _serialize(value):
    if isinstance(value, dict):
        return {str(key): _serialize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize(item) for item in value]
    if isinstance(value, np.generic):
        return _serialize(value.item())
    if isinstance(value, pd.DataFrame):
        return _serialize(value.to_dict(orient="records"))
    if isinstance(value, pd.Series):
        return _serialize(value.to_list())
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if pd.isna(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _ok(data, status: int = 200):
    return jsonify({"ok": True, "data": _serialize(data)}), status


def _error(code: str, message: str, status: int):
    return jsonify(
        {
            "ok": False,
            "error": {"code": code, "message_ko": message},
        }
    ), status


def _run_api(action):
    try:
        return _ok(action())
    except (TypeError, ValueError):
        current_app.logger.info("API input rejected")
        return _error("INVALID_INPUT", "입력값을 확인해 주세요.", 400)
    except (FileNotFoundError, PermissionError, RuntimeError):
        current_app.logger.error("Required local service asset is unavailable")
        return _error(
            "SERVICE_UNAVAILABLE",
            "필수 로컬 데이터 또는 서비스 파일을 확인할 수 없습니다.",
            503,
        )


def _json_object() -> dict:
    if not request.is_json:
        raise ValueError("요청은 JSON 형식이어야 합니다.")
    payload = request.get_json()
    if not isinstance(payload, dict):
        raise ValueError("JSON 요청 본문은 객체여야 합니다.")
    return payload


def _user_input(payload: Mapping[str, object]) -> dict:
    value = payload.get("user_input")
    if not isinstance(value, dict):
        raise ValueError("노트북 사양 입력이 필요합니다.")
    if len(value) > 16:
        raise ValueError("지원하지 않는 입력 항목이 있습니다.")
    for key, item in value.items():
        if not isinstance(key, str) or len(key) > 40:
            raise ValueError("입력 항목 이름이 올바르지 않습니다.")
        if isinstance(item, str) and len(item) > 160:
            raise ValueError("입력값이 허용 길이를 초과했습니다.")
    return value


@web_blueprint.get("/")
def home():
    try:
        bundle = research_data.get_research_bundle()
        cards = bundle["cards"]
    except (FileNotFoundError, ValueError, KeyError):
        current_app.logger.error("Aggregate research results are unavailable")
        cards = None
    return render_template("index.html", cards=cards, active_page="home")


@web_blueprint.get("/predict")
def predict_page():
    return render_template("predict.html", active_page="predict")


@web_blueprint.get("/value")
def value_page():
    return render_template("value.html", active_page="value")


@web_blueprint.get("/recommend")
def recommend_page():
    return render_template("recommend.html", active_page="recommend")


@web_blueprint.get("/compare")
def compare_page():
    return render_template("compare.html", active_page="compare")


@web_blueprint.get("/research")
def research_page():
    try:
        bundle = research_data.get_research_bundle()
    except (FileNotFoundError, ValueError, KeyError):
        current_app.logger.error("Aggregate research results are unavailable")
        return render_template(
            "error.html",
            status=503,
            message="집계 연구 자료를 불러올 수 없습니다.",
        ), 503
    return render_template(
        "research.html", active_page="research", bundle=bundle
    )


@web_blueprint.get("/about")
def about_page():
    return render_template("about.html", active_page="about")


@web_blueprint.get("/api/health")
def health_api():
    return _ok(
        {
            "status": "available",
            "application": "LaptopWorth",
            "mode": "local-only",
            "independent_test_data_used": False,
        }
    )


@web_blueprint.get("/api/options")
def options_api():
    return _run_api(service_adapter.get_options)


@web_blueprint.get("/api/recommend/options")
def recommendation_options_api():
    return _run_api(service_adapter.get_recommendation_options)


@web_blueprint.post("/api/predict")
def prediction_api():
    def action():
        payload = _json_object()
        if set(payload) - {"user_input", "percentile"}:
            raise ValueError("지원하지 않는 예측 요청 항목입니다.")
        user_input = _user_input(payload)
        percentile = payload.get("percentile", 90)
        if isinstance(percentile, bool) or percentile not in (80, 90, 95):
            raise ValueError("참고 범위 기준이 올바르지 않습니다.")
        return service_adapter.predict(user_input, percentile=int(percentile))

    return _run_api(action)


@web_blueprint.post("/api/value")
def value_api():
    def action():
        payload = _json_object()
        if set(payload) - {"user_input", "actual_price"}:
            raise ValueError("지원하지 않는 가격 분석 요청 항목입니다.")
        user_input = _user_input(payload)
        return service_adapter.analyze_value(
            user_input, payload.get("actual_price")
        )

    return _run_api(action)


@web_blueprint.post("/api/recommend")
def recommendation_api():
    def action():
        payload = _json_object()
        allowed = {"max_budget", "filters", "sort_by", "limit", "offset"}
        if set(payload) - allowed:
            raise ValueError("지원하지 않는 추천 요청 항목입니다.")
        filters = payload.get("filters", {})
        if not isinstance(filters, dict):
            raise ValueError("사양 필터 형식이 올바르지 않습니다.")
        if any(
            not isinstance(key, str)
            or len(key) > 40
            or (isinstance(value, str) and len(value) > 160)
            for key, value in filters.items()
        ):
            raise ValueError("추천 필터 입력이 허용 크기를 초과했습니다.")
        sort_by = payload.get("sort_by", "oof")
        if not isinstance(sort_by, str):
            raise ValueError("정렬 방식이 올바르지 않습니다.")
        limit = payload.get("limit", 12)
        offset = payload.get("offset", 0)
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("결과 수는 정수여야 합니다.")
        if isinstance(offset, bool) or not isinstance(offset, int):
            raise ValueError("결과 시작 위치는 정수여야 합니다.")
        return service_adapter.recommend(
            payload.get("max_budget"),
            filters=filters,
            sort_by=sort_by,
            limit=limit,
            offset=offset,
        )

    return _run_api(action)


@web_blueprint.post("/api/compare")
def compare_api():
    def action():
        payload = _json_object()
        if set(payload) != {"specification_keys"}:
            raise ValueError("비교 요청 항목이 올바르지 않습니다.")
        return service_adapter.compare(payload.get("specification_keys"))

    return _run_api(action)


@web_blueprint.get("/api/research")
def research_api():
    return _run_api(research_data.get_research_bundle)
