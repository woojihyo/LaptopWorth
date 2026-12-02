"""사용자가 입력한 판매 가격을 모델 예측 및 경험적 오차 범위와 비교합니다."""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np

import uncertainty_service


VALUE_BELOW_RANGE = "below_empirical_range"
VALUE_WITHIN_RANGE = "within_empirical_range"
VALUE_ABOVE_RANGE = "above_empirical_range"


def _positive_finite_price(value: object, field_name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{field_name}은 True/False가 아닌 양의 숫자여야 합니다.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name}은 양의 유한한 숫자여야 합니다.") from error
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"{field_name}은 0보다 큰 유한한 숫자여야 합니다.")
    return numeric


def analyze_value(
    user_input: Mapping[str, object],
    actual_price: object,
) -> dict:
    """실제 판매 가격을 예측값 및 90번째 OOF 잔차 참고 범위와 비교합니다."""
    sale_price = _positive_finite_price(actual_price, "actual_price")
    prediction = uncertainty_service.predict_with_uncertainty(user_input)
    predicted_price = float(prediction["predicted_price"])
    if not math.isfinite(predicted_price) or predicted_price <= 0:
        raise ValueError(
            "예측 가격이 양의 유한수가 아니므로 가격 경쟁력을 계산하지 않습니다."
        )
    reference = prediction["empirical_price_ranges"]["90"]
    lower = float(reference["lower_bound"])
    upper = float(reference["upper_bound"])
    difference = predicted_price - sale_price
    value_percentage = difference / predicted_price * 100.0

    if sale_price < lower:
        classification = VALUE_BELOW_RANGE
        explanation = (
            "입력한 판매 가격이 90번째 백분위수 기반 경험적 참고 범위보다 낮습니다. "
            "이는 가격 비교 신호일 뿐 구매 안전성이나 제품 품질을 보장하지 않습니다."
        )
    elif sale_price > upper:
        classification = VALUE_ABOVE_RANGE
        explanation = (
            "입력한 판매 가격이 90번째 백분위수 기반 경험적 참고 범위보다 높습니다. "
            "이는 가격 비교 신호일 뿐 제품의 실제 성능이나 판매 조건을 판단하지 않습니다."
        )
    else:
        classification = VALUE_WITHIN_RANGE
        explanation = (
            "입력한 판매 가격이 90번째 백분위수 기반 경험적 모델 오차 참고 범위 안에 있습니다. "
            "이 범위가 적정 가격 또는 구매를 보장하지는 않습니다."
        )

    warnings_out = list(prediction["warnings"])
    warnings_out.extend(
        [
            {
                "code": "PRICE_UNIT_UNCONFIRMED",
                "severity": "warning",
                "message_ko": "원본 가격의 통화 단위가 확인되지 않았습니다. 모든 가격은 원본 데이터 단위입니다.",
                "details": {},
            },
            {
                "code": "MARKET_PRICE_NOT_CURRENT",
                "severity": "warning",
                "message_ko": "개발 데이터의 관측 시점이 확인되지 않아 현재 실시간 시장 가격으로 해석할 수 없습니다.",
                "details": {},
            },
        ]
    )
    return {
        "predicted_price": predicted_price,
        "actual_price": sale_price,
        "price_difference": difference,
        "value_percentage": value_percentage,
        "empirical_price_range": {
            "percentile": 90,
            "lower_bound": lower,
            "upper_bound": upper,
            "absolute_oof_residual_quantile": float(
                reference["absolute_oof_residual_quantile"]
            ),
            "price_unit": prediction["price_unit"],
            "interpretation": "경험적 참고 범위이며 conformal 보장 또는 신뢰구간이 아닙니다.",
        },
        "value_classification": classification,
        "explanation": explanation,
        "warnings": warnings_out,
    }
