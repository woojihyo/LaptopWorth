(() => {
  "use strict";
  const form = document.getElementById("value-form");
  if (!form) return;
  const api = window.LaptopWorth;
  const output = document.getElementById("value-result");
  const resultTitle = document.getElementById("value-result-title");

  function makeDetails(summaryText, content) {
    const details = document.createElement("details");
    details.className = "result-details";
    const summary = document.createElement("summary");
    summary.textContent = summaryText;
    const body = document.createElement("div");
    body.className = "details-content";
    body.append(content);
    details.append(summary, body);
    return details;
  }

  function renderRangeBar(result) {
    const range = result.empirical_price_range;
    const low = Number(range.lower_bound);
    const high = Number(range.upper_bound);
    const actual = Number(result.actual_price);
    const predicted = Number(result.predicted_price);
    const max = Math.max(high, actual, predicted, 1);
    const percent = (value) => Math.max(0, Math.min(100, value / max * 100));
    const section = document.createElement("section");
    section.className = "prediction-range";
    api.appendText(section, "strong", "예상 가격 참고 범위");

    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 1000 36");
    svg.setAttribute("role", "img");
    svg.setAttribute(
      "aria-label",
      `참고 범위 ${api.formatPrice(low)}에서 ${api.formatPrice(high)}. 예상 가격 ${api.formatPrice(predicted)}, 판매 가격 ${api.formatPrice(actual)}`
    );
    svg.classList.add("range-svg");
    const band = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    band.setAttribute("x", String(percent(low) * 10));
    band.setAttribute("y", "12");
    band.setAttribute("width", String(Math.max(8, (high - low) / max * 1000)));
    band.setAttribute("height", "12");
    band.setAttribute("rx", "6");
    band.setAttribute("fill", "#b8c8ed");
    const predictedMarker = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    predictedMarker.setAttribute("cx", String(percent(predicted) * 10));
    predictedMarker.setAttribute("cy", "9");
    predictedMarker.setAttribute("r", "6");
    predictedMarker.setAttribute("fill", "#1d1d1f");
    predictedMarker.setAttribute("stroke", "#ffffff");
    predictedMarker.setAttribute("stroke-width", "2");
    const actualMarker = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    actualMarker.setAttribute("x", String(percent(actual) * 10 - 6));
    actualMarker.setAttribute("y", "22");
    actualMarker.setAttribute("width", "12");
    actualMarker.setAttribute("height", "12");
    actualMarker.setAttribute("rx", "2");
    actualMarker.setAttribute("fill", "#2458d3");
    actualMarker.setAttribute("stroke", "#ffffff");
    actualMarker.setAttribute("stroke-width", "2");
    svg.append(band, predictedMarker, actualMarker);
    section.append(svg);

    const labels = document.createElement("div");
    labels.className = "range-labels range-end-labels";
    api.appendText(labels, "span", `하한 ${api.formatPrice(low)}`);
    api.appendText(labels, "span", `상한 ${api.formatPrice(high)}`);
    section.append(labels);

    const legend = document.createElement("div");
    legend.className = "price-marker-legend";
    const predictedLegend = document.createElement("span");
    predictedLegend.className = "price-marker-legend-item";
    api.appendText(predictedLegend, "span", "", "price-marker-dot prediction-marker");
    api.appendText(predictedLegend, "span", `예상 가격 ${api.formatPrice(predicted)}`);
    const actualLegend = document.createElement("span");
    actualLegend.className = "price-marker-legend-item";
    api.appendText(actualLegend, "span", "", "price-marker-dot sale-marker");
    api.appendText(actualLegend, "span", `판매 가격 ${api.formatPrice(actual)}`);
    legend.append(predictedLegend, actualLegend);
    section.append(legend);
    return section;
  }

  function applySavedSpecification() {
    let saved;
    try {
      saved = JSON.parse(sessionStorage.getItem("laptopworth:last-specification") || "null");
    } catch {
      saved = null;
    }
    if (!saved) return;
    const brand = form.elements.namedItem("Brand");
    const model = form.elements.namedItem("Model");
    brand.value = saved.Brand || "";
    brand.dispatchEvent(new Event("change"));
    model.value = saved.Model || "";
    for (const field of ["CPU", "GPU", "RAM", "Storage", "Screen", "Status", "Storage type", "Touch"]) {
      const input = form.elements.namedItem(field);
      if (input) input.value = saved[field] ?? "";
    }
    api.setStatus(form, "가격 예측에서 선택한 사양을 가져왔습니다.");
  }

  function directionalDifference(result) {
    const differenceCents = Math.round(Number(result.price_difference) * 100);
    if (differenceCents === 0) return "판매 가격과 예상 가격이 같아요.";
    const percentage = Math.abs(Number(result.value_percentage));
    const direction = differenceCents > 0 ? "저렴" : "높음";
    return `예상 가격보다 ${api.formatNumber(percentage)}% ${direction}`;
  }

  function renderResult(result) {
    const titles = {
      below_empirical_range: "예상보다 저렴한 가격이에요.",
      within_empirical_range: "일반적인 예측 오차 범위 안에 있어요.",
      above_empirical_range: "예상보다 높은 가격이에요.",
    };
    const title = titles[result.value_classification] || "가격 비교 결과";
    resultTitle.textContent = title;
    output.replaceChildren();

    const differenceText = directionalDifference(result);
    let interpretation;
    if (result.value_classification === "below_empirical_range") {
      interpretation = `판매 가격은 ${differenceText}해요. 참고 범위보다 낮은 가격이지만, 제품 상태와 판매 조건도 함께 확인해 주세요.`;
    } else if (result.value_classification === "above_empirical_range") {
      interpretation = `판매 가격은 ${differenceText.replace("높음", "높아요")}. 참고 범위보다 높은 가격이지만, 이 결과만으로 구매 여부를 단정할 수는 없습니다.`;
    } else if (Math.round(Number(result.price_difference) * 100) === 0) {
      interpretation = "판매 가격과 예상 가격이 같아요. 이 비교만으로 제품의 가치를 모두 판단할 수는 없습니다.";
    } else {
      const direction = Number(result.price_difference) > 0 ? "조금 저렴하지만" : "조금 높지만";
      interpretation = `예상 가격보다 ${direction}, 모델의 예측 오차를 고려하면 특별히 저렴한 제품이라고 판단하기는 어렵습니다.`;
    }
    api.appendText(output, "p", interpretation, "result-interpretation");

    for (const [label, value] of [
      ["예상 가격", api.formatPrice(result.predicted_price)],
      ["판매 가격", api.formatPrice(result.actual_price)],
      [
        "예상 가격 - 판매 가격",
        `${Number(result.price_difference) > 0 ? "+" : ""}${api.formatPrice(result.price_difference)}`,
      ],
      ["가격 차이 해석", differenceText],
    ]) {
      const row = document.createElement("div");
      row.className = "result-row";
      api.appendText(row, "span", label);
      api.appendText(row, "strong", value);
      output.append(row);
    }
    output.append(renderRangeBar(result));

    const technical = document.createElement("div");
    api.appendText(technical, "p", result.explanation || "가격 비교는 과거 데이터와 예측 오차를 기준으로 합니다.");
    const warnings = result.warnings || [];
    for (const warning of warnings) {
      api.appendText(technical, "p", warning.message_ko);
    }
    output.append(makeDetails("계산 방식과 데이터 한계", technical));
  }

  form.addEventListener("input", () => {
    if (output.childElementCount > 0) {
      output.replaceChildren();
      resultTitle.textContent = "가격을 비교해 보세요";
      api.appendText(output, "p", "입력이 변경되었습니다. 다시 분석해 주세요.", "empty-state");
    }
    api.setStatus(form, "입력이 변경되었습니다. 다시 분석해 주세요.");
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!form.reportValidity()) return;
    const button = form.querySelector('button[type="submit"]');
    button.disabled = true;
    output.replaceChildren();
    output.setAttribute("aria-busy", "true");
    resultTitle.textContent = "가격을 비교하고 있어요";
    api.appendText(output, "p", "과거 데이터와 예측 범위를 확인 중입니다.", "empty-state");
    api.setStatus(form, "가격을 비교하는 중입니다.");
    try {
      const result = await api.requestJson("/api/value", {
        method: "POST",
        body: JSON.stringify({
          user_input: api.readSpecs(form),
          actual_price: Number(form.elements.namedItem("actual_price").value),
        }),
      });
      renderResult(result);
      api.setStatus(form, "가격 비교를 완료했습니다.", "success");
    } catch (error) {
      output.replaceChildren();
      resultTitle.textContent = "가격 비교를 완료하지 못했어요";
      api.appendText(output, "p", error.message, "notice notice-warning");
      api.setStatus(form, error.message, "error");
    } finally {
      output.setAttribute("aria-busy", "false");
      button.disabled = false;
    }
  });

  api.loadSpecForm(form, applySavedSpecification);
})();
