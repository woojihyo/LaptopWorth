(() => {
  "use strict";
  const form = document.getElementById("predict-form");
  if (!form) return;

  const api = window.LaptopWorth;
  const output = document.getElementById("prediction-result");
  const resultTitle = document.getElementById("prediction-result-title");

  function makeSpan(text) {
    const span = document.createElement("span");
    span.textContent = text;
    return span;
  }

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

  function renderRange(container, range, center) {
    const section = document.createElement("section");
    section.className = "prediction-range";
    api.appendText(section, "strong", "예상 가격 참고 범위");

    const low = Number(range.lower_bound);
    const high = Number(range.upper_bound);
    const middle = Number(center);
    const scale = Math.max(high, middle, 1);
    const start = Math.max(0, Math.min(100, (low / scale) * 100));
    const end = Math.max(start, Math.min(100, (high / scale) * 100));
    const marker = Math.max(start, Math.min(end, (middle / scale) * 100));
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 1000 36");
    svg.setAttribute("role", "img");
    svg.setAttribute(
      "aria-label",
      `참고 범위 ${api.formatPrice(low)}에서 ${api.formatPrice(high)}, 예상 가격 ${api.formatPrice(middle)}`
    );
    svg.classList.add("range-svg");
    const band = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    band.setAttribute("x", String(start * 10));
    band.setAttribute("y", "12");
    band.setAttribute("width", String(Math.max(8, (end - start) * 10)));
    band.setAttribute("height", "12");
    band.setAttribute("rx", "6");
    band.setAttribute("fill", "#b8c8ed");
    const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    dot.setAttribute("cx", String(marker * 10));
    dot.setAttribute("cy", "18");
    dot.setAttribute("r", "9");
    dot.setAttribute("fill", "#2458d3");
    dot.setAttribute("stroke", "#ffffff");
    dot.setAttribute("stroke-width", "3");
    svg.append(band, dot);
    section.append(svg);

    const labels = document.createElement("div");
    labels.className = "range-point-labels";
    for (const [text, edgeClass] of [
      [`하한 ${api.formatPrice(low)}`, "range-start"],
      [`예상 ${api.formatPrice(middle)}`, ""],
      [`상한 ${api.formatPrice(high)}`, "range-end"],
    ]) {
      const label = makeSpan(text);
      label.className = `range-point-label ${edgeClass}`.trim();
      labels.append(label);
    }
    section.append(labels);
    api.appendText(
      section,
      "p",
      "과거 검증에서 발생한 예측 오차를 고려한 가격 범위입니다. 실제 가격이 반드시 이 범위에 포함되는 것은 아닙니다.",
      "range-description"
    );
    const method = document.createElement("p");
    method.textContent = `${range.percentile}번째 잔차 백분위수를 기준으로 계산한 경험적 참고 범위입니다. 통계적 신뢰구간이나 실제 가격의 보장 범위는 아닙니다.`;
    section.append(makeDetails("참고 범위는 어떻게 계산했나요?", method));
    container.append(section);
  }

  function renderWarnings(container, warnings) {
    if (!warnings.length) return;
    const rareWarnings = warnings.filter((warning) =>
      /RARE|UNSEEN|SPARSE/i.test(String(warning.code || ""))
    );
    const otherWarnings = warnings.filter((warning) => !rareWarnings.includes(warning));

    if (rareWarnings.length) {
      const notice = document.createElement("aside");
      notice.className = "notice notice-warning rarity-notice";
      notice.setAttribute("role", "note");
      api.appendText(notice, "span", "!", "warning-icon");
      const content = document.createElement("div");
      api.appendText(content, "h3", "이 사양은 데이터가 적어요.");
      api.appendText(
        content,
        "p",
        "비슷한 CPU와 GPU 조합이 학습 자료에서 드물게 나타났습니다. 따라서 예상 가격과 실제 가격의 차이가 클 수 있습니다."
      );
      const technical = document.createElement("div");
      for (const warning of rareWarnings) {
        api.appendText(technical, "p", warning.message_ko);
      }
      content.append(makeDetails("빈도와 검증에 관한 자세한 안내", technical));
      notice.append(content);
      container.append(notice);
    }

    if (otherWarnings.length) {
      const technical = document.createElement("div");
      for (const warning of otherWarnings) {
        api.appendText(technical, "p", warning.message_ko);
      }
      container.append(makeDetails("추가 데이터 및 입력 안내", technical));
    }
  }

  function renderModelDetails(container, result) {
    const details = document.createElement("div");
    for (const [label, value] of [
      ["Ridge 모델 예측", result.ridge_prediction],
      ["Gradient Boosting 모델 예측", result.gradient_boosting_prediction],
      ["두 모델의 예측 차이", result.model_prediction_difference],
    ]) {
      const row = document.createElement("div");
      row.className = "result-row";
      api.appendText(row, "span", label);
      api.appendText(row, "strong", api.formatPrice(value));
      details.append(row);
    }
    api.appendText(
      details,
      "p",
      "두 모델의 예측 차이는 모델 간 결과를 보여주는 값이며, 예측의 신뢰도나 정확도를 나타내지 않습니다.",
      "fine-print"
    );
    container.append(makeDetails("상세 모델 분석", details));
  }

  function renderSuccess(userInput, result) {
    output.replaceChildren();
    resultTitle.textContent = `${api.formatBrand(userInput.Brand)} ${api.formatProductLine(userInput.Model)} 예상 가격`;

    const summary = [
      userInput.CPU,
      userInput.GPU,
      `RAM ${api.formatNumber(userInput.RAM)} GB`,
      `저장 공간 ${api.formatNumber(userInput.Storage)} GB`,
    ].filter(Boolean);
    api.appendText(output, "p", summary.join(" · "), "result-spec-summary");
    api.appendText(output, "p", api.formatPrice(result.predicted_price), "result-emphasis");
    api.appendText(
      output,
      "p",
      "입력한 사양과 과거 데이터의 관계를 바탕으로 계산한 예상 가격입니다. 실제 판매 가격과 다를 수 있어요.",
      "result-interpretation"
    );
    renderRange(output, result.selected_empirical_price_range, result.predicted_price);
    renderWarnings(output, result.warnings || []);

    const link = document.createElement("a");
    link.className = "button button-secondary result-action";
    link.href = "/value";
    link.textContent = "실제 판매 가격과 비교하기";
    sessionStorage.setItem("laptopworth:last-specification", JSON.stringify(userInput));
    output.append(link);
    renderModelDetails(output, result);
  }

  form.addEventListener("input", clearForChangedInput);
  form.addEventListener("change", clearForChangedInput);
  function clearForChangedInput() {
    if (output.childElementCount > 0) {
      output.replaceChildren();
      resultTitle.textContent = "예상 가격을 확인해 보세요";
      const message = document.createElement("p");
      message.className = "empty-state";
      message.textContent = "사양이 변경되었습니다. 새 결과를 확인하려면 다시 예측해 주세요.";
      output.append(message);
      api.setStatus(form, "입력이 바뀌어 이전 결과를 지웠습니다.");
    }
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!form.reportValidity()) return;
    const button = form.querySelector('button[type="submit"]');
    button.disabled = true;
    output.setAttribute("aria-busy", "true");
    output.replaceChildren();
    resultTitle.textContent = "예상 가격을 계산하고 있어요";
    api.appendText(output, "p", "과거 데이터와 예측 모델을 바탕으로 계산 중입니다.", "empty-state");
    api.setStatus(form, "기존 모델로 예측하는 중입니다.");
    try {
      const userInput = api.readSpecs(form);
      const percentile = Number(form.elements.namedItem("percentile").value);
      const result = await api.requestJson("/api/predict", {
        method: "POST",
        body: JSON.stringify({ user_input: userInput, percentile }),
      });
      renderSuccess(userInput, result);
      api.setStatus(form, "예측을 완료했습니다.", "success");
    } catch (error) {
      output.replaceChildren();
      resultTitle.textContent = "예측을 완료하지 못했어요";
      api.appendText(output, "p", error.message, "notice notice-warning");
      api.setStatus(form, error.message, "error");
    } finally {
      output.setAttribute("aria-busy", "false");
      button.disabled = false;
    }
  });

  api.loadSpecForm(form);
})();
