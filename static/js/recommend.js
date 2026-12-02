(() => {
  "use strict";
  const form = document.getElementById("recommend-form");
  if (!form) return;
  const api = window.LaptopWorth;
  const results = document.getElementById("recommend-results");
  const count = document.getElementById("recommend-count");
  const dock = document.getElementById("compare-dock");
  const compareStorageKey = "laptopworth:compare-keys";
  let currentOffset = 0;
  let hasSearched = false;
  const pageSize = 12;
  const statusLabels = { new: "신품", refurbished: "리퍼" };
  const storageTypeLabels = { ssd: "SSD" };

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

  function readCompareKeys() {
    try {
      const values = JSON.parse(localStorage.getItem(compareStorageKey) || "[]");
      return Array.isArray(values) ? values.filter((item) => typeof item === "string").slice(0, 4) : [];
    } catch {
      return [];
    }
  }

  function saveCompareKeys(keys) {
    localStorage.setItem(compareStorageKey, JSON.stringify([...new Set(keys)].slice(0, 4)));
    updateDock();
  }

  function updateDock() {
    const keys = readCompareKeys();
    dock.hidden = keys.length === 0;
    document.getElementById("compare-selection-count").textContent = `비교 대상 ${keys.length}개`;
  }

  function addSelectValues(select, values, placeholder) {
    const options = [new Option(placeholder, "")];
    for (const value of values) {
      if (value && typeof value === "object") {
        const label = select.name === "brand"
          ? api.formatBrand(value.value)
          : select.name === "model"
            ? api.formatProductLine(value.value)
            : value.label;
        options.push(new Option(label, value.value));
      } else {
        const label = select.name === "brand"
          ? api.formatBrand(value)
          : select.name === "model"
            ? api.formatProductLine(value)
            : value;
        options.push(new Option(label, value));
      }
    }
    select.replaceChildren(...options);
  }

  async function loadFilters() {
    const data = await api.requestJson("/api/recommend/options");
    const facets = data.filters;
    const pairs = data.brand_model_combinations || [];
    addSelectValues(document.getElementById("filter-brand"), facets.brand, "전체 브랜드");
    addSelectValues(document.getElementById("filter-model"), facets.model, "전체 제품군");
    addSelectValues(document.getElementById("filter-cpu-family"), facets.cpu_family, "전체 CPU 계열");
    addSelectValues(document.getElementById("filter-gpu-family"), facets.gpu_family, "전체 GPU 계열");
    addSelectValues(document.getElementById("filter-status"), facets.status, "전체 상태");
    addSelectValues(document.getElementById("filter-storage-type"), facets.storage_type, "전체 유형");
    addSelectValues(document.getElementById("filter-touch"), facets.touch, "전체");
    api.configureCombobox(
      document.getElementById("filter-cpu-model"),
      data.cpu_model_options,
      { selectOnly: true }
    );
    api.configureCombobox(
      document.getElementById("filter-gpu-model"),
      data.gpu_model_options,
      { selectOnly: true }
    );
    const brand = document.getElementById("filter-brand");
    const model = document.getElementById("filter-model");
    brand.addEventListener("change", () => {
      const allowed = pairs.filter((pair) => !brand.value || pair.brand === brand.value).map((pair) => pair.model);
      const selected = model.value;
      const options = [new Option("전체 제품군", "")];
      for (const value of [...new Set(allowed)].sort()) {
        options.push(new Option(api.formatProductLine(value), value));
      }
      model.replaceChildren(...options);
      if (allowed.includes(selected)) model.value = selected;
    });
    document.getElementById("min-ram").min = String(data.numeric_ranges.RAM.minimum);
    document.getElementById("min-ram").max = String(data.numeric_ranges.RAM.maximum);
    document.getElementById("min-storage").min = "0";
    document.getElementById("min-storage").max = String(data.numeric_ranges.Storage.maximum);
    document.getElementById("screen-min").min = String(data.numeric_ranges.Screen.minimum);
    document.getElementById("screen-min").max = String(data.numeric_ranges.Screen.maximum);
    document.getElementById("screen-max").min = String(data.numeric_ranges.Screen.minimum);
    document.getElementById("screen-max").max = String(data.numeric_ranges.Screen.maximum);
    updateDock();
  }

  function getFilters() {
    const names = [
      "min_ram", "min_storage", "screen_min", "screen_max", "gpu_model",
      "gpu_family", "cpu_model", "cpu_family", "brand", "model", "status",
      "storage_type", "touch",
    ];
    const filters = {};
    for (const name of names) {
      const element = form.elements.namedItem(name);
      if (!element || element.value === "") continue;
      filters[name] = ["min_ram", "min_storage", "screen_min", "screen_max"].includes(name)
        ? Number(element.value)
        : element.value;
    }
    return filters;
  }

  function createRecommendationCard(item) {
    const card = document.createElement("article");
    card.className = "panel recommendation-card";
    api.appendText(
      card,
      "p",
      `${api.formatBrand(item.Brand)} · ${api.formatProductLine(item.Model)}`,
      "eyebrow"
    );
    api.appendText(card, "h3", `${item.cpu_family || "CPU 정보 없음"} ${item.cpu_model || ""}`.trim());
    const price = document.createElement("div");
    price.className = "recommendation-price";
    api.appendText(price, "span", "과거 관측 가격 중앙값");
    api.appendText(price, "strong", api.formatPrice(item.observed_price_median), "price-highlight");
    card.append(price);

    const specs = document.createElement("dl");
    specs.className = "spec-list";
    const storageType = storageTypeLabels[item["Storage type"]] || item["Storage type"] || "";
    const values = [
      ["GPU", item.gpu_model],
      ["RAM", `${api.formatNumber(item.RAM)} GB`],
      ["저장 용량", `${api.formatNumber(item.Storage)} GB ${storageType}`],
      ["화면", `${api.formatNumber(item.Screen)} 인치`],
      ["상태", statusLabels[item.Status] || item.Status || "미상"],
      ["관측 가격 범위", `${api.formatPrice(item.observed_price_min)}–${api.formatPrice(item.observed_price_max)}`],
      ["관측 수", item.source_observation_count],
      ["과거 비교 지표", api.formatPercent(item.oof_value_percentage_median)],
    ];
    for (const [label, value] of values) {
      api.appendText(specs, "dt", label);
      api.appendText(specs, "dd", value ?? "미상");
    }
    card.append(specs);
    const technical = document.createElement("div");
    api.appendText(technical, "p", item.ranking_note || "교차 검증 자료를 활용한 사양 그룹 비교입니다.");
    api.appendText(
      technical,
      "p",
      "과거 데이터의 교차 검증 예측을 활용한 비교 지표이며, 현재 판매 가격이나 제품 품질을 뜻하지 않습니다.",
      "fine-print"
    );
    card.append(makeDetails("과거 비교 지표란?", technical));
    const label = document.createElement("label");
    label.className = "select-compare";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.value = item.specification_key;
    checkbox.checked = readCompareKeys().includes(item.specification_key);
    checkbox.addEventListener("change", () => {
      const keys = readCompareKeys();
      if (checkbox.checked && !keys.includes(checkbox.value)) {
        if (keys.length >= 4) {
          checkbox.checked = false;
          api.setStatus(form, "비교는 최대 4개까지 선택할 수 있습니다.", "error");
          return;
        }
        keys.push(checkbox.value);
      } else if (!checkbox.checked) {
        keys.splice(keys.indexOf(checkbox.value), 1);
      }
      saveCompareKeys(keys);
    });
    label.append(checkbox, document.createTextNode("비교 목록에 추가"));
    card.append(label);
    return card;
  }

  async function search(append = false) {
    if (!append) {
      currentOffset = 0;
      results.replaceChildren();
      count.textContent = "조건을 확인하고 있습니다.";
      api.appendText(results, "p", "조건에 맞는 과거 사례를 찾고 있습니다.", "empty-state");
    }
    const payload = {
      max_budget: Number(form.elements.namedItem("max_budget").value),
      filters: getFilters(),
      sort_by: form.elements.namedItem("sort_by").value,
      limit: pageSize,
      offset: currentOffset,
    };
    api.setStatus(form, "데이터 카탈로그에서 조건을 확인하는 중입니다.");
    results.setAttribute("aria-busy", "true");
    try {
      const data = await api.requestJson("/api/recommend", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      hasSearched = true;
      count.textContent = `조건에 맞는 사양 그룹 ${data.count}개`;
      if (!data.count && !append) {
        results.replaceChildren();
        const empty = document.createElement("div");
        empty.className = "recommend-empty";
        api.appendText(empty, "strong", "조건에 맞는 노트북을 찾지 못했어요.");
        api.appendText(empty, "p", "최대 예산을 높이거나 일부 선택 조건을 변경해 보세요.");
        results.append(empty);
      } else {
        if (!append) results.replaceChildren();
        for (const item of data.recommendations) {
          results.append(createRecommendationCard(item));
        }
      }
      currentOffset = data.offset + data.recommendations.length;
      document.getElementById("load-more").hidden = !data.has_more;
      api.setStatus(form, data.message_ko, data.count ? "success" : undefined);
      if (!append) {
        document.getElementById("recommend-results-heading").scrollIntoView({
          behavior: "smooth",
          block: "start",
        });
      }
    } catch (error) {
      if (!append) results.replaceChildren();
      count.textContent = "검색 결과를 불러오지 못했습니다.";
      api.appendText(results, "p", error.message, "notice notice-warning");
      document.getElementById("load-more").hidden = true;
      api.setStatus(form, error.message, "error");
    } finally {
      results.removeAttribute("aria-busy");
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (form.reportValidity()) search(false);
  });
  document.getElementById("load-more").addEventListener("click", () => {
    if (hasSearched) search(true);
  });
  document.getElementById("reset-filters").addEventListener("click", () => {
    window.setTimeout(() => {
      results.replaceChildren();
      count.textContent = "조건을 입력해 검색하세요.";
      document.getElementById("load-more").hidden = true;
      hasSearched = false;
      api.setStatus(form, "필터를 초기화했습니다.");
    }, 0);
  });
  document.getElementById("clear-comparison").addEventListener("click", () => saveCompareKeys([]));

  const searchButton = form.querySelector('button[type="submit"]');
  const retryButton = document.getElementById("retry-recommend-options");
  async function initializeFilters() {
    searchButton.disabled = true;
    retryButton.hidden = true;
    form.setAttribute("aria-busy", "true");
    api.setStatus(form, "추천 선택지를 불러오는 중입니다.");
    try {
      await loadFilters();
      form.dataset.optionsReady = "true";
      searchButton.disabled = false;
      api.setStatus(form, "검색 조건을 입력해 주세요.");
    } catch (error) {
      form.dataset.optionsReady = "false";
      retryButton.hidden = false;
      api.setStatus(
        form,
        `추천 선택지를 불러오지 못했습니다. 연결을 확인하고 다시 시도해 주세요. ${error.message}`,
        "error"
      );
    } finally {
      form.removeAttribute("aria-busy");
    }
  }
  retryButton.addEventListener("click", initializeFilters);
  initializeFilters();
})();
