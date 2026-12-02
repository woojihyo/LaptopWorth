(() => {
  "use strict";
  const api = window.LaptopWorth;
  const status = document.getElementById("compare-status");
  const wrap = document.getElementById("compare-table-wrap");
  if (!status || !wrap) return;
  const storageKey = "laptopworth:compare-keys";
  const statusLabels = { new: "신품", refurbished: "리퍼" };
  const storageTypeLabels = { ssd: "SSD" };

  function readKeys() {
    try {
      const values = JSON.parse(localStorage.getItem(storageKey) || "[]");
      return Array.isArray(values) ? values.filter((value) => typeof value === "string").slice(0, 4) : [];
    } catch {
      return [];
    }
  }

  function addCell(row, tag, value) {
    const cell = document.createElement(tag);
    cell.textContent = String(value ?? "미상");
    row.append(cell);
  }

  function renderTable(items) {
    const fields = [
      ["브랜드 · 제품군", (item) => `${api.formatBrand(item.Brand)} · ${api.formatProductLine(item.Model)}`],
      ["CPU", (item) => `${item.cpu_family || ""} ${item.cpu_model || ""}`.trim()],
      ["GPU", (item) => item.gpu_model],
      ["RAM", (item) => `${api.formatNumber(item.RAM)} GB`],
      ["저장 용량", (item) => `${api.formatNumber(item.Storage)} GB ${storageTypeLabels[item["Storage type"]] || item["Storage type"] || ""}`],
      ["화면 크기", (item) => `${api.formatNumber(item.Screen)} 인치`],
      ["제품 상태", (item) => statusLabels[item.Status] || item.Status],
      ["관측 가격 중앙값", (item) => api.formatPrice(item.observed_price_median)],
      ["관측 가격 범위", (item) => `${api.formatPrice(item.observed_price_min)}–${api.formatPrice(item.observed_price_max)}`],
      ["관측 수", (item) => item.source_observation_count],
      ["과거 비교 지표", (item) => api.formatPercent(item.oof_value_percentage_median)],
    ];
    const table = document.createElement("table");
    table.className = "compare-table";
    const head = document.createElement("thead");
    const headRow = document.createElement("tr");
    addCell(headRow, "th", "비교 항목");
    const displayNames = items.map(
      (item) => `${api.formatBrand(item.Brand)} ${api.formatProductLine(item.Model)}`
    );
    const displayNameCounts = new Map();
    for (const displayName of displayNames) {
      displayNameCounts.set(displayName, (displayNameCounts.get(displayName) || 0) + 1);
    }
    for (const [index, item] of items.entries()) {
      const heading = document.createElement("th");
      const baseName = displayNames[index];
      const displayName = displayNameCounts.get(baseName) > 1
        ? `${baseName} · ${item.cpu_model || "CPU 미상"}`
        : baseName;
      api.appendText(heading, "span", displayName);
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "button button-secondary";
      remove.textContent = "비교에서 제거";
      remove.setAttribute("aria-label", `${displayName}을 비교에서 제거`);
      remove.addEventListener("click", () => {
        const keys = readKeys().filter((key) => key !== item.specification_key);
        localStorage.setItem(storageKey, JSON.stringify(keys));
        load();
      });
      heading.append(document.createElement("br"), remove);
      headRow.append(heading);
    }
    head.append(headRow);
    table.append(head);
    const body = document.createElement("tbody");
    for (const [label, getter] of fields) {
      const row = document.createElement("tr");
      addCell(row, "th", label);
      for (const item of items) addCell(row, "td", getter(item));
      body.append(row);
    }
    table.append(body);
    wrap.replaceChildren(table);
  }

  async function load() {
    const keys = readKeys();
    if (!keys.length) {
      wrap.replaceChildren();
      status.textContent = "비교 목록이 비어 있습니다. 구매 추천에서 비교 사양을 선택해 주세요.";
      return;
    }
    status.textContent = "검증된 카탈로그에서 사양을 불러오는 중입니다.";
    try {
      const data = await api.requestJson("/api/compare", {
        method: "POST",
        body: JSON.stringify({ specification_keys: keys }),
      });
      renderTable(data.comparisons);
      status.textContent = data.message_ko;
    } catch (error) {
      status.textContent = error.message;
    }
  }

  load();
})();
