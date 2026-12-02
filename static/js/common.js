(() => {
  "use strict";

  const numberFormat = new Intl.NumberFormat("ko-KR", {
    maximumFractionDigits: 2,
  });
  const priceFormat = new Intl.NumberFormat("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  const brandNames = {
    acer: "Acer",
    asus: "ASUS",
    "deep gaming": "Deep Gaming",
    gigabyte: "GIGABYTE",
    hp: "HP",
    lenovo: "Lenovo",
    medion: "Medion",
    msi: "MSI",
    pccom: "Pccom",
    razer: "Razer",
  };
  const productLineNames = {
    a7: "A7",
    aorus: "AORUS",
    beast: "Beast",
    blade: "Blade",
    bravo: "Bravo",
    crosshair: "Crosshair",
    delta: "Delta",
    deputy: "Deputy",
    erazer: "Erazer",
    g5: "G5",
    g7: "G7",
    katana: "Katana",
    legion: "Legion",
    leopard: "Leopard",
    loq: "LOQ",
    nitro: "Nitro",
    nubian: "Nubian",
    omen: "OMEN",
    predator: "Predator",
    pulse: "Pulse",
    raider: "Raider",
    revolt: "Revolt",
    rog: "ROG",
    stealth: "Stealth",
    thin: "Thin",
    titan: "Titan",
    tuf: "TUF",
    vector: "Vector",
    victus: "Victus",
  };

  async function requestJson(path, options = {}) {
    const response = await fetch(path, {
      ...options,
      headers: {
        Accept: "application/json",
        ...(options.body ? { "Content-Type": "application/json" } : {}),
        ...(options.headers || {}),
      },
    });
    let payload;
    try {
      payload = await response.json();
    } catch {
      throw new Error("서버 응답을 읽을 수 없습니다.");
    }
    if (!response.ok || !payload.ok) {
      throw new Error(
        payload && payload.error && payload.error.message_ko
          ? payload.error.message_ko
          : "요청을 처리할 수 없습니다."
      );
    }
    return payload.data;
  }

  function makeOption(value, label) {
    const option = document.createElement("option");
    option.value = String(value);
    option.textContent = String(label);
    return option;
  }

  function replaceOptions(select, values, placeholder) {
    const options = [makeOption("", placeholder)];
    for (const item of values) {
      if (item && typeof item === "object") {
        options.push(makeOption(item.value, item.label));
      } else {
        const label = select.name === "Brand"
          ? formatBrand(item)
          : select.name === "Model"
            ? formatProductLine(item)
            : item;
        options.push(makeOption(item, label));
      }
    }
    select.replaceChildren(...options);
  }

  function updateModels(select, brand, combinations) {
    const selected = select.value;
    const models = combinations
      .filter((pair) => !brand || pair.brand === brand)
      .map((pair) => pair.model);
    replaceOptions(select, [...new Set(models)], "제품군 선택");
    if (models.includes(selected)) {
      select.value = selected;
    }
  }

  function configureCombobox(input, source, { selectOnly = false } = {}) {
    if (input.dataset.comboboxReady === "true") return;
    const wrapper = input.closest("[data-combobox]");
    const popup = wrapper.querySelector(".combobox-popup");
    const listbox = popup.querySelector('[role="listbox"]');
    const resultCount = popup.querySelector("[data-combobox-count]");
    const items = source.map((item) => (
      item && typeof item === "object"
        ? { value: String(item.value), label: String(item.label) }
        : { value: String(item), label: String(item) }
    ));
    let visibleItems = [];
    let activeIndex = -1;

    function setValidity() {
      if (!selectOnly || !input.value) {
        input.setCustomValidity("");
        return;
      }
      const match = items.find(
        (item) => item.value.toLocaleLowerCase() === input.value.toLocaleLowerCase()
      );
      input.setCustomValidity(
        match ? "" : "목록에 있는 CPU 또는 GPU 모델을 선택해 주세요."
      );
    }

    function close() {
      popup.hidden = true;
      input.setAttribute("aria-expanded", "false");
      input.removeAttribute("aria-activedescendant");
      activeIndex = -1;
    }

    function positionPopup() {
      if (popup.hidden) return;
      const bounds = wrapper.getBoundingClientRect();
      const maximumHeight = Math.min(260, window.innerHeight * 0.45);
      const desiredHeight = Math.min(popup.scrollHeight, maximumHeight);
      const spaceBelow = Math.max(0, window.innerHeight - bounds.bottom - 8);
      const spaceAbove = Math.max(0, bounds.top - 8);
      const opensAbove = spaceBelow < desiredHeight && spaceAbove > spaceBelow;
      const availableSpace = opensAbove ? spaceAbove : spaceBelow;
      popup.dataset.placement = opensAbove ? "above" : "below";
      popup.style.maxHeight = `${Math.max(1, Math.min(maximumHeight, availableSpace))}px`;
    }

    function select(index) {
      const item = visibleItems[index];
      if (!item) return;
      input.value = item.value;
      setValidity();
      input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new Event("change", { bubbles: true }));
      close();
    }

    function render(query = "") {
      const term = query.trim().toLocaleLowerCase();
      visibleItems = items.filter((item) => (
        item.label.toLocaleLowerCase().includes(term)
        || item.value.toLocaleLowerCase().includes(term)
      ));
      listbox.replaceChildren();
      resultCount.textContent = `검색 결과 ${visibleItems.length}개`;
      visibleItems.forEach((item, index) => {
        const option = document.createElement("li");
        option.id = `${listbox.id}-option-${index}`;
        option.className = "combobox-option";
        option.setAttribute("role", "option");
        option.setAttribute("aria-selected", String(index === activeIndex));
        option.textContent = item.label;
        option.addEventListener("pointerdown", (event) => event.preventDefault());
        option.addEventListener("click", () => select(index));
        listbox.append(option);
      });
      popup.hidden = false;
      input.setAttribute("aria-expanded", "true");
      input.removeAttribute("aria-activedescendant");
      activeIndex = -1;
      positionPopup();
    }

    input.addEventListener("focus", () => render(input.value));
    input.addEventListener("input", () => {
      setValidity();
      render(input.value);
    });
    input.addEventListener("blur", () => {
      if (selectOnly && input.value) {
        const match = items.find(
          (item) => item.value.toLocaleLowerCase() === input.value.toLocaleLowerCase()
        );
        if (match) input.value = match.value;
        setValidity();
      }
    });
    input.form.addEventListener("reset", () => {
      window.setTimeout(() => {
        input.setCustomValidity("");
        close();
      }, 0);
    });
    input.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        if (!popup.hidden) {
          event.preventDefault();
          close();
        }
        return;
      }
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        if (popup.hidden) render(input.value);
        if (!visibleItems.length) return;
        const direction = event.key === "ArrowDown" ? 1 : -1;
        activeIndex = activeIndex < 0
          ? (direction > 0 ? 0 : visibleItems.length - 1)
          : (activeIndex + direction + visibleItems.length) % visibleItems.length;
        const activeOption = listbox.children[activeIndex];
        for (const [index, option] of Array.from(listbox.children).entries()) {
          option.setAttribute("aria-selected", String(index === activeIndex));
        }
        input.setAttribute("aria-activedescendant", activeOption.id);
        activeOption.scrollIntoView({ block: "nearest" });
        return;
      }
      if (event.key === "Enter" && !popup.hidden && visibleItems.length) {
        event.preventDefault();
        select(activeIndex < 0 ? 0 : activeIndex);
      }
    });
    window.addEventListener("resize", positionPopup);
    window.addEventListener("scroll", positionPopup, true);
    document.addEventListener("pointerdown", (event) => {
      if (!wrapper.contains(event.target)) close();
    });
    input.setCustomValidity("");
    input.dataset.comboboxReady = "true";
  }

  async function populateSpecForm(form) {
    const options = await requestJson("/api/options");
    const brandSelect = form.elements.namedItem("Brand");
    const modelSelect = form.elements.namedItem("Model");
    const pairs = options.brand_model_combinations;
    if (!Array.isArray(pairs) || !pairs.length) {
      throw new Error("브랜드와 제품군 선택지를 사용할 수 없습니다.");
    }
    for (const field of ["Status", "Storage type", "Touch"]) {
      if (!Array.isArray(options.categories[field]) || !options.categories[field].length) {
        throw new Error("필수 사양 선택지를 사용할 수 없습니다.");
      }
    }
    const brands = [...new Set(pairs.map((pair) => pair.brand))].sort();
    replaceOptions(brandSelect, brands, "브랜드 선택");
    replaceOptions(modelSelect, [], "제품군 선택");
    brandSelect.addEventListener("change", () =>
      updateModels(modelSelect, brandSelect.value, pairs)
    );
    updateModels(modelSelect, brandSelect.value, pairs);

    const categoryPlaceholders = {
      Status: "제품 상태 선택",
      "Storage type": "저장장치 유형 선택",
      Touch: "터치스크린 선택",
    };
    for (const [field, values] of Object.entries(options.categories)) {
      const select = form.elements.namedItem(field);
      if (select) {
        replaceOptions(select, values, categoryPlaceholders[field]);
      }
    }

    for (const field of ["CPU", "GPU"]) {
      const source = field === "CPU" ? options.cpu_options : options.gpu_options;
      if (!Array.isArray(source) || !source.length) {
        throw new Error(`${field} 선택지를 사용할 수 없습니다.`);
      }
      configureCombobox(form.elements.namedItem(field), source, { selectOnly: true });
    }

    for (const field of ["RAM", "Storage", "Screen"]) {
      const input = form.elements.namedItem(field);
      const range = options.numeric_ranges[field];
      input.min = field === "Storage" ? "0" : "0.01";
      const hint = form.querySelector(`[data-range="${field}"]`);
      if (hint) {
        hint.textContent = `개발 데이터 범위: ${numberFormat.format(range.minimum)}–${numberFormat.format(range.maximum)}`;
      }
    }
    form.dataset.optionsReady = "true";
    return options;
  }

  function loadSpecForm(form, onReady = () => {}) {
    const retryButton = form.querySelector("[data-retry-options]");
    const submitButton = form.querySelector('button[type="submit"]');
    async function load() {
      retryButton.hidden = true;
      submitButton.disabled = true;
      form.setAttribute("aria-busy", "true");
      setStatus(form, "입력 선택지를 불러오는 중입니다.");
      try {
        const options = await populateSpecForm(form);
        submitButton.disabled = false;
        setStatus(form, "입력 선택지를 불러왔습니다.", "success");
        onReady(options);
      } catch (error) {
        form.dataset.optionsReady = "false";
        retryButton.hidden = false;
        setStatus(
          form,
          `입력 선택지를 불러오지 못했습니다. 연결을 확인하고 다시 시도해 주세요. ${error.message}`,
          "error"
        );
      } finally {
        form.removeAttribute("aria-busy");
      }
    }
    retryButton.addEventListener("click", load);
    return load();
  }

  function readSpecs(form) {
    const fields = ["Brand", "Model", "CPU", "GPU", "RAM", "Storage", "Screen", "Status", "Storage type", "Touch"];
    const result = {};
    for (const name of fields) {
      const field = form.elements.namedItem(name);
      result[name] = ["RAM", "Storage", "Screen"].includes(name)
        ? Number(field.value)
        : field.value;
    }
    return result;
  }

  function setStatus(form, message, state = "") {
    const status = form.querySelector("[data-status]");
    status.textContent = message;
    if (state) {
      status.dataset.state = state;
    } else {
      delete status.dataset.state;
    }
  }

  function formatNumber(value) {
    const number = Number(value);
    return Number.isFinite(number) ? numberFormat.format(number) : "—";
  }

  function formatPrice(value) {
    const number = Number(value);
    if (!Number.isFinite(number)) return "—";
    const sign = number < 0 ? "−" : "";
    return `${sign}€${priceFormat.format(Math.abs(number))}*`;
  }

  function formatBrand(value) {
    const brand = String(value ?? "").trim();
    return brandNames[brand.toLocaleLowerCase()]
      || brand.replace(/\b[a-z]/g, (letter) => letter.toLocaleUpperCase());
  }

  function formatProductLine(value) {
    const productLine = String(value ?? "").trim();
    return productLineNames[productLine.toLocaleLowerCase()]
      || productLine.replace(/\b[a-z]/g, (letter) => letter.toLocaleUpperCase());
  }

  function formatPercent(value) {
    const number = Number(value);
    return Number.isFinite(number) ? `${numberFormat.format(number)}%` : "—";
  }

  function appendText(parent, tag, text, className = "") {
    const element = document.createElement(tag);
    element.textContent = String(text);
    if (className) {
      element.className = className;
    }
    parent.append(element);
    return element;
  }

  const menuButton = document.querySelector(".menu-toggle");
  if (menuButton) {
    const nav = document.getElementById("primary-navigation");
    menuButton.addEventListener("click", () => {
      const expanded = menuButton.getAttribute("aria-expanded") === "true";
      menuButton.setAttribute("aria-expanded", String(!expanded));
      nav.classList.toggle("is-open", !expanded);
      menuButton.querySelector(".sr-only").textContent = expanded ? "메뉴 열기" : "메뉴 닫기";
    });
  }

  window.LaptopWorth = {
    appendText,
    configureCombobox,
    formatBrand,
    formatNumber,
    formatPercent,
    formatPrice,
    formatProductLine,
    loadSpecForm,
    populateSpecForm,
    readSpecs,
    requestJson,
    setStatus,
  };
})();
