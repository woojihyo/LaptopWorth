(() => {
  "use strict";
  const buttons = document.querySelectorAll("[data-chart-filter]");
  const cards = document.querySelectorAll(".chart-card[data-topic]");
  if (!buttons.length || !cards.length) return;

  for (const button of buttons) {
    button.addEventListener("click", () => {
      const selected = button.dataset.chartFilter;
      for (const item of buttons) {
        item.setAttribute("aria-pressed", String(item === button));
      }
      for (const card of cards) {
        card.hidden = selected !== "all" && card.dataset.topic !== selected;
      }
    });
  }
})();
