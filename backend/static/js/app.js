(() => {
  const I = window.I18N || {};
  const byId = (id) => document.getElementById(id);
  const lang = document.documentElement.lang || "en";
  const money = new Intl.NumberFormat(lang === "fr" ? "fr-FR" : "en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 2,
  });
  const shortDate = new Intl.DateTimeFormat(lang === "fr" ? "fr-FR" : "en-US", {
    day: "2-digit",
    month: "short",
  });
  let previewUrl = null;

  const showAlert = (id, message) => {
    const box = byId(id);
    box.textContent = message || "";
    box.hidden = !message;
  };

  const setLoading = (button, overlay, loading) => {
    if (button) {
      button.disabled = loading;
      button.classList.toggle("is-loading", loading);
      const label = button.querySelector(".btn-label");
      if (label && loading) label.dataset.original = label.textContent;
      if (label && loading) label.textContent = button.id === "stock-refresh" ? (I.stock_loading || "Loading…") : (I.skin_loading || "Loading…");
      if (label && !loading && label.dataset.original) label.textContent = label.dataset.original;
    }
    if (overlay) overlay.hidden = !loading;
  };

  const formatDate = (value) => shortDate.format(new Date(`${value}T00:00:00`));

  const renderProbabilities = (probabilities) => {
    const list = byId("prob-list");
    list.innerHTML = "";
    Object.entries(probabilities)
      .sort((a, b) => b[1] - a[1])
      .forEach(([name, value]) => {
        const row = document.createElement("div");
        row.className = "probability-row";
        row.innerHTML = `
          <span>${name}</span>
          <div class="probability-bar"><div class="probability-fill" style="width:${(value * 100).toFixed(1)}%"></div></div>
          <span class="probability-value">${(value * 100).toFixed(0)}%</span>
        `;
        list.appendChild(row);
      });
  };

  const renderPrediction = (data) => {
    byId("skin-empty").hidden = true;
    byId("skin-body").hidden = false;
    byId("pred-class").textContent = data.class;
    const percent = Math.round(data.confidence * 100);
    byId("pred-confidence").textContent = `${percent}%`;
    byId("pred-confidence").style.setProperty("--fill", `${percent}%`);
    renderProbabilities(data.probabilities);
  };

  const form = byId("skin-form");
  const input = byId("image-input");
  const preview = byId("preview");

  input.addEventListener("change", () => {
    const file = input.files && input.files[0];
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      showAlert("skin-alert", I.invalid_file || "Invalid file.");
      input.value = "";
      return;
    }
    showAlert("skin-alert", "");
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    preview.hidden = false;
  });

  ["dragenter", "dragover"].forEach((eventName) => {
    form.addEventListener(eventName, (event) => {
      event.preventDefault();
      form.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((eventName) => {
    form.addEventListener(eventName, (event) => {
      event.preventDefault();
      form.classList.remove("drag-over");
    });
  });

  form.addEventListener("drop", (event) => {
    const file = event.dataTransfer.files && event.dataTransfer.files[0];
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      showAlert("skin-alert", I.invalid_file || "Invalid file.");
      return;
    }
    input.files = event.dataTransfer.files;
    input.dispatchEvent(new Event("change"));
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const file = input.files && input.files[0];
    if (!file) {
      showAlert("skin-alert", I.no_file || "Choose an image first.");
      return;
    }
    showAlert("skin-alert", "");
    setLoading(byId("skin-submit"), byId("skin-loading"), true);
    try {
      const data = new FormData();
      data.append("image", file);
      const response = await fetch("/api/predict", { method: "POST", body: data });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || I.error_predict);
      renderPrediction(payload);
    } catch (error) {
      showAlert("skin-alert", error.message || I.error_predict || "Prediction failed.");
    } finally {
      setLoading(byId("skin-submit"), byId("skin-loading"), false);
    }
  });

  const renderChart = (history, forecast) => {
    const chart = byId("chart");
    const width = 620;
    const height = 176;
    const pad = 10;
    const combined = history.concat(forecast);
    const values = combined.map((item) => item.value);
    const min = Math.min(...values);
    const max = Math.max(...values);
    const span = Math.max(max - min, 1);
    const x = (index) => pad + (index * (width - pad * 2)) / Math.max(combined.length - 1, 1);
    const y = (value) => height - pad - ((value - min) / span) * (height - pad * 2);
    const actualPoints = history.map((item, index) => `${x(index).toFixed(1)},${y(item.value).toFixed(1)}`).join(" ");
    const forecastStart = history.length - 1;
    const forecastPoints = forecast
      .map((item, index) => `${x(forecastStart + index).toFixed(1)},${y(item.value).toFixed(1)}`)
      .join(" ");
    const area = `M ${x(forecastStart)} ${height - pad} L ${forecastPoints.replaceAll(" ", " L ")} L ${x(combined.length - 1)} ${height - pad} Z`;

    chart.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" preserveAspectRatio="none" role="img" aria-label="${I.chart_title || "Forecast chart"}">
        <defs>
          <linearGradient id="areaFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="#ec4899" stop-opacity="0.24"></stop>
            <stop offset="100%" stop-color="#ec4899" stop-opacity="0"></stop>
          </linearGradient>
        </defs>
        <line x1="${pad}" y1="${height - pad}" x2="${width - pad}" y2="${height - pad}" stroke="#e8e3f5"></line>
        <line x1="${pad}" y1="${pad}" x2="${width - pad}" y2="${pad}" stroke="#f1edfa"></line>
        <path d="${area}" fill="url(#areaFill)"></path>
        <polyline points="${actualPoints}" fill="none" stroke="#7c3aed" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round"></polyline>
        <polyline points="${forecastPoints}" fill="none" stroke="#ec4899" stroke-width="2.6" stroke-dasharray="6 5" stroke-linejoin="round" stroke-linecap="round"></polyline>
        <circle cx="${x(forecastStart)}" cy="${y(history[history.length - 1].value)}" r="4" fill="#7c3aed"></circle>
        <circle cx="${x(combined.length - 1)}" cy="${y(forecast[forecast.length - 1].value)}" r="4" fill="#ec4899"></circle>
      </svg>
    `;
  };

  const renderForecast = (data) => {
    const first = data.forecast[0];
    const last = data.forecast[data.forecast.length - 1];
    byId("next-price").textContent = money.format(first.value);
    byId("next-date").textContent = formatDate(first.date);
    const change = ((last.value - data.last_actual) / data.last_actual) * 100;
    byId("horizon-change").textContent = `${change >= 0 ? "+" : ""}${change.toFixed(1)}%`;
        const rmseText = data.rmse == null ? "-" : money.format(data.rmse);
    const baseText = data.baseline_rmse == null ? "" : ` (base ${money.format(data.baseline_rmse)})`;
    byId("rmse").textContent = rmseText + baseText;
    byId("forecast-source").textContent = I[data.source] || data.source;
    showAlert("stock-alert", data.warning);

    const body = byId("forecast-body");
    body.innerHTML = "";
    data.forecast.forEach((item) => {
      const row = document.createElement("tr");
      row.innerHTML = `<td>${item.day}</td><td>${formatDate(item.date)}</td><td>${money.format(item.value)}</td>`;
      body.appendChild(row);
    });
    renderChart(data.history, data.forecast);
  };

  const loadForecast = async () => {
    setLoading(byId("stock-refresh"), byId("stock-loading"), true);
    try {
      const response = await fetch("/api/forecast");
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || I.error_forecast);
      renderForecast(payload);
    } catch (error) {
      showAlert("stock-alert", error.message || I.error_forecast || "Forecast failed.");
      byId("chart").innerHTML = "";
    } finally {
      setLoading(byId("stock-refresh"), byId("stock-loading"), false);
    }
  };

  byId("stock-refresh").addEventListener("click", loadForecast);
  loadForecast();
})();
