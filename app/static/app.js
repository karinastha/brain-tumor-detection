(function () {
  const form = document.getElementById("predict-form");
  if (!form) return;
  const fileInput = document.getElementById("file");
  const fileLabel = document.getElementById("file-label");
  const preview = document.getElementById("preview");
  const errorEl = document.getElementById("error");
  const submit = document.getElementById("submit");
  const result = document.getElementById("result");
  const maxBytes = window.BTD_MAX_BYTES || 8 * 1024 * 1024;

  function showError(message) {
    errorEl.textContent = message;
    errorEl.classList.remove("hidden");
  }

  fileInput.addEventListener("change", () => {
    errorEl.classList.add("hidden");
    const file = fileInput.files[0];
    if (!file) return;
    fileLabel.textContent = file.name;
    preview.src = URL.createObjectURL(file);
    preview.classList.remove("hidden");
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    errorEl.classList.add("hidden");
    const file = fileInput.files[0];
    if (!file) return showError("Please choose an image first.");
    if (file.size > maxBytes) return showError("File is too large.");

    const body = new FormData();
    body.append("file", file);
    body.append("model", document.getElementById("model").value);
    body.append("explain", document.getElementById("explain").checked ? "true" : "false");

    submit.disabled = true;
    submit.textContent = "Analysing…";
    try {
      const response = await fetch("/api/predict", { method: "POST", body });
      const data = await response.json();
      if (!response.ok) throw new Error(data.message || "Request failed");
      render(data);
    } catch (err) {
      showError(err.message);
    } finally {
      submit.disabled = false;
      submit.textContent = "Classify";
    }
  });

  function render(data) {
    const verdict = document.getElementById("verdict");
    verdict.textContent = data.tumor_detected ? "Tumor detected by the model" : "No tumor detected by the model";
    verdict.className = "verdict " + (data.tumor_detected ? "positive" : "negative");
    document.getElementById("score-fill").style.width = (data.score * 100).toFixed(1) + "%";
    document.getElementById("score-threshold").style.left = (data.threshold * 100).toFixed(1) + "%";
    document.getElementById("score-text").textContent =
      "Model score " + data.score.toFixed(3) + " (threshold " + data.threshold.toFixed(3) + "). " + data.score_note;
    document.getElementById("meta").textContent = "Model: " + data.model.name + " v" + data.model.version;

    const cam = document.getElementById("cam");
    const note = document.getElementById("cam-note");
    if (data.explainability) {
      document.getElementById("cam-input").src = "data:image/png;base64," + data.explainability.input_png_base64;
      document.getElementById("cam-overlay").src = "data:image/png;base64," + data.explainability.overlay_png_base64;
      note.textContent = data.explainability.note;
      cam.classList.remove("hidden");
      note.classList.remove("hidden");
    } else {
      cam.classList.add("hidden");
      note.classList.add("hidden");
    }
    result.classList.remove("hidden");
    result.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
})();
