document.addEventListener("DOMContentLoaded", () => {
    const commentInput = document.getElementById("commentInput");
    const charCount = document.getElementById("charCount");
    const analyzeBtn = document.getElementById("analyzeBtn");
    const analyzeBtnText = analyzeBtn.querySelector(".btn-text");
    const clearBtn = document.getElementById("clearBtn");
    const thresholdInput = document.getElementById("thresholdInput");
    const predictedBadges = document.getElementById("predictedBadges");
    const predictedRatio = document.getElementById("predictedRatio");
    const resultsBody = document.getElementById("resultsBody");
    const errorMessage = document.getElementById("errorMessage");

    const labels = window.TOXDET_LABELS || [];
    let lastProbabilities = null;

    function updateCharCount() {
        const len = commentInput.value.length;
        charCount.textContent = `${len} karakter`;
    }

    function showError(msg) {
        errorMessage.textContent = msg;
        errorMessage.hidden = false;
    }

    function clearError() {
        errorMessage.textContent = "";
        errorMessage.hidden = true;
    }

    function getValidThreshold() {
        let val = parseFloat(thresholdInput.value);
        if (Number.isNaN(val)) val = 0.5;
        val = Math.min(1, Math.max(0, val));
        return val;
    }

    function updateThresholdMarkers(threshold) {
        const pct = (threshold * 100).toFixed(2);
        resultsBody.querySelectorAll(".threshold-marker").forEach((marker) => {
            marker.style.left = `${pct}%`;
        });
    }

    function renderResults(probabilities, threshold) {
        const predictedLabels = [];

        labels.forEach((label) => {
            const prob = probabilities[label] ?? 0;
            const isPredicted = prob >= threshold;
            if (isPredicted) predictedLabels.push(label);

            const row = resultsBody.querySelector(`.result-row[data-label="${label}"]`);
            if (!row) return;

            const fill = row.querySelector(".prob-bar-fill");
            const valEl = row.querySelector(".prob-value");
            const iconEl = row.querySelector(".decision-icon");
            const decLabelEl = row.querySelector(".decision-label");

            row.classList.toggle("is-predicted", isPredicted);
            fill.style.width = `${(prob * 100).toFixed(2)}%`;
            valEl.textContent = prob.toFixed(2);
            iconEl.textContent = isPredicted ? "✓" : "—";
            decLabelEl.textContent = isPredicted ? "Diprediksi" : "Tidak diprediksi";
        });

        predictedRatio.textContent = `${predictedLabels.length} / ${labels.length}`;
        predictedBadges.innerHTML = "";

        if (predictedLabels.length === 0) {
            const emptyBadge = document.createElement("span");
            emptyBadge.className = "badge badge-empty";
            emptyBadge.textContent = "Tidak ada label toksik";
            predictedBadges.appendChild(emptyBadge);
        } else {
            predictedLabels.forEach((label) => {
                const badge = document.createElement("span");
                badge.className = "badge";
                badge.textContent = label;
                predictedBadges.appendChild(badge);
            });
        }

        updateThresholdMarkers(threshold);
    }

    function resetResults() {
        lastProbabilities = null;
        const threshold = getValidThreshold();

        predictedRatio.textContent = `0 / ${labels.length}`;
        predictedBadges.innerHTML = '<span class="badge badge-empty">Belum ada prediksi</span>';

        resultsBody.querySelectorAll(".result-row").forEach((row) => {
            row.classList.remove("is-predicted");
            row.querySelector(".prob-bar-fill").style.width = "0%";
            row.querySelector(".prob-value").textContent = "0.00";
            row.querySelector(".decision-icon").textContent = "—";
            row.querySelector(".decision-label").textContent = "Belum dianalisis";
        });

        updateThresholdMarkers(threshold);
    }

    async function runAnalysis() {
        clearError();
        const text = commentInput.value;

        if (!text.trim()) {
            showError("Masukkan komentar terlebih dahulu sebelum menganalisis.");
            commentInput.focus();
            return;
        }

        const threshold = getValidThreshold();
        thresholdInput.value = threshold.toFixed(2);

        analyzeBtn.disabled = true;
        analyzeBtnText.textContent = "Analyzing...";

        try {
            const response = await fetch("/predict", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ text, threshold }),
            });

            const data = await response.json();

            if (!response.ok) {
                showError(data.error || "Gagal memproses prediksi.");
                return;
            }

            lastProbabilities = data.probabilities;
            renderResults(lastProbabilities, threshold);
        } catch (err) {
            showError("Tidak dapat terhubung ke server Flask.");
        } finally {
            analyzeBtn.disabled = false;
            analyzeBtnText.textContent = "Analyze";
        }
    }

    commentInput.addEventListener("input", () => {
        updateCharCount();
        if (errorMessage.hidden === false && commentInput.value.trim()) {
            clearError();
        }
    });

    commentInput.addEventListener("keydown", (e) => {
        if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
            e.preventDefault();
            runAnalysis();
        }
    });

    thresholdInput.addEventListener("input", () => {
        const threshold = getValidThreshold();
        updateThresholdMarkers(threshold);
        if (lastProbabilities !== null) {
            renderResults(lastProbabilities, threshold);
        }
    });

    thresholdInput.addEventListener("blur", () => {
        thresholdInput.value = getValidThreshold().toFixed(2);
    });

    analyzeBtn.addEventListener("click", runAnalysis);

    clearBtn.addEventListener("click", () => {
        commentInput.value = "";
        updateCharCount();
        clearError();
        resetResults();
        commentInput.focus();
    });

    updateCharCount();
    updateThresholdMarkers(getValidThreshold());
});
