const inputText = document.getElementById("inputText");
const checkBtn = document.getElementById("checkBtn");
const clearBtn = document.getElementById("clearBtn");
const sampleBtn = document.getElementById("sampleBtn");
const statusMessage = document.getElementById("statusMessage");
const outputSection = document.getElementById("outputSection");
const resultsContainer = document.getElementById("resultsContainer");
const summaryBar = document.getElementById("summaryBar");

sampleBtn.addEventListener("click", () => {
    inputText.value = "She go to college every day. They was playing cricket. I am interested on NLP. He bought an university book. I have seen him yesterday. The students completed their assignments.";
});

clearBtn.addEventListener("click", () => {
    inputText.value = "";
    resultsContainer.innerHTML = "";
    outputSection.classList.add("hidden");
    statusMessage.classList.add("hidden");
});

function showStatus(msg, type) {
    statusMessage.textContent = msg;
    statusMessage.className = `status-msg ${type}`;
}

function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
}

function highlightDiff(original, corrected) {
    if (original === corrected) return { origHtml: escapeHtml(original), corrHtml: escapeHtml(corrected) };
    const origWords = original.split(" ");
    const corrWords = corrected.split(" ");
    const origHtml = origWords.map(w => !corrWords.includes(w) ? `<span class="diff-del">${escapeHtml(w)}</span>` : escapeHtml(w)).join(" ");
    const corrHtml = corrWords.map(w => !origWords.includes(w) ? `<span class="diff-ins">${escapeHtml(w)}</span>` : escapeHtml(w)).join(" ");
    return { origHtml, corrHtml };
}

checkBtn.addEventListener("click", async () => {
    const text = inputText.value.trim();
    if (!text) {
        showStatus("Please enter at least one English sentence before submitting.", "error");
        return;
    }
    showStatus("Analyzing grammar and generating corrections...", "loading");
    checkBtn.disabled = true;

    try {
        const response = await fetch("correct", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text: text })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || `Status ${response.status}`);
        renderResults(data.results);
        statusMessage.classList.add("hidden");
    } catch (err) {
        showStatus(`Error: ${err.message}`, "error");
        outputSection.classList.add("hidden");
    } finally {
        checkBtn.disabled = false;
    }
});

function renderResults(results) {
    resultsContainer.innerHTML = "";
    const errorCount = results.filter(r => r.has_error).length;
    summaryBar.textContent = `Processed ${results.length} sentence(s): ${errorCount} corrected, ${results.length - errorCount} grammatically valid.`;

    results.forEach((item, index) => {
        const { origHtml, corrHtml } = highlightDiff(item.original, item.corrected);
        const card = document.createElement("div");
        card.className = `result-card ${item.has_error ? "" : "clean"}`;
        card.innerHTML = `
            <span class="badge ${item.has_error ? "error" : "clean"}">Sentence ${index + 1} - ${escapeHtml(item.error_category)}</span>
            <div class="sentence-row"><span class="sentence-label">Original:</span> ${origHtml}</div>
            <div class="sentence-row"><span class="sentence-label">Corrected:</span> ${corrHtml}</div>
            ${item.has_error ? `<div class="sentence-row"><span class="sentence-label">Edit:</span> <code>${escapeHtml(item.identified_error)}</code></div>` : ""}
            <div class="explanation-box"><strong>Explanation:</strong> ${escapeHtml(item.explanation)}</div>
        `;
        resultsContainer.appendChild(card);
    });
    outputSection.classList.remove("hidden");
}
