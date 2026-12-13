const input = document.getElementById("inputText");
const checkBtn = document.getElementById("checkBtn");
const clearBtn = document.getElementById("clearBtn");
const resultsEl = document.getElementById("results");
const statusEl = document.getElementById("status");
const engineEl = document.getElementById("engineName");

function addField(card, label, value, className = "") {
  const wrapper = document.createElement("div");
  wrapper.className = `field ${className}`;
  const strong = document.createElement("strong");
  strong.textContent = label;
  const content = document.createElement("div");
  content.textContent = value;
  wrapper.append(strong, content);
  card.appendChild(wrapper);
}

function renderResults(data) {
  resultsEl.replaceChildren();
  engineEl.textContent = `Engine: ${data.engine || "unknown"}`;
  if (!Array.isArray(data.results) || data.results.length === 0) {
    resultsEl.textContent = "No sentence results were returned.";
    return;
  }
  data.results.forEach((item, index) => {
    const card = document.createElement("article");
    card.className = "result-card";
    const heading = document.createElement("h3");
    heading.textContent = `Sentence ${index + 1}`;
    card.appendChild(heading);
    addField(card, "Original sentence", item.original, "original");
    const category = document.createElement("div");
    category.className = "field";
    const label = document.createElement("strong");
    label.textContent = "Error category";
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = item.error_category;
    category.append(label, tag);
    card.appendChild(category);
    addField(card, "Corrected sentence", item.corrected, "corrected");
    addField(card, "Explanation", item.explanation);
    resultsEl.appendChild(card);
  });
}

checkBtn.addEventListener("click", async () => {
  const text = input.value.trim();
  if (!text) {
    statusEl.textContent = "Please enter at least one sentence.";
    input.focus();
    return;
  }
  checkBtn.disabled = true;
  statusEl.textContent = "Checking grammar…";
  try {
    const response = await fetch("/correct", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
    renderResults(data);
    statusEl.textContent = "Analysis complete.";
  } catch (error) {
    statusEl.textContent = `Could not check grammar: ${error.message}. Make sure the Flask server is running.`;
  } finally {
    checkBtn.disabled = false;
  }
});

clearBtn.addEventListener("click", () => {
  input.value = "";
  resultsEl.innerHTML = '<div class="empty">Your sentence-by-sentence results will appear here.</div>';
  engineEl.textContent = "";
  statusEl.textContent = "";
  input.focus();
});
