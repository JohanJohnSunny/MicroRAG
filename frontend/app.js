const uploadForm = document.getElementById("upload-form");
const fileInput = document.getElementById("file-input");
const chunkSizeInput = document.getElementById("chunk-size");
const overlapInput = document.getElementById("overlap");
const uploadBtn = document.getElementById("upload-btn");
const uploadStatus = document.getElementById("upload-status");
const docList = document.getElementById("doc-list");
const chunkStats = document.getElementById("chunk-stats");
const chunkList = document.getElementById("chunk-list");

const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const sendBtn = document.getElementById("send-btn");
const chatMessages = document.getElementById("chat-messages");
const docFilter = document.getElementById("doc-filter");
const searchModeSelect = document.getElementById("search-mode");
const topKInput = document.getElementById("top-k");
const alphaSlider = document.getElementById("alpha-slider");
const alphaVal = document.getElementById("alpha-val");
const alphaWrapper = document.getElementById("alpha-wrapper");

// Update alpha label & hide slider when not in hybrid mode
alphaSlider.addEventListener("input", () => {
  alphaVal.textContent = alphaSlider.value;
});

searchModeSelect.addEventListener("change", () => {
  alphaWrapper.style.display =
    searchModeSelect.value === "hybrid" ? "flex" : "none";
});

// 1. Load & Render Indexed Documents
async function loadDocuments() {
  try {
    const res = await fetch("/documents");
    const data = await res.json();
    renderDocuments(data.documents || []);
  } catch (err) {
    console.error("Failed to load documents:", err);
  }
}

function renderDocuments(documents) {
  docList.innerHTML = "";
  if (documents.length === 0) {
    docList.innerHTML = `<li class="placeholder">No documents indexed yet.</li>`;
  } else {
    documents.forEach((doc) => {
      const li = document.createElement("li");
      li.className = "doc-item";
      li.innerHTML = `
        <span>${escapeHtml(doc.filename)} (${doc.chunk_count} chunks)</span>
        <button class="doc-delete-btn" title="Remove document">✕</button>
      `;
      li.querySelector(".doc-delete-btn").addEventListener("click", () =>
        deleteDoc(doc.filename)
      );
      docList.appendChild(li);
    });
  }

  // Update right-panel filter dropdown while keeping current selection if still valid
  const current = docFilter.value;
  docFilter.innerHTML = `<option value="all">All Documents</option>`;
  documents.forEach((doc) => {
    const opt = document.createElement("option");
    opt.value = doc.filename;
    opt.textContent = doc.filename;
    docFilter.appendChild(opt);
  });
  docFilter.value = [...docFilter.options].some((o) => o.value === current)
    ? current
    : "all";
}

async function deleteDoc(filename) {
  try {
    const res = await fetch(`/documents/${encodeURIComponent(filename)}`, {
      method: "DELETE",
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Delete failed");
    renderDocuments(data.documents);
    showStatus(`Removed "${filename}".`, false);
  } catch (err) {
    showStatus(`Error: ${err.message}`, true);
  }
}

// 2. Handle Document Upload & Indexing
uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const file = fileInput.files[0];
  if (!file) return;

  const formData = new FormData();
  formData.append("file", file);
  formData.append("chunk_size", chunkSizeInput.value);
  formData.append("overlap", overlapInput.value);

  uploadBtn.disabled = true;
  uploadBtn.textContent = "Indexing...";
  showStatus("Chunking and building TF-IDF + Semantic vectors...", false);

  try {
    const res = await fetch("/upload", { method: "POST", body: formData });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.detail || "Upload failed");
    }

    const totalSec = data.timing_seconds ? ` in ${data.timing_seconds.total}s` : "";
    showStatus(
      `Indexed "${data.filename}" (${data.total_chunks} chunks, avg ${data.average_chunk_size} chars)${totalSec}.`,
      false
    );
    chunkStats.textContent = `${data.total_chunks} chunks`;
    renderChunks(data.chunks);
    renderDocuments(data.documents || []);
    fileInput.value = "";
  } catch (err) {
    showStatus(`Error: ${err.message}`, true);
  } finally {
    uploadBtn.disabled = false;
    uploadBtn.textContent = "Upload & Index";
  }
});

function showStatus(text, isError) {
  uploadStatus.textContent = text;
  uploadStatus.className = isError ? "status-box error" : "status-box";
}

function renderChunks(chunks) {
  chunkList.innerHTML = "";
  chunks.forEach((c) => {
    const card = document.createElement("div");
    card.className = "chunk-card";
    card.innerHTML = `
      <div class="chunk-meta">${escapeHtml(c.chunk_id)} • Page ${c.page_number ?? "?"} • ${c.char_count} chars</div>
      <div>${escapeHtml(c.text)}</div>
    `;
    chunkList.appendChild(card);
  });
}

// 3. Handle RAG Chat
chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = chatInput.value.trim();
  if (!query) return;

  appendMessage("user", query);
  chatInput.value = "";
  sendBtn.disabled = true;

  const loadingEl = appendMessage("bot", "Searching vectors & asking Groq...");

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        mode: searchModeSelect.value,
        top_k: parseInt(topKInput.value, 10) || 3,
        alpha: parseFloat(alphaSlider.value),
        filename: docFilter.value === "all" ? null : docFilter.value,
      }),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Chat request failed");
    }

    loadingEl.remove();
    appendMessage("bot", data.answer, data.sources, data.mode);
  } catch (err) {
    loadingEl.textContent = `Error: ${err.message}`;
  } finally {
    sendBtn.disabled = false;
    chatInput.focus();
  }
});

function appendMessage(role, text, sources = null, mode = null) {
  const msg = document.createElement("div");
  msg.className = `message ${role}`;

  const body = document.createElement("div");
  body.textContent = text;
  msg.appendChild(body);

  if (sources && sources.length > 0) {
    const details = document.createElement("details");
    details.className = "sources-details";

    const summary = document.createElement("summary");
    summary.textContent = `Sources (${sources.length} chunks • ${mode.toUpperCase()})`;
    details.appendChild(summary);

    sources.forEach((s) => {
      const item = document.createElement("div");
      item.className = "source-item";
      item.innerHTML = `
        <div class="chunk-meta">${escapeHtml(s.chunk_id)} • Page ${s.page_number ?? "?"} • Score: ${s.score}</div>
        <div>${escapeHtml(s.text)}</div>
      `;
      details.appendChild(item);
    });

    msg.appendChild(details);
  }

  chatMessages.appendChild(msg);
  chatMessages.scrollTop = chatMessages.scrollHeight;
  return msg;
}

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

// Initial load on page open
loadDocuments();