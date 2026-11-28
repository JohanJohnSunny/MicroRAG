const form = document.getElementById("upload-form");
const fileInput = document.getElementById("file-input");
const chunkSizeInput = document.getElementById("chunk-size");
const overlapInput = document.getElementById("overlap");
const uploadBtn = document.getElementById("upload-btn");
const statusBox = document.getElementById("status");
const summaryBox = document.getElementById("summary");
const chunksContainer = document.getElementById("chunks-container");

function setStatus(message, type) {
  statusBox.textContent = message;
  statusBox.className = `status ${type}`;
}

function renderChunks(data) {
  summaryBox.textContent = `${data.filename} — ${data.total_chunks} chunks (avg ${data.average_chunk_size} chars)`;
  chunksContainer.innerHTML = "";

  data.chunks.forEach((chunk) => {
    const card = document.createElement("article");
    card.className = "chunk-card";

    const meta = document.createElement("div");
    meta.className = "chunk-meta";

    const idSpan = document.createElement("span");
    idSpan.textContent = chunk.chunk_id;

    const infoSpan = document.createElement("span");
    infoSpan.textContent = `Page ${chunk.page_number} · ${chunk.char_count} chars`;

    meta.appendChild(idSpan);
    meta.appendChild(infoSpan);

    const body = document.createElement("p");
    body.className = "chunk-text";
    body.textContent = chunk.text;

    card.appendChild(meta);
    card.appendChild(body);
    chunksContainer.appendChild(card);
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const file = fileInput.files[0];
  if (!file) {
    setStatus("Please select a file first.", "error");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);
  formData.append("chunk_size", chunkSizeInput.value);
  formData.append("overlap", overlapInput.value);

  uploadBtn.disabled = true;
  setStatus("Uploading and chunking document...", "info");

  try {
    const response = await fetch("/upload", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || "Upload failed.");
    }

    setStatus(`Processed "${data.filename}" successfully.`, "success");
    renderChunks(data);
  } catch (err) {
    setStatus(err.message, "error");
  } finally {
    uploadBtn.disabled = false;
  }
});const form = document.getElementById("upload-form");
const fileInput = document.getElementById("file-input");
const chunkSizeInput = document.getElementById("chunk-size");
const overlapInput = document.getElementById("overlap");
const uploadBtn = document.getElementById("upload-btn");
const statusBox = document.getElementById("status");
const summaryBox = document.getElementById("summary");
const chunksContainer = document.getElementById("chunks-container");

function setStatus(message, type) {
  statusBox.textContent = message;
  statusBox.className = `status ${type}`;
}

function renderChunks(data) {
  summaryBox.textContent = `${data.filename} — ${data.total_chunks} chunks (avg ${data.average_chunk_size} chars)`;
  chunksContainer.innerHTML = "";

  data.chunks.forEach((chunk) => {
    const card = document.createElement("article");
    card.className = "chunk-card";

    const meta = document.createElement("div");
    meta.className = "chunk-meta";

    const idSpan = document.createElement("span");
    idSpan.textContent = chunk.chunk_id;

    const infoSpan = document.createElement("span");
    infoSpan.textContent = `Page ${chunk.page_number} · ${chunk.char_count} chars`;

    meta.appendChild(idSpan);
    meta.appendChild(infoSpan);

    const body = document.createElement("p");
    body.className = "chunk-text";
    body.textContent = chunk.text;

    card.appendChild(meta);
    card.appendChild(body);
    chunksContainer.appendChild(card);
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();

  const file = fileInput.files[0];
  if (!file) {
    setStatus("Please select a file first.", "error");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);
  formData.append("chunk_size", chunkSizeInput.value);
  formData.append("overlap", overlapInput.value);

  uploadBtn.disabled = true;
  setStatus("Uploading and chunking document...", "info");

  try {
    const response = await fetch("/upload", {
      method: "POST",
      body: formData,
    });

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.detail || "Upload failed.");
    }

    setStatus(`Processed "${data.filename}" successfully.`, "success");
    renderChunks(data);
  } catch (err) {
    setStatus(err.message, "error");
  } finally {
    uploadBtn.disabled = false;
  }
});