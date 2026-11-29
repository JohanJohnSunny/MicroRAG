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

/* ==========================================================
   Page chrome: progress line, active nav link, trace reveal, status
   ========================================================== */
(() => {
  // Scroll progress
  const bar = document.getElementById("scroll-progress");
  let queued = false;
  const paint = () => {
    const el = document.documentElement;
    const max = el.scrollHeight - el.clientHeight;
    bar.style.transform = `scaleX(${max > 0 ? el.scrollTop / max : 0})`;
    queued = false;
  };
  addEventListener("scroll", () => {
    if (!queued) { queued = true; requestAnimationFrame(paint); }
  }, { passive: true });
  paint();

  // Highlight the nav link for the section in view
  const links = new Map(
    [...document.querySelectorAll(".nav-links a")].map((a) => [a.getAttribute("href").slice(1), a])
  );
  const spy = new IntersectionObserver((entries) => {
    entries.forEach((en) => {
      if (en.isIntersecting) {
        links.forEach((a) => a.classList.remove("active"));
        links.get(en.target.id)?.classList.add("active");
      }
    });
  }, { rootMargin: "-45% 0px -50% 0px" });
  links.forEach((_, id) => { const s = document.getElementById(id); if (s) spy.observe(s); });

  // Fill the example score bars once, when the trace scrolls into view
  const trace = document.querySelector(".trace");
  if (trace) {
    const once = new IntersectionObserver(([en]) => {
      if (en.isIntersecting) { trace.classList.add("in-view"); once.disconnect(); }
    }, { threshold: 0.4 });
    once.observe(trace);
  }

  // Engine status, refreshed whenever the document list re-renders
  const status = document.getElementById("engine-status");
  const statusText = document.getElementById("engine-text");
  const refresh = async () => {
    try {
      const res = await fetch("/documents");
      if (!res.ok) throw new Error();
      const data = await res.json();
      status.classList.remove("offline");
      statusText.textContent = `Engine ready, ${data.total_chunks ?? 0} chunks indexed`;
    } catch {
      status.classList.add("offline");
      statusText.textContent = "Engine unreachable";
    }
  };
  new MutationObserver(refresh).observe(docList, { childList: true });
  refresh();
})();


/* ==========================================================
   Product-page layer: reveals, pipeline line, score count-up, query canvas
   ========================================================== */
(() => {
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  document.documentElement.classList.add("js");

  // Reveal on scroll
  const rev = new IntersectionObserver((entries) => {
    entries.forEach((en) => {
      if (en.isIntersecting) { en.target.classList.add("in-view"); rev.unobserve(en.target); }
    });
  }, { threshold: 0.15, rootMargin: "0px 0px -5% 0px" });
  document.querySelectorAll("[data-reveal]").forEach((el) => rev.observe(el));

  // Solid nav after scrolling; pipeline line fills with scroll position
  const nav = document.querySelector(".nav");
  const pipe = document.querySelector(".pipeline");
  const onScroll = () => {
    nav.classList.toggle("scrolled", scrollY > 8);
    if (pipe) {
      const r = pipe.getBoundingClientRect();
      const p = (innerHeight * 0.6 - r.top) / r.height;
      pipe.style.setProperty("--p", Math.min(1, Math.max(0, p)).toFixed(3));
    }
  };
  addEventListener("scroll", () => requestAnimationFrame(onScroll), { passive: true });
  onScroll();

  // Hybrid scores count up as the example trace comes into view
  const trace = document.querySelector(".trace");
  if (trace && !reduce) {
    const nums = [...trace.querySelectorAll(".hit-top b")].map((b) => ({ b, v: parseFloat(b.textContent) }));
    nums.forEach((n) => { n.b.textContent = "0.000"; });
    const io = new IntersectionObserver(([en]) => {
      if (!en.isIntersecting) return;
      io.disconnect();
      const t0 = performance.now() + 350;
      const tick = (t) => {
        const k = Math.min(1, Math.max(0, (t - t0) / 1100));
        const e = 1 - Math.pow(1 - k, 3);
        nums.forEach((n) => { n.b.textContent = (n.v * e).toFixed(3); });
        if (k < 1) requestAnimationFrame(tick);
      };
      requestAnimationFrame(tick);
    }, { threshold: 0.4 });
    io.observe(trace);
  }

  // Embedding-space canvas: the pointer is the query, its top-K neighbours light up
  const wrap = document.getElementById("top");
  const cv = document.getElementById("hero-canvas");
  if (!wrap || !cv) return;
  const ctx = cv.getContext("2d");
  const K = 4, RADIUS = 230, LINK = 70;
  let W = 0, H = 0, pts = [], raf = 0;
  const mouse = { x: null, y: null };

  const build = () => {
    const r = cv.getBoundingClientRect();
    const d = Math.min(devicePixelRatio || 1, 2);
    cv.width = r.width * d; cv.height = r.height * d;
    ctx.setTransform(d, 0, 0, d, 0, 0);
    W = r.width; H = r.height;
    const centers = Array.from({ length: 5 }, () => ({ x: Math.random() * W, y: Math.random() * H * 0.9, s: 60 + Math.random() * 60 }));
    const g = () => (Math.random() + Math.random() + Math.random() - 1.5) * 2;
    pts = Array.from({ length: Math.min(150, Math.floor((W * H) / 9000)) }, (_, i) => {
      const c = centers[i % centers.length];
      const bx = c.x + g() * c.s * 1.6, by = c.y + g() * c.s * 1.2;
      return { bx, by, x: bx, y: by, d: 0, ph: Math.random() * 6.28, sp: 0.3 + Math.random() * 0.4, a: 6 + Math.random() * 10, r: 1 + Math.random() * 1.2 };
    });
  };

  const draw = (ms) => {
    const t = ms / 1000;
    ctx.clearRect(0, 0, W, H);
    const live = mouse.x !== null;
    const qx = live ? mouse.x : W * (0.5 + 0.38 * Math.sin(t * 0.23));
    const qy = live ? mouse.y : H * (0.45 + 0.3 * Math.sin(t * 0.31 + 1));

    for (const p of pts) {
      p.x = p.bx + Math.cos(t * p.sp + p.ph) * p.a;
      p.y = p.by + Math.sin(t * p.sp * 0.8 + p.ph) * p.a;
      p.d = Math.hypot(p.x - qx, p.y - qy);
    }
    ctx.lineWidth = 1;
    for (let i = 0; i < pts.length; i++) {
      for (let j = i + 1; j < pts.length; j++) {
        const dd = Math.hypot(pts[i].x - pts[j].x, pts[i].y - pts[j].y);
        if (dd < LINK) {
          ctx.strokeStyle = `rgba(10,10,10,${(1 - dd / LINK) * 0.14})`;
          ctx.beginPath(); ctx.moveTo(pts[i].x, pts[i].y); ctx.lineTo(pts[j].x, pts[j].y); ctx.stroke();
        }
      }
    }
    const near = pts.filter((p) => p.d < RADIUS).sort((a, b) => a.d - b.d).slice(0, K);
    const hit = new Set(near);
    for (const p of pts) {
      const on = hit.has(p);
      ctx.fillStyle = on ? "rgba(255,106,26,.95)" : "rgba(10,10,10,0.5)";
      ctx.beginPath(); ctx.arc(p.x, p.y, on ? p.r + 1.6 : p.r, 0, 6.283); ctx.fill();
    }
    ctx.font = "11px 'IBM Plex Mono', monospace";
    near.forEach((p, i) => {
      ctx.strokeStyle = `rgba(255,106,26,${0.2 + (1 - p.d / RADIUS) * 0.6})`;
      ctx.beginPath(); ctx.moveTo(qx, qy); ctx.lineTo(p.x, p.y); ctx.stroke();
      ctx.fillStyle = "rgba(194,65,12,.95)";
      ctx.fillText(String(i + 1), p.x + 8, p.y - 6);
    });
    ctx.strokeStyle = "rgba(255,106,26,.75)";
    ctx.beginPath(); ctx.arc(qx, qy, 5, 0, 6.283); ctx.stroke();
    ctx.fillStyle = "rgba(194,65,12,.9)";
    ctx.fillText("query", qx + 11, qy - 9);
  };

  const loop = (ms) => { draw(ms); raf = requestAnimationFrame(loop); };
  const start = () => { if (!raf && !reduce) raf = requestAnimationFrame(loop); };
  const stop = () => { cancelAnimationFrame(raf); raf = 0; };

  build(); draw(0);
  addEventListener("resize", () => { build(); if (reduce) draw(0); });
  wrap.addEventListener("mousemove", (e) => {
    const r = cv.getBoundingClientRect();
    mouse.x = e.clientX - r.left; mouse.y = e.clientY - r.top;
  });
  wrap.addEventListener("mouseleave", () => { mouse.x = null; mouse.y = null; });
  new IntersectionObserver(([en]) => (en.isIntersecting ? start() : stop())).observe(wrap);
})();