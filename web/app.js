// Document Intelligence front end. Plain JavaScript, no libraries.
// Safety rule: text from the server or from documents is only ever inserted with
// textContent / createTextNode, never as HTML.
"use strict";

const $ = (id) => document.getElementById(id);
const els = {
  login: $("login"), loginForm: $("login-form"), code: $("code"), loginStatus: $("login-status"),
  app: $("app"), drop: $("drop"), input: $("file-input"), status: $("upload-status"),
  list: $("file-list"), emptyFiles: $("empty-files"), maxMb: $("max-mb"),
  messages: $("messages"), emptyChat: $("empty-chat"), newChat: $("new-chat"),
  form: $("ask-form"), question: $("question"), askBtn: $("ask-btn"),
};
let fileCount = 0;
let busy = false;
let messageId = 0;
let chatHistory = [];            // last turns of this chat, sent with each question so follow-ups work

// ---------- small helpers ----------
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

async function errorFrom(response) {
  let detail = "Request failed (" + response.status + ")";
  try {
    const data = await response.json();
    if (typeof data.detail === "string") detail = data.detail;
  } catch (e) { /* not JSON */ }
  if (response.status === 401) showLogin();
  return new Error(detail);
}

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) throw await errorFrom(response);
  return response.json();
}

function setStatus(text, kind) {
  els.status.textContent = text;
  els.status.className = "status" + (kind ? " " + kind : "");
}

function formatSize(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return Math.round(bytes / 1024) + " KB";
  return (bytes / (1024 * 1024)).toFixed(1) + " MB";
}

// ---------- access code ----------
function showLogin() {
  els.app.hidden = true;
  els.login.hidden = false;
}

els.loginForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  els.loginStatus.textContent = "";
  try {
    await api("/api/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code: els.code.value }),
    });
    els.code.value = "";
    els.login.hidden = true;
    start();
  } catch (error) {
    els.loginStatus.textContent = error.message;
  }
});

// ---------- documents ----------
function renderFiles(files) {
  fileCount = files.length;
  els.list.replaceChildren();
  for (const file of files) {
    const item = el("li");
    const info = el("span", "file-name", file.name);
    info.appendChild(el("span", "file-meta", file.chunks + " passages, " + formatSize(file.size)));
    const remove = el("button", "remove", "Remove");
    remove.type = "button";
    remove.setAttribute("aria-label", "Remove " + file.name);
    remove.addEventListener("click", () => removeFile(file.name));
    item.append(info, remove);
    els.list.appendChild(item);
  }
  els.emptyFiles.hidden = files.length > 0;
  updateAskState();
}

function updateAskState() {
  els.question.disabled = fileCount === 0;
  els.askBtn.disabled = fileCount === 0 || busy;
  els.question.placeholder = fileCount === 0
    ? "Upload a document to start"
    : "Ask a question about your documents";
}

async function loadFiles() {
  try {
    const data = await api("/api/files");
    els.maxMb.textContent = data.limits.max_upload_mb;
    renderFiles(data.files);
  } catch (error) {
    setStatus(error.message, "err");
  }
}

async function uploadFiles(fileList) {
  const files = Array.from(fileList);
  if (!files.length) return;
  const form = new FormData();
  files.forEach((file) => form.append("files", file));
  setStatus("Reading " + files.length + " file(s). The first upload loads the models and can take a minute. Scanned PDFs take longer...");
  try {
    const data = await api("/api/files", { method: "POST", body: form });
    const failed = data.results.filter((r) => !r.ok);
    const done = data.results.length - failed.length;
    const parts = [];
    if (done) parts.push(done + " file(s) added.");
    failed.forEach((r) => parts.push(r.name + ": " + r.error));
    setStatus(parts.join(" "), failed.length ? "err" : "ok");
    renderFiles(data.files);
  } catch (error) {
    setStatus(error.message, "err");
  } finally {
    els.input.value = "";
  }
}

async function removeFile(name) {
  try {
    const data = await api("/api/files/" + encodeURIComponent(name), { method: "DELETE" });
    setStatus(name + " removed.", "ok");
    renderFiles(data.files);
  } catch (error) {
    setStatus(error.message, "err");
  }
}

els.input.addEventListener("change", () => uploadFiles(els.input.files));
["dragenter", "dragover"].forEach((type) => els.drop.addEventListener(type, (event) => {
  event.preventDefault();
  els.drop.classList.add("over");
}));
["dragleave", "drop"].forEach((type) => els.drop.addEventListener(type, (event) => {
  event.preventDefault();
  els.drop.classList.remove("over");
}));
els.drop.addEventListener("drop", (event) => uploadFiles(event.dataTransfer.files));

// ---------- answers ----------
// Safe mini-markdown: **bold**, `code`, "* item" / "- item" / "1. item" lists, and [n] citation chips.
// Everything is built with DOM nodes and textContent, never HTML, so document text cannot inject markup.
function addInline(parent, text, id) {
  const pattern = /\*\*(.+?)\*\*|`([^`]+)`|\[(\d+(?:\s*,\s*\d+)*)\]/g;
  let last = 0;
  let match;
  while ((match = pattern.exec(text)) !== null) {
    parent.appendChild(document.createTextNode(text.slice(last, match.index)));
    if (match[1] !== undefined) {
      const strong = el("strong");
      addInline(strong, match[1], id);
      parent.appendChild(strong);
    } else if (match[2] !== undefined) {
      parent.appendChild(el("code", "", match[2]));
    } else {
      match[3].split(",").forEach((raw) => {
        const number = parseInt(raw.trim(), 10);
        const chip = el("button", "chip", String(number));
        chip.type = "button";
        chip.setAttribute("aria-label", "Show source " + number);
        chip.addEventListener("click", () => showSource(id, number));
        parent.appendChild(chip);
      });
    }
    last = pattern.lastIndex;
  }
  parent.appendChild(document.createTextNode(text.slice(last)));
}

function answerWithChips(text, id) {
  const box = el("div", "answer rich");
  let list = null;
  let paragraph = null;
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    const item = line.match(/^(?:[*\-\u2022]|\d+[.)])\s+(.*)$/);
    if (!line) { list = null; paragraph = null; continue; }
    if (item) {
      if (!list) {
        list = el(/^\d/.test(line) ? "ol" : "ul");
        box.appendChild(list);
      }
      const li = el("li");
      addInline(li, item[1], id);
      list.appendChild(li);
      paragraph = null;
    } else {
      list = null;
      if (!paragraph) { paragraph = el("p"); box.appendChild(paragraph); }
      else paragraph.appendChild(el("br"));
      addInline(paragraph, line, id);
    }
  }
  return box;
}

function showSource(id, number) {
  const card = document.getElementById("src-" + id + "-" + number);
  if (!card) return;
  card.open = true;
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  card.classList.add("flash");
  setTimeout(() => card.classList.remove("flash"), 1500);
}

function sourceCard(source, id) {
  const card = el("details", "source");
  card.id = "src-" + id + "-" + source.n;
  const place = source.location ? ", " + source.location : "";
  const summary = el("summary", "", "[" + source.n + "] " + source.source + place);
  if (source.score !== null) summary.appendChild(el("span", "score", "  score " + source.score));
  card.append(summary, el("p", "", source.text));
  return card;
}

function sourceGroup(title, sources, id) {
  const group = el("div", "sources");
  group.appendChild(el("h3", "", title));
  sources.forEach((source) => group.appendChild(sourceCard(source, id)));
  return group;
}

function feedbackRow(data) {
  const row = el("div", "feedback");
  const thanks = el("span", "thanks");
  const send = async (rating, button) => {
    row.querySelectorAll("button").forEach((b) => { b.disabled = true; });
    try {
      await api("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: data.question,
          answer: data.answer,
          rating,
          cited_chunk_ids: data.sources.filter((s) => s.cited).map((s) => s.chunk_id),
        }),
      });
      thanks.textContent = "Thanks, saved.";
    } catch (error) {
      thanks.textContent = error.message;
      row.querySelectorAll("button").forEach((b) => { b.disabled = false; });
    }
  };
  const up = el("button", "", "Yes");
  const down = el("button", "", "No");
  up.type = down.type = "button";
  up.addEventListener("click", () => send("up", up));
  down.addEventListener("click", () => send("down", down));
  row.append(el("span", "", "Was this helpful?"), up, down, thanks);
  return row;
}

function renderAnswer(box, data, id) {
  box.replaceChildren();
  box.classList.toggle("not-found", !data.answered);
  if (data.standalone_question && data.standalone_question !== data.question) {
    box.appendChild(el("p", "note", "Searched for: " + data.standalone_question));
  }
  box.appendChild(answerWithChips(data.answer, id));
  data.warnings.forEach((warning) => box.appendChild(el("p", "banner warn", warning)));

  const cited = data.sources.filter((s) => s.cited);
  const others = data.sources.filter((s) => !s.cited);
  if (cited.length) box.appendChild(sourceGroup("Sources cited", cited, id));
  if (others.length) {
    const title = data.answered ? "Other passages that were searched"
      : data.llm_called ? "Passages the model looked at" : "Closest passages (not used)";
    box.appendChild(sourceGroup(title, others, id));
  }
  box.appendChild(feedbackRow(data));
}

// Reads the server's event stream: lines like  data: {"type":"token","text":"Hi"}  separated by blank lines.
async function streamAsk(question, onEvent) {
  const response = await fetch("/api/ask/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history: chatHistory.slice(-6) }),
  });
  if (!response.ok) throw await errorFrom(response);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let end;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      const line = frame.split("\n").find((l) => l.startsWith("data: "));
      if (line) onEvent(JSON.parse(line.slice(6)));
    }
  }
}

async function ask(question) {
  busy = true;
  updateAskState();
  els.emptyChat.hidden = true;
  const id = ++messageId;
  els.messages.appendChild(el("div", "msg user", question));
  const box = el("div", "msg bot");
  const note = el("p", "note");
  note.hidden = true;
  const text = el("p", "answer waiting", "Searching your documents...");
  box.append(note, text);
  els.messages.appendChild(box);
  box.scrollIntoView({ behavior: "smooth", block: "nearest" });

  let streamed = "";
  let finished = false;
  try {
    await streamAsk(question, (event) => {
      if (event.type === "rewrite") {
        note.textContent = "Searching for: " + event.text;
        note.hidden = false;
      } else if (event.type === "token") {
        if (!streamed) { text.classList.remove("waiting"); text.textContent = ""; }
        streamed += event.text;
        text.textContent = streamed;
      } else if (event.type === "done") {
        finished = true;
        renderAnswer(box, event, id);
        chatHistory.push({ role: "user", content: question });
        chatHistory.push({ role: "assistant", content: event.answer.slice(0, 1500) });
        chatHistory = chatHistory.slice(-8);
      } else if (event.type === "error") {
        throw new Error(event.text);
      }
    });
    if (!finished) throw new Error("The answer was cut off. Please try again.");
  } catch (error) {
    box.replaceChildren(el("p", "banner error", error.message));
  } finally {
    busy = false;
    updateAskState();
    els.question.focus();
  }
}

els.form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = els.question.value.trim();
  if (!question || busy || fileCount === 0) return;
  els.question.value = "";
  ask(question);
});

// Enter sends, Shift+Enter adds a new line.
els.question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    els.form.requestSubmit();
  }
});

els.newChat.addEventListener("click", () => {
  if (busy) return;
  chatHistory = [];
  els.messages.replaceChildren(els.emptyChat);
  els.emptyChat.hidden = false;
  els.question.focus();
});

// ---------- start ----------
function start() {
  els.app.hidden = false;
  loadFiles();
}

async function init() {
  try {
    const session = await api("/api/session");
    if (session.auth_required && !session.authenticated) showLogin();
    else start();
  } catch (error) {
    setStatus(error.message, "err");
    els.app.hidden = false;
  }
}

init();