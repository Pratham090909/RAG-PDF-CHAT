// RAG PDF Chat: browser side. No framework, no build step.
// Security: text from the server or the document is only ever inserted with
// textContent / createTextNode, never innerHTML, so a PDF cannot inject markup.
"use strict";

const HEADERS = { "X-Requested-With": "rag-pdf" };
const CITATION = /\[(\d+(?:\s*[,;]\s*\d+)*)\]/g;
const POLL_MS = 1500;

const $ = (id) => document.getElementById(id);
const el = {
  documents: $("documents"),
  noDocuments: $("no-documents"),
  upload: $("upload"),
  uploadStatus: $("upload-status"),
  conversationsPanel: $("conversations-panel"),
  conversations: $("conversations"),
  noConversations: $("no-conversations"),
  docTitle: $("doc-title"),
  docStatus: $("doc-status"),
  newChat: $("new-chat"),
  messages: $("messages"),
  emptyState: $("empty-state"),
  form: $("ask-form"),
  question: $("question"),
  send: $("send"),
  sourcePanel: $("source-panel"),
  sourceTitle: $("source-title"),
  sourcePage: $("source-page"),
  sourceText: $("source-text"),
  closeSource: $("close-source"),
  template: $("message-template"),
};

const state = {
  documents: [],
  conversations: [],
  selectedId: null,
  sessionId: null,
  busy: false,
  pollTimer: null,
};

// ------------------------------------------------------------------ API helpers

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { ...HEADERS, ...(options.headers || {}) },
  });
  if (response.status === 401) {
    // signed out (session expired, password changed): back to the sign-in page
    window.location.assign("/login");
    throw new Error("Please sign in.");
  }
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      message = (await response.json()).error || message;
    } catch (_) { /* not JSON */ }
    throw new Error(message);
  }
  return response;
}

const postJSON = (path, body) =>
  api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body || {}),
  });

// ------------------------------------------------------------------ documents

async function loadDocuments() {
  const data = await (await api("/api/documents")).json();
  state.documents = data.documents;
  renderDocuments();
  const selected = currentDocument();
  if (selected) renderDocumentStatus(selected);
  schedulePollIfIndexing();
}

function currentDocument() {
  return state.documents.find((d) => d.id === state.selectedId) || null;
}

const STATUS_LABEL = {
  new: "Not indexed",
  indexing: "Indexing…",
  ready: "Ready",
  error: "Error",
};

function renderDocuments() {
  el.documents.replaceChildren();
  el.noDocuments.hidden = state.documents.length > 0;
  for (const doc of state.documents) {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "doc" + (doc.id === state.selectedId ? " selected" : "");
    button.setAttribute("aria-pressed", String(doc.id === state.selectedId));

    const name = document.createElement("span");
    name.className = "doc-name";
    name.textContent = doc.name;
    const badge = document.createElement("span");
    badge.className = `badge ${doc.status}`;
    badge.textContent = STATUS_LABEL[doc.status] || doc.status;

    button.append(name, badge);
    button.addEventListener("click", () => selectDocument(doc.id));
    item.append(button);
    el.documents.append(item);
  }
}

function renderDocumentStatus(doc) {
  el.docTitle.textContent = doc.name;
  if (doc.status === "ready") {
    const cache = doc.from_cache ? " · loaded from cache" : "";
    el.docStatus.textContent = `${doc.pages} pages · ${doc.chunks} passages${cache}`;
  } else if (doc.status === "indexing") {
    el.docStatus.textContent =
      "Indexing… the first time takes a minute or two for a long PDF; later it loads from the cache.";
  } else if (doc.status === "error") {
    el.docStatus.textContent = `Indexing failed: ${doc.error}`;
  } else {
    el.docStatus.textContent = "Not indexed yet.";
  }
}

async function selectDocument(id) {
  if (state.busy) return;
  state.selectedId = id;
  state.sessionId = null;
  state.conversations = [];
  renderConversations();
  clearMessages();
  closeSource();
  setChatEnabled(false);
  renderDocuments();

  let doc = currentDocument();
  renderDocumentStatus(doc);
  if (doc.status === "new" || doc.status === "error") {
    doc = await (await postJSON(`/api/documents/${doc.id}/index`)).json();
    updateDocument(doc);
  }
  if (doc.status === "ready") {
    await startSession();
  } else {
    schedulePollIfIndexing();
  }
}

function updateDocument(doc) {
  const i = state.documents.findIndex((d) => d.id === doc.id);
  if (i >= 0) state.documents[i] = doc;
  else state.documents.push(doc);
  renderDocuments();
  if (doc.id === state.selectedId) renderDocumentStatus(doc);
}

function schedulePollIfIndexing() {
  clearTimeout(state.pollTimer);
  if (!state.documents.some((d) => d.status === "indexing")) return;
  state.pollTimer = setTimeout(async () => {
    try {
      const before = currentDocument();
      await loadDocuments();
      const after = currentDocument();
      if (after && before && before.status !== "ready" && after.status === "ready") {
        await startSession();
      }
    } catch (error) {
      el.docStatus.textContent = `Lost contact with the server: ${error.message}`;
    }
  }, POLL_MS);
}

async function uploadFile(file) {
  if (!file) return;
  el.uploadStatus.textContent = `Uploading ${file.name}…`;
  const form = new FormData();
  form.append("file", file);
  try {
    const doc = await (await api("/api/documents", { method: "POST", body: form })).json();
    el.uploadStatus.textContent = "";
    updateDocument(doc);
    await selectDocument(doc.id);
  } catch (error) {
    el.uploadStatus.textContent = error.message;
  } finally {
    el.upload.value = "";
  }
}

// ------------------------------------------------------------------ conversation

// A new conversation, or with conversationId a saved one, reopened with its messages.
async function startSession(conversationId = null) {
  const doc = currentDocument();
  if (!doc || doc.status !== "ready") return;
  const body = { document_id: doc.id };
  if (conversationId) body.conversation_id = conversationId;
  const data = await (await postJSON("/api/sessions", body)).json();
  state.sessionId = data.session_id;
  updateDocument(data.document);
  clearMessages();
  closeSource();
  for (const message of data.messages) {
    addMessage("user").body.textContent = message.question;
    renderAnswer(addMessage("assistant"), message.answer);
  }
  scrollToBottom();
  setChatEnabled(true);
  el.question.focus();
  await loadConversations();
}

// ------------------------------------------------------------------ saved conversations

async function loadConversations() {
  const doc = currentDocument();
  if (!doc) return;
  const query = new URLSearchParams({ document_id: doc.id });
  const data = await (await api(`/api/conversations?${query}`)).json();
  if (state.selectedId !== doc.id) return; // another document was picked meanwhile
  state.conversations = data.conversations;
  renderConversations();
}

const WHEN = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

function renderConversations() {
  el.conversations.replaceChildren();
  el.conversationsPanel.hidden = !state.selectedId;
  el.noConversations.hidden = state.conversations.length > 0;
  for (const conversation of state.conversations) {
    const item = document.createElement("li");
    item.className = "conv" + (conversation.id === state.sessionId ? " selected" : "");

    const open = document.createElement("button");
    open.type = "button";
    open.className = "conv-open";
    open.setAttribute("aria-current", String(conversation.id === state.sessionId));
    const title = document.createElement("span");
    title.className = "conv-title";
    title.textContent = conversation.title;
    const when = document.createElement("span");
    when.className = "muted small";
    const count = conversation.messages === 1 ? "1 question" : `${conversation.messages} questions`;
    when.textContent = `${WHEN.format(new Date(conversation.updated * 1000))} · ${count}`;
    open.append(title, when);
    open.addEventListener("click", () => openConversation(conversation.id));

    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "icon-button conv-delete";
    remove.textContent = "×";
    remove.title = "Delete conversation";
    remove.setAttribute("aria-label", `Delete conversation: ${conversation.title}`);
    remove.addEventListener("click", () => deleteConversation(conversation));

    item.append(open, remove);
    el.conversations.append(item);
  }
}

async function openConversation(id) {
  if (state.busy || id === state.sessionId) return;
  try {
    await startSession(id);
  } catch (error) {
    el.docStatus.textContent = error.message;
    await loadConversations();
  }
}

async function deleteConversation(conversation) {
  if (state.busy) return;
  if (!window.confirm(`Delete "${conversation.title}"? This can't be undone.`)) return;
  try {
    await postJSON(`/api/conversations/${conversation.id}/delete`);
  } catch (error) {
    el.docStatus.textContent = error.message;
  }
  if (conversation.id === state.sessionId) await startSession();
  else await loadConversations();
}

function setChatEnabled(enabled) {
  el.question.disabled = !enabled;
  el.send.disabled = !enabled || state.busy;
  el.newChat.disabled = !enabled;
}

function clearMessages() {
  el.messages.replaceChildren(el.emptyState);
  el.emptyState.hidden = false;
}

function addMessage(role) {
  el.emptyState.hidden = true;
  const node = el.template.content.firstElementChild.cloneNode(true);
  node.classList.add(role);
  node.querySelector(".role").textContent = role === "user" ? "You" : "Answer";
  el.messages.append(node);
  return {
    node,
    body: node.querySelector(".body"),
    sources: node.querySelector(".sources"),
  };
}

function scrollToBottom() {
  el.messages.scrollTop = el.messages.scrollHeight;
}

async function ask(question) {
  state.busy = true;
  setChatEnabled(true);
  addMessage("user").body.textContent = question;
  const reply = addMessage("assistant");
  reply.node.classList.add("pending");
  reply.body.textContent = "";
  scrollToBottom();

  let streamed = "";
  try {
    const response = await postJSON(`/api/sessions/${state.sessionId}/ask`, { question });
    await readEvents(response, {
      token: (data) => {
        streamed += data.text;
        reply.body.textContent = streamed;
        scrollToBottom();
      },
      done: (data) => renderAnswer(reply, data),
      error: (data) => renderError(reply, data.message),
    });
  } catch (error) {
    renderError(reply, error.message);
  } finally {
    reply.node.classList.remove("pending");
    state.busy = false;
    setChatEnabled(true);
    el.question.focus();
    scrollToBottom();
  }
  loadConversations().catch(() => {}); // the answer is saved: show it in the list
}

// Server-Sent Events over a POST response: "event: name\ndata: {json}\n\n" blocks.
async function readEvents(response, handlers) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let end;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      let event = "message";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (handlers[event]) handlers[event](JSON.parse(data));
    }
  }
}

function renderAnswer(reply, answer) {
  const byRef = new Map(answer.sources.filter((s) => s.ref).map((s) => [s.ref, s]));
  reply.body.replaceChildren(...withCitations(answer.text, byRef));
  reply.node.classList.toggle("not-found", !answer.found);

  reply.sources.replaceChildren();
  if (!answer.sources.length) return;
  const label = document.createElement("span");
  label.className = "muted small";
  label.textContent = "Sources:";
  reply.sources.append(label);
  for (const source of answer.sources) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip";
    chip.textContent = source.ref ? `[${source.ref}] page ${source.page}` : `page ${source.page}`;
    chip.addEventListener("click", () => openSource(source));
    reply.sources.append(chip);
  }
}

// Turn "fact [1] and [2, 3]." into text nodes and clickable citation buttons.
function withCitations(text, byRef) {
  const nodes = [];
  let last = 0;
  for (const match of text.matchAll(CITATION)) {
    if (match.index > last) nodes.push(document.createTextNode(text.slice(last, match.index)));
    const refs = match[1].split(/[,;]/).map((r) => Number(r.trim()));
    for (const ref of refs) {
      const source = byRef.get(ref);
      if (!source) {
        nodes.push(document.createTextNode(`[${ref}]`));
        continue;
      }
      const cite = document.createElement("button");
      cite.type = "button";
      cite.className = "cite";
      cite.textContent = String(ref);
      cite.title = `Page ${source.page}`;
      cite.setAttribute("aria-label", `Source ${ref}, page ${source.page}`);
      cite.addEventListener("click", () => openSource(source));
      nodes.push(cite);
    }
    last = match.index + match[0].length;
  }
  if (last < text.length) nodes.push(document.createTextNode(text.slice(last)));
  return nodes;
}

function renderError(reply, message) {
  reply.node.classList.add("error");
  reply.body.textContent = message;
}

// ------------------------------------------------------------------ source panel

function openSource(source) {
  el.sourceTitle.textContent = source.ref ? `Source [${source.ref}]` : "Source";
  el.sourcePage.textContent = `Page ${source.page}`;
  el.sourceText.textContent = source.text || source.snippet;
  el.sourcePanel.hidden = false;
  el.closeSource.focus();
}

function closeSource() {
  el.sourcePanel.hidden = true;
}

// ------------------------------------------------------------------ wiring

el.form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = el.question.value.trim();
  if (!question || state.busy || !state.sessionId) return;
  el.question.value = "";
  autoSize();
  ask(question);
});

el.question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    el.form.requestSubmit();
  }
});

function autoSize() {
  el.question.style.height = "auto";
  el.question.style.height = `${Math.min(el.question.scrollHeight, 200)}px`;
}
el.question.addEventListener("input", autoSize);

// New chat: a fresh conversation; the current one stays in the saved list.
el.newChat.addEventListener("click", async () => {
  if (!state.sessionId || state.busy) return;
  try {
    await startSession();
  } catch (error) {
    el.docStatus.textContent = error.message;
  }
});

el.upload.addEventListener("change", () => uploadFile(el.upload.files[0]));

const logoutButton = $("logout"); // only on the page when accounts are on
if (logoutButton) {
  logoutButton.addEventListener("click", async () => {
    try {
      await postJSON("/logout");
    } finally {
      window.location.assign("/login");
    }
  });
}
el.closeSource.addEventListener("click", closeSource);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") closeSource();
});

loadDocuments().catch((error) => {
  el.docStatus.textContent = `Could not reach the server: ${error.message}`;
});
