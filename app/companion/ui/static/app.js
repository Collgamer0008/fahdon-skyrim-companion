// Fahdon app — vanilla JS front end for the local API.
"use strict";

// The desktop window gets its token in the URL. A phone (over Tailscale) logs in with a password instead.
const URL_TOKEN = new URLSearchParams(location.search).get("t") || "";
const REMOTE = !URL_TOKEN;
let TOKEN = URL_TOKEN || localStorage.getItem("fahdon_remote") || "";
if (REMOTE) document.documentElement.classList.add("remote");
const $ = (sel) => document.querySelector(sel);
const SUGGESTIONS = [
  "I haven't played in a long time. Where was I?",
  "What should I do next?",
  "What did I do last session?",
  "Who is Delphine?",
  "What happened to the Dwemer?",
  "How many dragon souls have I collected?",
];

let state = { status: null, recapLoaded: false, journalLoaded: false, busy: false };

// ---------- helpers ----------
async function api(path, body) {
  const opts = { headers: { "X-Fahdon-Token": TOKEN } };
  if (body !== undefined) {
    opts.method = "POST";
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const r = await fetch(path, opts);
  if (r.status === 401 && REMOTE) { showLogin(); throw new Error("Please log in."); }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || data.error || `HTTP ${r.status}`);
  return data;
}

async function stream(path, body, onDelta) {
  const r = await fetch(path, {
    method: "POST",
    headers: { "X-Fahdon-Token": TOKEN, "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (r.status === 401 && REMOTE) { showLogin(); throw new Error("Please log in."); }
  if (!r.ok) {
    const data = await r.json().catch(() => ({}));
    throw new Error(data.detail || `HTTP ${r.status}`);
  }
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = "", last = null;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let nl;
    while ((nl = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line) continue;
      const msg = JSON.parse(line);
      if (msg.delta !== undefined) onDelta(msg.delta);
      else last = msg;
    }
  }
  if (last && last.error) throw new Error(friendlyError(last));
  return last || {};
}

function friendlyError(e) {
  switch (e.error) {
    case "RATE_LIMIT": return "Groq is busy right now (free-tier limit). Give it half a minute and ask again.";
    case "BAD_KEY": return "Groq rejected the API key. Add a new key in setup.";
    case "NETWORK": return "Couldn't reach Groq. Check your internet connection.";
    case "NO_KEY": return "No Groq key is set up yet.";
    default: return e.message || "Something went wrong.";
  }
}

function esc(s) {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

// [F2] / [F2, L3] -> chips; sources maps tag -> description (known once an answer is done)
function withCitations(text, sources) {
  return esc(text).replace(/\[((?:[FL]\d+)(?:\s*,\s*[FL]\d+)*)\]/g, (_, tags) =>
    tags.split(/\s*,\s*/).map((t) => {
      const src = sources && sources[t] ? sources[t] : t.startsWith("F") ? "your save" : "lore";
      return `<span class="cite" title="${esc(src)}">${t}</span>`;
    }).join(""));
}

function show(id) {
  for (const s of document.querySelectorAll(".screen")) s.classList.add("hidden");
  $("#" + id).classList.remove("hidden");
}

function openLink(url) {
  if (window.pywebview && window.pywebview.api) window.pywebview.api.open_url(url);
  else window.open(url, "_blank");
}

// ---------- login (remote devices) ----------
function showLogin() {
  localStorage.removeItem("fahdon_remote");
  TOKEN = "";
  show("login");
  $("#login-pw").focus();
}

$("#login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const msg = $("#login-msg");
  msg.classList.remove("error");
  msg.textContent = "Checking…";
  const r = await fetch("/api/login", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ password: $("#login-pw").value }) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) { msg.classList.add("error"); msg.textContent = data.error || `HTTP ${r.status}`; return; }
  TOKEN = data.token;
  localStorage.setItem("fahdon_remote", TOKEN);
  $("#login-pw").value = "";
  msg.textContent = "";
  boot();
});

// ---------- phone access panel (desktop) ----------
async function refreshRemote() {
  const st = await api("/api/remote/status");
  const el = $("#remote-state");
  if (!st.tailscale_ip) {
    el.innerHTML = `<span class="msg error">Tailscale isn't connected on this PC yet. Install it from
      <span class="link" data-href="https://tailscale.com/download">tailscale.com/download</span> and sign in.</span>`;
  } else if (st.running) {
    el.innerHTML = `<span class="ok">On.</span> On your phone (with Tailscale on), open
      <b class="copy">${esc(st.url)}</b> and enter your password.`;
  } else if (st.enabled) {
    el.innerHTML = `<span class="msg error">Not running: ${esc(st.error || "unknown error")}</span>`;
  } else {
    el.innerHTML = `Off. Set a password to turn it on. Your phone will use <b>${esc(st.url)}</b>.`;
  }
  $("#remote-off").classList.toggle("hidden", !st.enabled);
  for (const l of el.querySelectorAll(".link")) l.addEventListener("click", () => openLink(l.dataset.href));
}
$("#phone").addEventListener("click", async () => {
  $("#remote-panel").classList.remove("hidden");
  $("#remote-msg").textContent = "";
  refreshRemote().catch((e) => { $("#remote-msg").textContent = e.message; });
});
$("#remote-close").addEventListener("click", () => $("#remote-panel").classList.add("hidden"));
$("#remote-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const msg = $("#remote-msg");
  msg.classList.remove("error");
  try {
    await api("/api/remote/password", { password: $("#remote-pw").value });
    $("#remote-pw").value = "";
    msg.textContent = "Password set. Any device logged in before has to log in again.";
  } catch (err) { msg.classList.add("error"); msg.textContent = err.message; }
  refreshRemote().catch(() => {});
});
$("#remote-off").addEventListener("click", async () => {
  if (!confirm("Turn off phone access? Every device gets logged out.")) return;
  await api("/api/remote/disable", {});
  refreshRemote().catch(() => {});
});

// ---------- boot ----------
async function boot() {
  if (REMOTE && !TOKEN) return showLogin();
  const st = await api("/api/status");
  state.status = st;
  if (!st.setup.game_found || !st.setup.key_present) return showSetup(st);
  if (st.loading.active) return showLoading();
  if (st.session) return showMain(st.session);
  return showSaves();
}

// ---------- setup ----------
function showSetup(st) {
  show("setup");
  const g = $("#setup-game");
  g.innerHTML = st.setup.game_found
    ? `<h3>Skyrim</h3><p class="ok">Found at ${esc(st.setup.game_dir)}</p><p class="fine">Saves: ${esc(st.setup.saves_dir)}</p>`
    : `<h3>Skyrim</h3><p class="msg error">Skyrim Special Edition wasn't found. ${esc(st.setup.env_error || "")}</p>`;
  if (st.setup.key_present) $("#key-msg").textContent = "A key is already saved. Paste a new one to replace it.";
}

$("#key-save").addEventListener("click", async () => {
  const key = $("#key-input").value.trim();
  const msg = $("#key-msg");
  msg.classList.remove("error");
  msg.textContent = "Checking the key with Groq…";
  try {
    await api("/api/key", { key });
    msg.textContent = "Key saved.";
    $("#key-input").value = "";
    setTimeout(boot, 600);
  } catch (e) {
    msg.classList.add("error");
    msg.textContent = e.message;
  }
});

document.addEventListener("click", (e) => {
  const el = e.target.closest("[data-href]");
  if (el) openLink(el.dataset.href);
});

// ---------- save picker ----------
async function showSaves() {
  show("saves");
  $("#saves-back").classList.toggle("hidden", !state.status?.session);
  const list = $("#save-list");
  list.innerHTML = `<p class="bar-hint">Reading your saves…</p>`;
  const { characters } = await api("/api/saves");
  if (!characters.length) {
    list.innerHTML = `<p class="msg error">No saves found in ${esc(state.status.setup.saves_dir || "")}.</p>`;
    return;
  }
  list.innerHTML = characters.map((c) => `
    <h2 class="char-title">${esc(c.name)} <span class="fine">· ${c.saves.length} saves</span></h2>
    <div class="grid">${c.saves.map((s) => `
      <div class="save-card" data-file="${esc(s.file)}">
        <img loading="lazy" src="/api/shot/${encodeURIComponent(s.file)}?t=${encodeURIComponent(TOKEN)}" alt="">
        <div class="meta">
          <div class="loc">${esc(s.location)}<span class="badge">${esc(s.kind)}</span></div>
          <div class="sub">Level ${s.level} ${esc(s.race)} · ${esc(s.played)}</div>
          <div class="sub">${esc(s.saved_at)}</div>
        </div>
      </div>`).join("")}
    </div>`).join("");
  for (const card of list.querySelectorAll(".save-card")) {
    card.addEventListener("click", () => loadSave(card.dataset.file));
  }
}

$("#saves-back").addEventListener("click", () => showMain(state.status.session));
$("#change-save").addEventListener("click", showSaves);

async function loadSave(file) {
  try {
    await api("/api/load", { file });
  } catch (e) {
    alert(e.message);
    return;
  }
  showLoading();
}

// ---------- loading ----------
function showLoading() {
  show("loading");
  $("#load-err").textContent = "";
  $("#load-retry").classList.add("hidden");
  const poll = async () => {
    const st = await api("/api/status");
    state.status = st;
    $("#load-msg").textContent = st.loading.message || "";
    if (st.loading.error) {
      $("#load-err").textContent = st.loading.error;
      $("#load-retry").classList.remove("hidden");
      return;
    }
    if (!st.loading.active && st.session) return showMain(st.session);
    setTimeout(poll, 350);
  };
  poll();
}
$("#load-retry").addEventListener("click", showSaves);

// ---------- main ----------
function showMain(s) {
  show("main");
  state.recapLoaded = false;
  state.journalLoaded = false;
  $("#who").innerHTML = `<b>${esc(s.name)}</b> <span>· level ${s.level} ${esc(s.race)} · ${esc(s.location)} · ${esc(s.played)}</span>`;
  $("#spoiler").value = String(state.status.spoiler);
  $("#storylines").innerHTML = s.storylines.map((l) => {
    const pct = l.total ? Math.round((l.finished ? l.total : Math.max(0, l.step - 1)) / l.total * 100) : 0;
    return `<div class="storyline">
      <span class="name">${esc(l.title)}</span>
      <span class="step">${l.started ? (l.finished ? "complete" : `${l.step} / ${l.total}`) : "not begun"}</span>
      <div class="progress"><div style="width:${pct}%"></div></div>
      ${l.quest && l.started ? `<div class="quest">${esc(l.quest)}</div>` : ""}
      ${l.objective ? `<div class="obj">${esc(l.objective)}</div>` : ""}
    </div>`;
  }).join("");
  $("#deeds").innerHTML = Object.entries(s.stats).filter(([, v]) => v != null)
    .map(([k, v]) => `<span>${esc(k)}</span><span>${v}</span>`).join("");
  const u = state.status.uesp;
  $("#credits").innerHTML = u
    ? `Lore library includes ${u.articles.toLocaleString()} articles from the
       <span class="link" data-href="https://en.uesp.net/wiki/Main_Page">UESP wiki</span>
       (<span class="link" data-href="https://creativecommons.org/licenses/by-sa/2.5/">CC BY-SA 2.5</span>),
       dump of ${esc(u.dump_date)}.`
    : "";
  $("#log").innerHTML = "";
  addTurn("fahdon", `Drem, ${s.name}. Peace, friend. I remember the road we've walked. Ask me anything about it, or about the world.`);
  $("#suggest").innerHTML = SUGGESTIONS.map((q) => `<button class="chip">${esc(q)}</button>`).join("");
  for (const chip of $("#suggest").querySelectorAll(".chip")) {
    chip.addEventListener("click", () => ask(chip.textContent));
  }
  const wanted = location.hash.slice(1);
  selectTab(["chat", "recap", "journal"].includes(wanted) ? wanted : "chat");
  $("#ask-input").focus();
}

$("#spoiler").addEventListener("change", async (e) => {
  await api("/api/settings", { spoiler: Number(e.target.value) });
  state.status.spoiler = Number(e.target.value);
  state.recapLoaded = false;
  if (!$("#tab-recap").classList.contains("hidden")) loadRecap(false);
});

$("#forget").addEventListener("click", async () => {
  if (!confirm("Make Fahdon forget everything you've talked about with this character? This can't be undone.")) return;
  try {
    await api("/api/memory/forget", {});
    addTurn("fahdon", "(Fahdon's memory of your talks has been wiped. He starts fresh with you.)");
  } catch (e) {
    addTurn("fahdon", `(Couldn't wipe the memory: ${e.message})`);
  }
});

// ---------- tabs ----------
for (const t of document.querySelectorAll(".tab")) t.addEventListener("click", () => selectTab(t.dataset.tab));

function selectTab(name) {
  for (const t of document.querySelectorAll(".tab")) t.classList.toggle("active", t.dataset.tab === name);
  for (const p of document.querySelectorAll(".tabpane")) p.classList.toggle("hidden", p.id !== "tab-" + name);
  if (name === "recap" && !state.recapLoaded) loadRecap(false);
  if (name === "journal" && !state.journalLoaded) loadJournal();
}

// ---------- chat ----------
function addTurn(who, text) {
  const div = document.createElement("div");
  div.className = `turn ${who}`;
  div.innerHTML = `<div class="who-label">${who === "player" ? "You" : "Fahdon"}</div><div class="text"></div>`;
  div.querySelector(".text").innerHTML = who === "player" ? esc(text) : withCitations(text);
  $("#log").appendChild(div);
  $("#log").scrollTop = $("#log").scrollHeight;
  return div;
}

async function ask(question) {
  question = question.trim();
  if (!question || state.busy) return;
  state.busy = true;
  $("#ask-btn").disabled = true;
  $("#suggest").innerHTML = "";
  addTurn("player", question);
  const turn = addTurn("fahdon", "");
  const box = turn.querySelector(".text");
  box.classList.add("caret");
  let text = "";
  try {
    const done = await stream("/api/ask", { question }, (d) => {
      text += d;
      box.innerHTML = withCitations(text);
      $("#log").scrollTop = $("#log").scrollHeight;
    });
    box.innerHTML = withCitations(text.trim(), done.sources);
    const srcs = Object.entries(done.sources || {});
    if (srcs.length) {
      const s = document.createElement("div");
      s.className = "sources";
      s.innerHTML = srcs.map(([t, d]) => {
        const [label, url] = d.split(" · https://");
        const text = url ? `<span class="link" data-href="https://${esc(url)}">${esc(label)}</span>` : esc(d);
        return `<span><span class="cite">${t}</span> ${text}</span>`;
      }).join("");
      turn.appendChild(s);
    }
  } catch (e) {
    box.classList.add("error");
    box.textContent = e.message;
  } finally {
    box.classList.remove("caret");
    state.busy = false;
    $("#ask-btn").disabled = false;
    $("#log").scrollTop = $("#log").scrollHeight;
  }
}

$("#ask-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("#ask-input").value;
  $("#ask-input").value = "";
  ask(q);
});

// ---------- recap ----------
async function loadRecap(fresh) {
  if (state.busy) return;
  state.busy = true;
  state.recapLoaded = true;
  const box = $("#recap-text");
  box.innerHTML = "";
  box.classList.add("caret");
  $("#recap-new").disabled = true;
  let text = "";
  try {
    await stream("/api/recap", { new: fresh }, (d) => {
      text += d;
      box.innerHTML = withCitations(text);
    });
  } catch (e) {
    box.textContent = e.message;
    state.recapLoaded = false;
  } finally {
    box.classList.remove("caret");
    $("#recap-new").disabled = false;
    state.busy = false;
  }
}
$("#recap-new").addEventListener("click", () => loadRecap(true));

// ---------- journal ----------
async function loadJournal() {
  state.journalLoaded = true;
  const box = $("#journal");
  box.innerHTML = "<p>Opening your journal…</p>";
  try {
    const { sessions } = await api("/api/journal");
    box.innerHTML = sessions.map((s) => `
      <div class="session">
        <h3>${esc(s.label)}</h3>
        <div class="summary">${esc(s.summary)}</div>
        ${s.saves.map((sv) => `
          <details>
            <summary>Level ${sv.level} · ${esc(sv.location)} · ${sv.hours} h played <span class="fine">(${sv.events.length} entries)</span></summary>
            <ul>${sv.events.map((e) => `<li class="${e.kind}">${esc(e.text)}</li>`).join("")}</ul>
          </details>`).join("")}
      </div>`).join("");
  } catch (e) {
    box.textContent = e.message;
    state.journalLoaded = false;
  }
}

// ---------- the game (in-game plugin) ----------
async function pollGame() {
  try {
    const st = await api("/api/status");
    const el = $("#game");
    if (st.game) {
      const t = st.target;
      const sc = st.scene;
      const place = sc && sc.places && sc.places.length ? sc.places[0] : sc && sc.cell;
      el.innerHTML = `<span class="dot"></span>Skyrim connected` +
        (place ? ` · in <b>${esc(place)}</b>` : "") +
        (t && t.name ? ` · looking at <b>${esc(t.name)}</b> (${esc(t.kind)})` : "");
      el.classList.remove("hidden");
    } else {
      el.classList.add("hidden");
    }
  } catch (_) { /* app shutting down */ }
  setTimeout(pollGame, 1000);
}
pollGame();

boot().catch((e) => {
  document.body.innerHTML = `<p style="padding:30px;color:#c46a5a">Fahdon couldn't start: ${esc(e.message)}</p>`;
});
