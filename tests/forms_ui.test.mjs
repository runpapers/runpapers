// Offline UI tests for self-hosted /forms.js: passive zero-Turnstile load, lazy Turnstile injection,
// Vote, Request, Comment & #report-problem flows, live public-counts refresh, and Turnstile-down fallback.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { makeTestTmpDir } from "./_tmp.mjs";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, "..");
const VENV_PY = path.join(ROOT, ".venv", "bin", "python");
const PYTHON = fs.existsSync(VENV_PY) ? VENV_PY : "python3";
const require = createRequire(import.meta.url);

const { tmpRoot, cleanup: cleanupTmpRoot } = makeTestTmpDir("rp-forms-ui-");
const siteDir = path.join(tmpRoot, "site");
const emptyL1Dir = path.join(tmpRoot, "empty-l1");
const intakeFixture = path.join(tmpRoot, "intake.json");

try {
  fs.writeFileSync(
    intakeFixture,
    JSON.stringify({
      turnstile_sitekey: "0x4AAA_built_key",
      votes: { "10.1016/j.cell.2026.09.014": 4 },
      approved_comments: {},
    }),
  );

  execFileSync(
    PYTHON,
    [
      "-c",
      "import sys; from pathlib import Path; from runpapers import registry, site; " +
        "site.build(registry.Registry(Path(sys.argv[1])), out=Path(sys.argv[2]), base_url='https://runpapers.com', include_unreleased=True, intake_path=Path(sys.argv[3]), l1_dir=Path(sys.argv[4]))",
      ROOT,
      siteDir,
      intakeFixture,
      emptyL1Dir,
    ],
    {
      cwd: ROOT,
      env: { ...process.env, RUNPAPERS_HOME: ROOT, PYTHONPATH: path.join(ROOT, "src") },
      stdio: "pipe",
    },
  );
} catch (err) {
  cleanupTmpRoot();
  throw err;
}

const FormsUI = require(path.join(siteDir, "forms.js"));
const SearchUI = require(path.join(siteDir, "search.js"));
const formsJsRaw = fs.readFileSync(path.join(siteDir, "forms.js"), "utf8");
const requestsHtmlRaw = fs.readFileSync(path.join(siteDir, "requests", "index.html"), "utf8");
const papersHtmlRaw = fs.readFileSync(path.join(siteDir, "papers", "index.html"), "utf8");
const paperDetailHtmlRaw = fs.readFileSync(
  path.join(siteDir, "papers", "10-1016-j-cell-2026-10-012", "index.html"),
  "utf8",
);
const searchData = JSON.parse(fs.readFileSync(path.join(siteDir, "papers", "search.json"), "utf8"));

test.after(() => {
  cleanupTmpRoot();
});

function matchSimpleSelector(el, sel) {
  const s = sel.trim();
  if (!s) return false;
  if (s === "body") return el.tagName === "BODY";
  if (s === "head") return el.tagName === "HEAD";
  if (s === "script") return el.tagName === "SCRIPT";
  if (s === "a") return el.tagName === "A";
  if (s.startsWith(".")) {
    return el.classList.contains(s.slice(1));
  }
  if (s === "[data-rp-form]") return el.getAttribute("data-rp-form") !== null;
  if (s === "[data-turnstile-slot]") return el.getAttribute("data-turnstile-slot") !== null;
  if (s === "[data-vote-status-doi]") return el.getAttribute("data-vote-status-doi") !== null;
  if (s === '[data-select-kind="problem"]') return el.getAttribute("data-select-kind") === "problem";
  if (s === "form[data-rp-form]") return el.tagName === "FORM" && el.getAttribute("data-rp-form") !== null;
  const mAttr = s.match(/^\[([a-z-]+)\]$/);
  if (mAttr) return el.getAttribute(mAttr[1]) !== null;
  const mTagAttr = s.match(/^([a-z]+)\[([a-z-]+)\]$/);
  if (mTagAttr) return el.tagName === mTagAttr[1].toUpperCase() && el.getAttribute(mTagAttr[2]) !== null;
  const mFormKind = s.match(/^form\[data-rp-form="([^"]+)"\]$/);
  if (mFormKind) return el.tagName === "FORM" && el.getAttribute("data-rp-form") === mFormKind[1];
  const mInputName = s.match(/^(input|textarea)\[name="([^"]+)"\]$/);
  if (mInputName) {
    return el.tagName === mInputName[1].toUpperCase() && el.getAttribute("name") === mInputName[2];
  }
  if (s === 'input[type="radio"][name="kind"]') {
    return el.tagName === "INPUT" && el.getAttribute("type") === "radio" && el.getAttribute("name") === "kind";
  }
  if (s === 'button[type="submit"]') {
    return el.tagName === "BUTTON" && el.getAttribute("type") === "submit";
  }
  const mCount = s.match(/^\[data-count-for="([^"]+)"\]$/);
  if (mCount) return el.getAttribute("data-count-for") === mCount[1];
  const mBoxSlug = s.match(/^input\[type="checkbox"\]\[data-group="([^"]+)"\]\[data-slug="([^"]+)"\]$/);
  if (mBoxSlug) {
    return el.tagName === "INPUT" && el.getAttribute("type") === "checkbox" &&
      el.getAttribute("data-group") === mBoxSlug[1] && el.getAttribute("data-slug") === mBoxSlug[2];
  }
  return false;
}

function createDomEnv({ url = "https://runpapers.com/requests/", hash = "", sitekey = "0x4AAA_test", fetchImpl = null } = {}) {
  class DomElement {
    constructor(doc, tagName) {
      this.ownerDocument = doc;
      this.tagName = String(tagName).toUpperCase();
      this.className = "";
      this.attributes = new Map();
      this.children = [];
      this.parentNode = null;
      this.disabled = false;
      this.checked = false;
      this.hidden = false;
      this.value = "";
      this._text = "";
      this._listeners = new Map();
      this.onload = null;
      this.onerror = null;
      const self = this;
      this.classList = {
        add(...cls) {
          const cur = new Set(self.className.split(/\s+/).filter(Boolean));
          for (const c of cls) cur.add(c);
          self.className = [...cur].join(" ");
        },
        remove(...cls) {
          const cur = new Set(self.className.split(/\s+/).filter(Boolean));
          for (const c of cls) cur.delete(c);
          self.className = [...cur].join(" ");
        },
        toggle(c, force) {
          const cur = new Set(self.className.split(/\s+/).filter(Boolean));
          const on = force === undefined ? !cur.has(c) : Boolean(force);
          if (on) cur.add(c);
          else cur.delete(c);
          self.className = [...cur].join(" ");
        },
        contains(c) {
          return self.className.split(/\s+/).filter(Boolean).includes(c);
        },
      };
    }
    set id(v) { this.setAttribute("id", v); }
    get id() { return this.getAttribute("id") || ""; }
    setAttribute(k, v) {
      const sv = String(v);
      this.attributes.set(k, sv);
      if (k === "class") this.className = sv;
      if (k === "value" && !this._valueTouched) this.value = sv;
    }
    getAttribute(k) {
      if (k === "class") return this.className || null;
      return this.attributes.has(k) ? this.attributes.get(k) : null;
    }
    removeAttribute(k) { this.attributes.delete(k); }
    appendChild(child) {
      if (child.parentNode && child.parentNode.removeChild) {
        child.parentNode.removeChild(child);
      }
      child.parentNode = this;
      this.children.push(child);
      if (child.tagName === "SCRIPT" && typeof doc._onScriptAppended === "function") {
        doc._onScriptAppended(child);
      }
      return child;
    }
    insertBefore(child, ref) {
      if (child.parentNode && child.parentNode.removeChild) child.parentNode.removeChild(child);
      child.parentNode = this;
      const idx = ref ? this.children.indexOf(ref) : -1;
      if (idx < 0) this.children.push(child);
      else this.children.splice(idx, 0, child);
      return child;
    }
    removeChild(child) {
      const idx = this.children.indexOf(child);
      if (idx >= 0) {
        this.children.splice(idx, 1);
        child.parentNode = null;
      }
      return child;
    }
    get firstChild() { return this.children[0] || null; }
    set textContent(v) {
      this.children = [];
      this._text = String(v ?? "");
    }
    get textContent() {
      if (!this.children.length) return this._text;
      return this.children.map((c) => c.textContent).join("");
    }
    focus() { doc.activeElement = this; }
    matches(selectorGroup) {
      return String(selectorGroup)
        .split(",")
        .some((part) => matchSimpleSelector(this, part));
    }
    closest(selectorGroup) {
      let cur = this;
      while (cur) {
        if (cur.matches && cur.matches(selectorGroup)) return cur;
        cur = cur.parentNode;
      }
      return null;
    }
    addEventListener(type, fn) {
      if (!this._listeners.has(type)) this._listeners.set(type, []);
      this._listeners.get(type).push(fn);
    }
    dispatchEvent(ev) {
      ev.target = ev.target || this;
      let defaultPrevented = false;
      ev.preventDefault = () => { defaultPrevented = true; };
      for (const fn of this._listeners.get(ev.type) || []) {
        fn(ev);
      }
      if (this.parentNode && this.parentNode.dispatchEvent && ev.bubbles !== false) {
        this.parentNode.dispatchEvent(ev);
      }
      return !defaultPrevented;
    }
    walk(out = []) {
      out.push(this);
      for (const c of this.children) {
        if (c.walk) c.walk(out);
      }
      return out;
    }
    querySelectorAll(selectorGroup) {
      return this.walk().filter((n) => n !== this && n.matches && n.matches(selectorGroup));
    }
    querySelector(selectorGroup) {
      return this.querySelectorAll(selectorGroup)[0] || null;
    }
  }

  const parsedUrl = new URL(url);
  const doc = {
    documentElement: null,
    head: null,
    body: null,
    activeElement: null,
    _onScriptAppended: null,
    createElement(tag) { return new DomElement(doc, tag); },
    createTextNode(txt) { return { tagName: "#text", textContent: String(txt ?? ""), children: [] }; },
    getElementById(id) {
      return doc.documentElement.walk().find((n) => n.getAttribute && n.getAttribute("id") === id) || null;
    },
    querySelectorAll(sel) { return doc.documentElement.querySelectorAll(sel); },
    querySelector(sel) { return doc.documentElement.querySelector(sel); },
  };
  doc.documentElement = new DomElement(doc, "html");
  doc.head = new DomElement(doc, "head");
  doc.body = new DomElement(doc, "body");
  doc.body.setAttribute("data-repo", "runpapers/runpapers");
  if (sitekey) doc.body.setAttribute("data-turnstile-sitekey", sitekey);
  doc.documentElement.appendChild(doc.head);
  doc.documentElement.appendChild(doc.body);

  const winListeners = new Map();
  const win = {
    location: {
      protocol: parsedUrl.protocol,
      pathname: parsedUrl.pathname,
      search: parsedUrl.search,
      hash: hash || parsedUrl.hash || "",
    },
    turnstile: undefined,
    fetch: fetchImpl,
    addEventListener(type, fn) {
      if (!winListeners.has(type)) winListeners.set(type, []);
      winListeners.get(type).push(fn);
    },
    dispatchHashChange(nextHash) {
      win.location.hash = nextHash;
      for (const fn of winListeners.get("hashchange") || []) fn({});
    },
  };

  return { doc, win };
}

function buildRequestedRowFixture(doc, {
  doi = "10.1234/req.paper",
  title = "Requested marmoset atlas",
  status = "requested",
  statusLabel = "Requested",
  websiteVotes = 7,
  githubVotes = 5,
  issueUrl = "https://github.com/runpapers/runpapers/issues/77",
} = {}) {
  const row = doc.createElement("article");
  row.className = "paper-row paper-row-requested";
  row.setAttribute("data-doi", doi);
  row.setAttribute("data-status", status);

  const line = doc.createElement("div");
  line.className = "paper-req-line";

  const pill = doc.createElement("span");
  pill.className = "req-status";
  pill.setAttribute("data-vote-status-doi", doi);
  pill.setAttribute("data-status-kind", status);
  pill.setAttribute("data-status-label", statusLabel);
  pill.setAttribute("data-website-votes", String(websiteVotes));
  pill.setAttribute("data-github-votes", String(githubVotes));
  pill.setAttribute("title", FormsUI.formatVotesHover(websiteVotes, githubVotes));
  pill.textContent = FormsUI.formatStatusWithVotes(statusLabel, status, websiteVotes + githubVotes);
  line.appendChild(pill);

  let btn = null;
  if (status !== "not_possible" && status !== "available") {
    btn = doc.createElement("button");
    btn.className = "btn-vote";
    btn.setAttribute("type", "button");
    btn.setAttribute("data-vote-doi", doi);
    btn.setAttribute("data-website-votes", String(websiteVotes));
    btn.setAttribute("data-github-votes", String(githubVotes));
    btn.setAttribute("data-fallback-href", issueUrl);
    btn.setAttribute("aria-label", "Vote for " + title);
    btn.textContent = "Vote";
    line.appendChild(btn);
  }

  const ghLink = doc.createElement("a");
  ghLink.className = "vote-link";
  ghLink.setAttribute("href", issueUrl);
  ghLink.setAttribute("rel", "noopener");
  ghLink.textContent = status === "not_possible" ? "Details on GitHub" : "Vote on GitHub";
  line.appendChild(ghLink);

  const fb = doc.createElement("span");
  fb.className = "vote-feedback";
  fb.setAttribute("role", "status");
  fb.setAttribute("aria-live", "polite");
  line.appendChild(fb);

  row.appendChild(line);
  doc.body.appendChild(row);
  return { row, pill, btn, fb };
}

function buildRequestFormFixture(doc, initialQuery = "") {
  const form = doc.createElement("form");
  form.className = "rp-intake-form";
  form.setAttribute("data-rp-form", "request");
  form.setAttribute("data-repo", "runpapers/runpapers");
  form.setAttribute("data-fallback-href", "https://github.com/runpapers/runpapers/issues/new?template=request-paper.yml");

  const qInput = doc.createElement("input");
  qInput.setAttribute("type", "text");
  qInput.setAttribute("name", "doi");
  qInput.value = initialQuery;
  form.appendChild(qInput);

  const whyInput = doc.createElement("textarea");
  whyInput.setAttribute("name", "why");
  form.appendChild(whyInput);

  const slot = doc.createElement("div");
  slot.className = "turnstile-slot";
  slot.setAttribute("data-turnstile-slot", "");
  form.appendChild(slot);

  const submitBtn = doc.createElement("button");
  submitBtn.className = "btn-primary form-submit";
  submitBtn.setAttribute("type", "submit");
  submitBtn.textContent = "Request paper";
  form.appendChild(submitBtn);

  const statusEl = doc.createElement("div");
  statusEl.className = "form-status";
  statusEl.setAttribute("role", "status");
  statusEl.setAttribute("aria-live", "polite");
  form.appendChild(statusEl);

  doc.body.appendChild(form);
  return { form, qInput, whyInput, slot, submitBtn, statusEl };
}

function buildCommentFormFixture(doc, doi = "10.1016/j.cell.2026.10.012") {
  const section = doc.createElement("section");
  section.id = "report-problem";
  section.className = "intake-box";

  const form = doc.createElement("form");
  form.className = "rp-intake-form";
  form.setAttribute("data-rp-form", "comment");
  form.setAttribute("data-doi", doi);
  form.setAttribute("data-repo", "runpapers/runpapers");
  form.setAttribute(
    "data-fallback-href",
    "https://github.com/runpapers/runpapers/issues/new?template=pack-problem.yml&doi=" + encodeURIComponent(doi),
  );

  const pillComment = doc.createElement("label");
  pillComment.className = "kind-pill on";
  const radioComment = doc.createElement("input");
  radioComment.setAttribute("type", "radio");
  radioComment.setAttribute("name", "kind");
  radioComment.value = "comment";
  radioComment.checked = true;
  pillComment.appendChild(radioComment);
  form.appendChild(pillComment);

  const pillProblem = doc.createElement("label");
  pillProblem.className = "kind-pill";
  const radioProblem = doc.createElement("input");
  radioProblem.setAttribute("type", "radio");
  radioProblem.setAttribute("name", "kind");
  radioProblem.value = "problem";
  radioProblem.checked = false;
  pillProblem.appendChild(radioProblem);
  form.appendChild(pillProblem);

  const nameInput = doc.createElement("input");
  nameInput.setAttribute("type", "text");
  nameInput.setAttribute("name", "name");
  nameInput.setAttribute("maxlength", "80");
  form.appendChild(nameInput);

  const bodyInput = doc.createElement("textarea");
  bodyInput.setAttribute("name", "body");
  bodyInput.setAttribute("maxlength", "2000");
  form.appendChild(bodyInput);

  const slot = doc.createElement("div");
  slot.className = "turnstile-slot";
  slot.setAttribute("data-turnstile-slot", "");
  form.appendChild(slot);

  const submitBtn = doc.createElement("button");
  submitBtn.className = "btn-primary form-submit";
  submitBtn.setAttribute("type", "submit");
  submitBtn.textContent = "Post comment";
  form.appendChild(submitBtn);

  const statusEl = doc.createElement("div");
  statusEl.className = "form-status";
  statusEl.setAttribute("role", "status");
  statusEl.setAttribute("aria-live", "polite");
  form.appendChild(statusEl);

  section.appendChild(form);
  doc.body.appendChild(section);

  const bottomReportLink = doc.createElement("a");
  bottomReportLink.setAttribute("href", "#report-problem");
  bottomReportLink.setAttribute("data-select-kind", "problem");
  bottomReportLink.textContent = "Report a problem";
  doc.body.appendChild(bottomReportLink);

  return {
    section, form, pillComment, pillProblem, radioComment, radioProblem,
    nameInput, bodyInput, slot, submitBtn, statusEl, bottomReportLink,
  };
}

function flushMicrotasks() {
  return new Promise((resolve) => setTimeout(resolve, 15));
}

test("1. Passive load injects zero external scripts or Turnstile tags and built HTML contains zero email fields", async () => {
  const forbidden = /\b(lite|full|tier|tiers|tiered|stage|badges|badge)\b/i;
  assert.equal(forbidden.test(formsJsRaw), false, "forbidden token in forms.js");

  for (const [label, html] of [
    ["requests/index.html", requestsHtmlRaw],
    ["papers/index.html", papersHtmlRaw],
    ["papers/<slug>/index.html", paperDetailHtmlRaw],
  ]) {
    assert.equal(/<script[^>]+src=["']https?:/i.test(html), false, `external script in ${label}`);
    assert.equal(/challenges\.cloudflare\.com/i.test(html), false, `Turnstile URL in static ${label}`);
    assert.equal(/type=["']email["']/i.test(html), false, `email input in ${label}`);
    assert.equal(/name=["']email["']/i.test(html), false, `email field name in ${label}`);
    assert.ok(html.includes("forms.js"), `forms.js script missing in ${label}`);
  }
  assert.ok(paperDetailHtmlRaw.includes("No account or email needed. Please don't include email addresses."));
  assert.ok(requestsHtmlRaw.includes("No account or email needed. Please don't include email addresses."));

  // Passive load on a paper page: zero script injections and zero network calls of any kind.
  const paperFetches = [];
  const { doc: paperDoc, win: paperWin } = createDomEnv({
    url: "https://runpapers.com/papers/10-1016-j-cell-2026-10-012/",
    fetchImpl: async (u) => {
      paperFetches.push(u);
      return { ok: true, status: 200, async json() { return {}; } };
    },
  });
  buildCommentFormFixture(paperDoc);
  FormsUI.initFormsPage(paperDoc, paperWin);
  await flushMicrotasks();
  assert.equal(paperDoc.querySelectorAll("script").length, 0);
  assert.deepEqual(paperFetches, []);

  // Passive load on /requests/: live-refreshes same-origin /_rp/api/public-counts, zero external calls, zero script tags.
  const reqFetches = [];
  const { doc: reqDoc, win: reqWin } = createDomEnv({
    url: "https://runpapers.com/requests/",
    sitekey: "",
    fetchImpl: async (u) => {
      reqFetches.push(u);
      return {
        ok: true,
        status: 200,
        async json() {
          return {
            turnstile_sitekey: "0x4AAA_live_key",
            votes: { "10.1234/req.paper": 10 },
            approved_comments: {},
          };
        },
      };
    },
  });
  const { pill } = buildRequestedRowFixture(reqDoc, { websiteVotes: 7, githubVotes: 5 });
  const ctrl = FormsUI.initFormsPage(reqDoc, reqWin);
  await flushMicrotasks();
  assert.equal(reqDoc.querySelectorAll("script").length, 0, "passive load must never inject Turnstile <script>");
  assert.deepEqual(reqFetches, ["/_rp/api/public-counts"]);
  assert.equal(ctrl.getSitekey(), "0x4AAA_live_key");
  assert.equal(pill.textContent, "15 votes");
  assert.equal(pill.getAttribute("title"), "10 on runpapers.com, 5 on GitHub");
});

test("2. Vote click lazy-loads Turnstile, submits POST /_rp/api/vote, and updates combined count + Voted today", async () => {
  const calls = [];
  const { doc, win } = createDomEnv({
    url: "https://runpapers.com/requests/",
    sitekey: "",
    fetchImpl: async (u, init) => {
      calls.push({ url: u, method: (init && init.method) || "GET", body: init && init.body ? JSON.parse(init.body) : null });
      if (u === "/_rp/api/public-counts") {
        return {
          ok: true,
          status: 200,
          async json() { return { turnstile_sitekey: "0x4AAA_vote_key", votes: {} }; },
        };
      }
      if (u === "/_rp/api/vote") {
        const d = JSON.parse(init.body).doi;
        if (d === "10.1234/already.voted") {
          return {
            ok: true,
            status: 200,
            async json() { return { ok: true, doi: d, counted: false, already_voted: true, website_votes: 4 }; },
          };
        }
        return {
          ok: true,
          status: 200,
          async json() { return { ok: true, doi: d, counted: true, already_voted: false, website_votes: 8 }; },
        };
      }
      throw new Error("unexpected fetch " + u);
    },
  });

  doc._onScriptAppended = (scriptEl) => {
    setTimeout(() => {
      win.turnstile = {
        render(_container, opts) {
          setTimeout(() => opts.callback("ts-vote-token-123"), 1);
          return "wid-1";
        },
        remove() {},
      };
      if (scriptEl.onload) scriptEl.onload();
    }, 1);
  };

  const row1 = buildRequestedRowFixture(doc, { doi: "10.1234/req.paper", websiteVotes: 7, githubVotes: 5 });
  const row2 = buildRequestedRowFixture(doc, { doi: "10.1234/already.voted", websiteVotes: 4, githubVotes: 2 });
  const ctrl = FormsUI.initFormsPage(doc, win, { skipAutoPublicCounts: true });

  // Before click: zero Turnstile script tags.
  assert.equal(doc.querySelectorAll("script").length, 0);

  await ctrl.handleVoteClick(row1.btn);
  assert.equal(doc.querySelectorAll("script").length, 1);
  assert.equal(doc.querySelector("script").getAttribute("src"), FormsUI.TURNSTILE_SRC);

  const voteCall = calls.find((c) => c.url === "/_rp/api/vote");
  assert.deepEqual(voteCall.body, { doi: "10.1234/req.paper", turnstile_token: "ts-vote-token-123" });
  assert.equal(row1.pill.textContent, "13 votes");
  assert.equal(row1.pill.getAttribute("title"), "8 on runpapers.com, 5 on GitHub");
  assert.equal(row1.btn.disabled, true);
  assert.equal(row1.btn.textContent, "Voted today");
  assert.equal(row1.btn.classList.contains("voted"), true);
  assert.equal(row1.fb.textContent, "Vote counted — thank you.");

  // Second row where visitor already voted earlier today: marks Voted today without error.
  await ctrl.handleVoteClick(row2.btn);
  assert.equal(row2.pill.textContent, "6 votes");
  assert.equal(row2.btn.disabled, true);
  assert.equal(row2.btn.textContent, "Voted today");
  assert.equal(row2.fb.textContent, "Already counted today.");
});

test("3. Request submit handles created, voted_existing, already_available, 422 unresolvable, and /papers/ zero-results prefill", async () => {
  let nextResponse = null;
  const posted = [];
  const { doc, win } = createDomEnv({
    url: "https://runpapers.com/requests/",
    sitekey: "0x4AAA_req_key",
    fetchImpl: async (u, init) => {
      posted.push({ url: u, body: init && init.body ? JSON.parse(init.body) : null });
      return nextResponse;
    },
  });

  doc._onScriptAppended = (scriptEl) => {
    win.turnstile = {
      render(_el, opts) {
        opts.callback("ts-req-tok");
        return "wid-req";
      },
      remove() {},
    };
    if (scriptEl.onload) scriptEl.onload();
  };

  const existingRow = buildRequestedRowFixture(doc, {
    doi: "10.1038/s41586-026-00001-1",
    websiteVotes: 2,
    githubVotes: 3,
  });
  const fx = buildRequestFormFixture(doc);
  const ctrl = FormsUI.initFormsPage(doc, win, { skipAutoPublicCounts: true });

  // Focus preloads Turnstile lazily on first interaction.
  fx.qInput.dispatchEvent({ type: "focusin" });
  await flushMicrotasks();
  assert.equal(doc.querySelectorAll("script").length, 1);

  // (a) mode: "created"
  fx.qInput.value = "10.1016/j.neuron.2026.05.009";
  fx.whyInput.value = "Figure 3 donor-level patch-seq comparison";
  nextResponse = {
    ok: true,
    status: 200,
    async json() {
      return {
        ok: true,
        mode: "created",
        status: "pending_issue",
        doi: "10.1016/j.neuron.2026.05.009",
        title: "Human striatal interneuron diversity",
        website_votes: 1,
      };
    },
  };
  await ctrl.handleRequestSubmit(fx.form);
  assert.deepEqual(posted.at(-1).body, {
    query: "10.1016/j.neuron.2026.05.009",
    why: "Figure 3 donor-level patch-seq comparison",
    turnstile_token: "ts-req-tok",
  });
  assert.ok(fx.statusEl.textContent.includes("Human striatal interneuron diversity"));
  assert.ok(fx.statusEl.textContent.includes("10.1016/j.neuron.2026.05.009"));
  assert.equal(fx.qInput.value, "");
  assert.equal(fx.whyInput.value, "");

  // (b) mode: "voted_existing" updates row count and shows GitHub follow link
  fx.qInput.value = "10.1038/s41586-026-00001-1";
  nextResponse = {
    ok: true,
    status: 200,
    async json() {
      return {
        ok: true,
        mode: "voted_existing",
        doi: "10.1038/s41586-026-00001-1",
        title: "Existing requested study",
        github_issue_url: "https://github.com/runpapers/runpapers/issues/77",
        counted: true,
        already_voted: false,
        website_votes: 3,
      };
    },
  };
  await ctrl.handleRequestSubmit(fx.form);
  assert.ok(fx.statusEl.textContent.includes("already requested — we added your vote"));
  assert.equal(fx.statusEl.querySelector("a").getAttribute("href"), "https://github.com/runpapers/runpapers/issues/77");
  assert.equal(existingRow.pill.textContent, "6 votes");
  assert.equal(existingRow.pill.getAttribute("title"), "3 on runpapers.com, 3 on GitHub");

  // (c) mode: "already_available" links directly to /papers/<slug>/
  fx.qInput.value = "43020019";
  nextResponse = {
    ok: true,
    status: 200,
    async json() {
      return {
        ok: true,
        mode: "already_available",
        doi: "10.1016/j.cell.2026.10.012",
        title: "Cross-species multiomic atlas of the primate basal ganglia",
        url: "/papers/10-1016-j-cell-2026-10-012/",
      };
    },
  };
  await ctrl.handleRequestSubmit(fx.form);
  assert.ok(fx.statusEl.textContent.includes("already available on RunPapers"));
  assert.equal(fx.statusEl.querySelector("a").getAttribute("href"), "/papers/10-1016-j-cell-2026-10-012/");

  // (d) HTTP 422 unresolvable query preserves user input and displays plain explanation
  fx.qInput.value = "Nonexistent unpublished manuscript 2099";
  nextResponse = {
    ok: false,
    status: 422,
    async json() {
      return {
        ok: false,
        error: "Could not find a published paper matching that DOI, PMID, or title. Please check for typos or paste the paper's DOI.",
      };
    },
  };
  await ctrl.handleRequestSubmit(fx.form);
  assert.ok(fx.statusEl.textContent.includes("Could not find a published paper matching that DOI, PMID, or title"));
  assert.equal(fx.qInput.value, "Nonexistent unpublished manuscript 2099");

  // (e) /papers/ zero-results state pre-fills the Request form with the search query
  const container = doc.createElement("section");
  doc.body.appendChild(container);
  const vocIdx = SearchUI.buildVocabIndex(searchData.vocab);
  SearchUI.renderResults(
    doc,
    container,
    null,
    null,
    searchData,
    { query: "10.1038/s41586-026-55555-9" },
    vocIdx,
    "runpapers/runpapers",
  );
  const zeroForm = container.querySelector('form[data-rp-form="request"]');
  assert.ok(zeroForm);
  const zeroQueryInput = zeroForm.querySelector('input[name="doi"]');
  assert.equal(zeroQueryInput.value, "10.1038/s41586-026-55555-9");
});

test("4. Comment and #report-problem pre-selection submit POST /_rp/api/comment with calm confirmations", async () => {
  const commentsPosted = [];
  const { doc, win } = createDomEnv({
    url: "https://runpapers.com/papers/10-1016-j-cell-2026-10-012/",
    hash: "",
    sitekey: "0x4AAA_comment_key",
    fetchImpl: async (u, init) => {
      const payload = JSON.parse(init.body);
      commentsPosted.push({ url: u, payload });
      return {
        ok: true,
        status: 200,
        async json() { return { ok: true, id: "c1234567", doi: payload.doi, kind: payload.kind, status: "pending" }; },
      };
    },
  });

  doc._onScriptAppended = (scriptEl) => {
    win.turnstile = {
      render(_el, opts) { opts.callback("ts-comment-tok"); return "wid-cm"; },
      remove() {},
    };
    if (scriptEl.onload) scriptEl.onload();
  };

  const fx = buildCommentFormFixture(doc, "10.1016/j.cell.2026.10.012");
  const ctrl = FormsUI.initFormsPage(doc, win);

  // Zero email inputs anywhere in the comment/problem form.
  const allInputs = fx.form.walk().filter((n) => n.tagName === "INPUT");
  assert.equal(allInputs.some((n) => n.getAttribute("type") === "email" || n.getAttribute("name") === "email"), false);

  // Default mode is "comment".
  assert.equal(fx.radioComment.checked, true);
  assert.equal(fx.radioProblem.checked, false);
  fx.nameInput.value = "Dr. Mei Lin";
  fx.bodyInput.value = "Reproduced Figure 1B cleanly on 12 human donors.";
  await ctrl.handleCommentSubmit(fx.form);

  assert.deepEqual(commentsPosted[0], {
    url: "/_rp/api/comment",
    payload: {
      doi: "10.1016/j.cell.2026.10.012",
      kind: "comment",
      name: "Dr. Mei Lin",
      body: "Reproduced Figure 1B cleanly on 12 human donors.",
      turnstile_token: "ts-comment-tok",
    },
  });
  assert.equal(fx.statusEl.textContent, "Thank you — your comment is posted below.");
  assert.equal(fx.bodyInput.value, "");

  // Navigating to #report-problem (or arriving with #report-problem on load) pre-selects "problem".
  const { doc: hashDoc, win: hashWin } = createDomEnv({
    url: "https://runpapers.com/papers/10-1016-j-cell-2026-10-012/",
    hash: "#report-problem",
    sitekey: "0x4AAA_comment_key",
    fetchImpl: win.fetch,
  });
  hashDoc._onScriptAppended = (scriptEl) => {
    hashWin.turnstile = {
      render(_el, opts) { opts.callback("ts-problem-tok"); return "wid-pr"; },
      remove() {},
    };
    if (scriptEl.onload) scriptEl.onload();
  };
  const hashFx = buildCommentFormFixture(hashDoc, "10.1016/j.cell.2026-10-012");
  const hashCtrl = FormsUI.initFormsPage(hashDoc, hashWin);
  assert.equal(hashFx.radioProblem.checked, true);
  assert.equal(hashFx.radioComment.checked, false);
  assert.equal(hashFx.submitBtn.textContent, "Send problem report");

  hashFx.bodyInput.value = "Checksum mismatch on archive mirror.";
  await hashCtrl.handleCommentSubmit(hashFx.form);
  assert.equal(commentsPosted[1].payload.kind, "problem");
  assert.equal(hashFx.statusEl.textContent, "Thank you — our maintainers check every problem report.");
});

test("5. Turnstile script onerror, render error, or empty sitekey displays exact fallback message with GitHub link and zero uncaught errors", async () => {
  const unhandled = [];
  const onRej = (reason) => unhandled.push(reason);
  process.on("unhandledRejection", onRej);

  try {
    // (a) Script onerror on Vote button click
    const { doc: d1, win: w1 } = createDomEnv({
      url: "https://runpapers.com/requests/",
      sitekey: "0x4AAA_down",
      fetchImpl: async () => ({ ok: true, status: 200, async json() { return {}; } }),
    });
    d1._onScriptAppended = (scriptEl) => {
      setTimeout(() => {
        if (scriptEl.onerror) scriptEl.onerror(new Error("ERR_BLOCKED_BY_CLIENT"));
      }, 1);
    };
    const voteRow = buildRequestedRowFixture(d1, {
      doi: "10.1234/ts.down",
      issueUrl: "https://github.com/runpapers/runpapers/issues/88",
    });
    const c1 = FormsUI.initFormsPage(d1, w1, { skipAutoPublicCounts: true });
    await c1.handleVoteClick(voteRow.btn);

    assert.equal(voteRow.btn.disabled, false);
    assert.equal(voteRow.btn.textContent, "Vote");
    assert.equal(
      voteRow.fb.textContent,
      "Verification is unavailable right now — please try again later, or use GitHub.",
    );
    const voteGhLink = voteRow.fb.querySelector("a");
    assert.ok(voteGhLink);
    assert.equal(voteGhLink.getAttribute("href"), "https://github.com/runpapers/runpapers/issues/88");
    assert.equal(voteGhLink.getAttribute("rel"), "noopener");

    // (b) Turnstile render error-callback on Request form submit
    const { doc: d2, win: w2 } = createDomEnv({
      url: "https://runpapers.com/requests/",
      sitekey: "0x4AAA_err",
      fetchImpl: async () => ({ ok: true, status: 200, async json() { return {}; } }),
    });
    d2._onScriptAppended = (scriptEl) => {
      w2.turnstile = {
        render(_el, opts) {
          opts["error-callback"]();
          return "wid-err";
        },
        remove() {},
      };
      if (scriptEl.onload) scriptEl.onload();
    };
    const reqFx = buildRequestFormFixture(d2, "10.1038/s41586-026-12345-6");
    const c2 = FormsUI.initFormsPage(d2, w2, { skipAutoPublicCounts: true });
    await c2.handleRequestSubmit(reqFx.form);

    assert.equal(reqFx.submitBtn.disabled, false);
    assert.equal(
      reqFx.statusEl.textContent,
      "Verification is unavailable right now — please try again later, or use GitHub.",
    );
    const reqGhLink = reqFx.statusEl.querySelector("a");
    assert.ok(reqGhLink.getAttribute("href").includes("doi=10.1038%2Fs41586-026-12345-6"));

    // (c) Missing/empty turnstile_sitekey on Comment/Problem form submit
    const { doc: d3, win: w3 } = createDomEnv({
      url: "https://runpapers.com/papers/10-1016-j-cell-2026-10-012/",
      sitekey: "",
      fetchImpl: async () => ({ ok: true, status: 200, async json() { return { turnstile_sitekey: "", votes: {} }; } }),
    });
    const cmFx = buildCommentFormFixture(d3, "10.1016/j.cell.2026.10.012");
    cmFx.bodyInput.value = "Helpful instructions on donor aggregation.";
    const c3 = FormsUI.initFormsPage(d3, w3);
    await c3.handleCommentSubmit(cmFx.form);

    assert.equal(
      cmFx.statusEl.textContent,
      "Verification is unavailable right now — please try again later, or use GitHub.",
    );
    assert.ok(cmFx.statusEl.querySelector("a").getAttribute("href").includes("template=pack-problem.yml"));

    await flushMicrotasks();
    assert.deepEqual(unhandled, []);
  } finally {
    process.off("unhandledRejection", onRej);
  }
});

test("6. 'Or request on GitHub' carries the typed DOI or PMID into the issue title and form", async () => {
  const { doc, win } = createDomEnv({ url: "https://runpapers.com/requests/", sitekey: "0x4AAA_req_key", fetchImpl: async () => null });
  const fx = buildRequestFormFixture(doc);
  const link = doc.createElement("a");
  link.setAttribute("data-gh-request", "");
  link.setAttribute("href", "https://github.com/runpapers/runpapers/issues/new?template=request-paper.yml&title=Paper+request%3A");
  fx.form.appendChild(link);
  FormsUI.initFormsPage(doc, win, { skipAutoPublicCounts: true });
  fx.qInput.value = "https://doi.org/10.1038/S41586-025-09997-7";
  fx.qInput.dispatchEvent({ type: "input" });
  const u = new URL(link.getAttribute("href"));
  assert.equal(u.searchParams.get("title"), "Paper request: 10.1038/s41586-025-09997-7");
  assert.equal(u.searchParams.get("doi"), "10.1038/s41586-025-09997-7");
  assert.equal(u.searchParams.get("template"), "request-paper.yml");
  fx.qInput.value = "41565813";
  fx.whyInput.value = "Figure 2 networks";
  fx.whyInput.dispatchEvent({ type: "input" });
  const u2 = new URL(link.getAttribute("href"));
  assert.equal(u2.searchParams.get("title"), "Paper request: 41565813");
  assert.equal(u2.searchParams.get("why"), "Figure 2 networks");
});

test("7. New website requests and comments show the moment they are made, without a site build", async () => {
  const doiNew = "10.1038/s41586-026-09999-1";
  const doiPaper = "10.1016/j.cell.2026.10.012";
  const payload = {
    turnstile_sitekey: "0x4AAA_live",
    votes: { [doiNew]: 1 },
    requests: [
      { doi: doiNew, pmid: "39990001", title: "Conserved interneuron programs", first_author: "Mei Lin", journal: "Nature", year: 2026, website_votes: 1, github_issue_url: null },
      { doi: "10.1234/already.listed", title: "Already listed", website_votes: 3 },
      { doi: "10.1234/no-title", title: "", website_votes: 9 },
    ],
    approved_comments: {
      [doiPaper]: [
        { id: "a1b2c3d4e5f60718", name: "Dr. Rivera", created_date: "2026-11-30", body: "Worked on my laptop <b>fine</b>." },
        { id: "a1b2c3d4e5f60718", name: "dup", created_date: "2026-11-30", body: "same id again" },
      ],
      "10.9999/other": [{ id: "ffffffffffffffff", created_date: "2026-11-30", body: "other paper" }],
    },
  };
  const { doc, win } = createDomEnv({
    url: "https://runpapers.com/requests/",
    sitekey: "",
    fetchImpl: async () => ({ ok: true, status: 200, async json() { return payload; } }),
  });
  const list = doc.createElement("div");
  list.className = "req-list";
  doc.body.appendChild(list);
  const high = buildRequestedRowFixture(doc, { doi: "10.1234/already.listed", websiteVotes: 7, githubVotes: 5 });
  const low = buildRequestedRowFixture(doc, { doi: "10.1234/zero", websiteVotes: 0, githubVotes: 0 });
  list.appendChild(high.row || high);
  list.appendChild(low.row || low);
  const sec = doc.createElement("section");
  sec.setAttribute("data-comments-doi", doiPaper);
  sec.setAttribute("hidden", "");
  const clist = doc.createElement("div");
  clist.className = "comment-list";
  sec.appendChild(clist);
  doc.body.appendChild(sec);

  const ctrl = FormsUI.initFormsPage(doc, win, { skipAutoPublicCounts: true });
  await ctrl.fetchPublicCounts();

  const rows = list.children;
  assert.deepEqual(rows.map((r) => r.getAttribute("data-doi")), ["10.1234/already.listed", doiNew, "10.1234/zero"]);
  const added = rows[1];
  assert.equal(added.querySelector(".paper-title").textContent, "Conserved interneuron programs");
  assert.equal(added.querySelector(".paper-cite").textContent, "Mei Lin et al., Nature 2026 · DOI · PubMed");
  assert.equal(added.querySelector("[data-vote-status-doi]").textContent, "1 vote");
  assert.ok(added.querySelector(".btn-vote"));

  const cards = clist.children;
  assert.equal(cards.length, 1);
  assert.equal(cards[0].getAttribute("data-comment-id"), "a1b2c3d4e5f60718");
  assert.equal(cards[0].querySelector(".comment-body").textContent, "Worked on my laptop <b>fine</b>.");
  assert.equal(sec.getAttribute("hidden"), null);
});

test("8. Thumbs up / down on a pack: counts update, a thumbs down opens the problem box, live counts apply", async () => {
  const doi = "10.1016/j.cell.2026.10.012";
  const calls = [];
  const { doc, win } = createDomEnv({
    url: "https://runpapers.com/papers/10-1016-j-cell-2026-10-012/",
    sitekey: "0x4AAA_fb_key",
    fetchImpl: async (u, init) => {
      calls.push({ url: u, body: init && init.body ? JSON.parse(init.body) : null });
      if (u === "/_rp/api/public-counts") {
        return { ok: true, status: 200, async json() { return { feedback: { [doi]: { up: 5, down: 1 } } }; } };
      }
      const b = JSON.parse(init.body);
      return { ok: true, status: 200, async json() {
        return b.value === "up" ? { ok: true, doi, value: "up", counted: true, up: 6, down: 1 }
                                : { ok: true, doi, value: "down", counted: true, up: 6, down: 2 };
      } };
    },
  });
  doc._onScriptAppended = (scriptEl) => {
    win.turnstile = { render(_c, opts) { opts.callback("ts-fb-token"); return "w"; }, remove() {} };
    if (scriptEl.onload) scriptEl.onload();
  };
  const sec = doc.createElement("section");
  sec.className = "pack-feedback";
  sec.setAttribute("data-feedback-doi", doi);
  const mkBtn = (value) => {
    const b = doc.createElement("button");
    b.className = "btn-fb";
    b.setAttribute("data-feedback-value", value);
    const n = doc.createElement("span");
    n.setAttribute("data-fb-count", value);
    n.textContent = "0";
    b.appendChild(n);
    sec.appendChild(b);
    return [b, n];
  };
  const [upBtn, upN] = mkBtn("up");
  const [downBtn, downN] = mkBtn("down");
  const status = doc.createElement("span");
  status.className = "fb-status";
  sec.appendChild(status);
  const slot = doc.createElement("div");
  slot.setAttribute("data-turnstile-slot", "");
  sec.appendChild(slot);
  doc.body.appendChild(sec);
  const cf = buildCommentFormFixture(doc, doi);

  const ctrl = FormsUI.initFormsPage(doc, win, { skipAutoPublicCounts: true });
  await ctrl.fetchPublicCounts();
  assert.deepEqual([upN.textContent, downN.textContent], ["5", "1"]);

  await ctrl.handleFeedbackClick(upBtn);
  assert.deepEqual(calls.find((c) => c.url === "/_rp/api/feedback").body, { doi, value: "up", turnstile_token: "ts-fb-token" });
  assert.deepEqual([upN.textContent, downN.textContent], ["6", "1"]);
  assert.equal(upBtn.getAttribute("aria-pressed"), "true");
  assert.equal(status.textContent, "Thank you.");
  assert.equal(upBtn.disabled, true);

  // A second page view the same day: thumbs down opens "Something is wrong" in the comment form.
  upBtn.disabled = false; downBtn.disabled = false;
  await ctrl.handleFeedbackClick(downBtn);
  assert.equal(downN.textContent, "2");
  assert.equal(status.textContent, "Thank you — please tell us below what went wrong.");
  const checked = cf.form.querySelectorAll('input[type="radio"][name="kind"]').find((r) => r.checked);
  assert.equal(checked.value, "problem");
});
