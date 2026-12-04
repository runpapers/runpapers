// End-to-end tests for self-hosted /search.js, /papers/index.html, /papers/index.md, and /papers/search.json.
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

const { tmpRoot, cleanup: cleanupTmpRoot } = makeTestTmpDir("rp-search-ui-");
const siteDir = path.join(tmpRoot, "site");
const emptyL1Dir = path.join(tmpRoot, "empty-l1");

try {
  execFileSync(
    PYTHON,
    [
      "-c",
      "import sys; from pathlib import Path; from runpapers import registry, site; " +
        "site.build(registry.Registry(Path(sys.argv[1])), out=Path(sys.argv[2]), base_url='https://runpapers.com', include_unreleased=True, l1_dir=Path(sys.argv[3]))",
      ROOT,
      siteDir,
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

const SearchUI = require(path.join(siteDir, "search.js"));
const searchJsonRaw = fs.readFileSync(path.join(siteDir, "papers", "search.json"), "utf8");
const papersHtmlRaw = fs.readFileSync(path.join(siteDir, "papers", "index.html"), "utf8");
const papersMdRaw = fs.readFileSync(path.join(siteDir, "papers", "index.md"), "utf8");
const searchJsRaw = fs.readFileSync(path.join(siteDir, "search.js"), "utf8");
const searchData = JSON.parse(searchJsonRaw);

test.after(() => {
  cleanupTmpRoot();
});

// Minimal DOM harness sufficient to exercise renderResults() and initPapersPage() without external libraries.
function createMiniDom(initialSearch = "") {
  class MiniElement {
    constructor(doc, tagName) {
      this.ownerDocument = doc;
      this.tagName = String(tagName).toUpperCase();
      this.className = "";
      this.attributes = new Map();
      this.children = [];
      this.parentNode = null;
      this.hidden = false;
      this.checked = false;
      this.value = "";
      this._text = "";
      this._listeners = new Map();
      const self = this;
      this.classList = {
        add(...cls) {
          const cur = new Set(self.className.split(/\s+/).filter(Boolean));
          for (const c of cls) cur.add(c);
          self.className = [...cur].join(" ");
        },
        toggle(c, force) {
          const cur = new Set(self.className.split(/\s+/).filter(Boolean));
          const on = force === undefined ? !cur.has(c) : Boolean(force);
          if (on) cur.add(c); else cur.delete(c);
          self.className = [...cur].join(" ");
        },
        contains(c) {
          return self.className.split(/\s+/).includes(c);
        },
      };
    }
    set id(v) { this.setAttribute("id", v); }
    get id() { return this.getAttribute("id") || ""; }
    setAttribute(k, v) { this.attributes.set(k, String(v)); }
    getAttribute(k) { return this.attributes.has(k) ? this.attributes.get(k) : null; }
    appendChild(child) {
      child.parentNode = this;
      this.children.push(child);
      return child;
    }
    removeChild(child) {
      const i = this.children.indexOf(child);
      if (i >= 0) {
        this.children.splice(i, 1);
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
    closest(sel) {
      let cur = this;
      while (cur) {
        if (cur.matches && cur.matches(sel)) return cur;
        cur = cur.parentNode;
      }
      return null;
    }
    matches(sel) {
      if (sel.startsWith(".")) return this.classList.contains(sel.slice(1));
      if (sel === 'input[type="checkbox"][data-group]') {
        return this.tagName === "INPUT" && this.getAttribute("type") === "checkbox" && this.getAttribute("data-group") !== null;
      }
      const mCount = sel.match(/^\[data-count-for="([^"]+)"\]$/);
      if (mCount) return this.getAttribute("data-count-for") === mCount[1];
      const mBoxSlug = sel.match(/^input\[type="checkbox"\]\[data-group="([^"]+)"\]\[data-slug="([^"]+)"\]$/);
      if (mBoxSlug) {
        return this.tagName === "INPUT" && this.getAttribute("type") === "checkbox" &&
          this.getAttribute("data-group") === mBoxSlug[1] && this.getAttribute("data-slug") === mBoxSlug[2];
      }
      const mBoxChecked = sel.match(/^input\[type="checkbox"\]\[data-group="([^"]+)"\]:checked$/);
      if (mBoxChecked) {
        return this.tagName === "INPUT" && this.getAttribute("type") === "checkbox" &&
          this.getAttribute("data-group") === mBoxChecked[1] && this.checked;
      }
      const mBoxGroup = sel.match(/^input\[type="checkbox"\]\[data-group="([^"]+)"\]$/);
      if (mBoxGroup) {
        return this.tagName === "INPUT" && this.getAttribute("type") === "checkbox" &&
          this.getAttribute("data-group") === mBoxGroup[1];
      }
      return false;
    }
    addEventListener(type, fn) {
      if (!this._listeners.has(type)) this._listeners.set(type, []);
      this._listeners.get(type).push(fn);
    }
    dispatchEvent(ev) {
      ev.target = ev.target || this;
      for (const fn of this._listeners.get(ev.type) || []) fn(ev);
      if (this.parentNode && this.parentNode.dispatchEvent && ev.bubbles !== false) {
        this.parentNode.dispatchEvent(ev);
      }
    }
    walk(out = []) {
      out.push(this);
      for (const c of this.children) {
        if (c.walk) c.walk(out);
      }
      return out;
    }
    querySelectorAll(sel) {
      return this.walk().filter((n) => n !== this && n.matches && n.matches(sel));
    }
    querySelector(sel) {
      return this.querySelectorAll(sel)[0] || null;
    }
  }

  const doc = {
    documentElement: null,
    createElement(tag) { return new MiniElement(doc, tag); },
    createTextNode(txt) {
      return { tagName: "#text", textContent: String(txt ?? ""), children: [] };
    },
    getElementById(id) {
      return doc.documentElement.walk().find((n) => n.getAttribute && n.getAttribute("id") === id) || null;
    },
    querySelectorAll(sel) { return doc.documentElement.querySelectorAll(sel); },
    querySelector(sel) { return doc.documentElement.querySelector(sel); },
  };
  doc.documentElement = new MiniElement(doc, "html");
  const app = doc.createElement("div");
  app.id = "papers-app";
  app.setAttribute("data-repo", "runpapers/runpapers");
  doc.documentElement.appendChild(app);

  const form = doc.createElement("form");
  form.id = "papers-form";
  const qInput = doc.createElement("input");
  qInput.id = "papers-q";
  form.appendChild(qInput);
  const sortSelect = doc.createElement("select");
  sortSelect.id = "papers-sort";
  sortSelect.value = "most_used";
  form.appendChild(sortSelect);
  app.appendChild(form);

  const summaryEl = doc.createElement("span");
  summaryEl.id = "papers-summary";
  app.appendChild(summaryEl);

  const clearBtn = doc.createElement("button");
  clearBtn.id = "papers-clear";
  clearBtn.hidden = true;
  app.appendChild(clearBtn);

  const filters = doc.createElement("aside");
  for (const g of SearchUI.GROUPS) {
    for (const t of searchData.vocab[g]) {
      const lbl = doc.createElement("label");
      lbl.className = "filter-opt";
      const box = doc.createElement("input");
      box.setAttribute("type", "checkbox");
      box.setAttribute("data-group", g);
      box.setAttribute("data-slug", t.slug);
      lbl.appendChild(box);
      const cnt = doc.createElement("span");
      cnt.setAttribute("data-count-for", `${g}:${t.slug}`);
      cnt.textContent = "0";
      lbl.appendChild(cnt);
      filters.appendChild(lbl);
    }
  }
  app.appendChild(filters);

  const results = doc.createElement("section");
  results.id = "papers-results";
  app.appendChild(results);

  const inlineJson = doc.createElement("script");
  inlineJson.id = "rp-search-data";
  inlineJson.textContent = JSON.stringify(searchData);
  app.appendChild(inlineJson);

  const winListeners = new Map();
  const win = {
    location: { protocol: "file:", pathname: "/papers/", search: initialSearch, hash: "" },
    history: {
      replaceState(_st, _title, url) {
        const qIdx = url.indexOf("?");
        win.location.pathname = qIdx >= 0 ? url.slice(0, qIdx) : url;
        win.location.search = qIdx >= 0 ? url.slice(qIdx) : "";
      },
    },
    addEventListener(type, fn) {
      if (!winListeners.has(type)) winListeners.set(type, []);
      winListeners.get(type).push(fn);
    },
    dispatchPopState(newSearch) {
      win.location.search = newSearch;
      for (const fn of winListeners.get("popstate") || []) fn({});
    },
  };

  return { doc, win, app, qInput, sortSelect, summaryEl, clearBtn, results };
}

test("built /papers/ files contain zero tier, stage, or badge words and self-host all assets", () => {
  const forbidden = /\b(lite|full|tier|tiers|tiered|stage|badges|badge)\b/i;
  for (const [name, content] of [
    ["papers/search.json", searchJsonRaw],
    ["papers/index.html", papersHtmlRaw],
    ["papers/index.md", papersMdRaw],
    ["search.js", searchJsRaw],
  ]) {
    assert.equal(forbidden.test(content), false, `unexpected forbidden token in ${name}`);
  }
  // Server-rendered HTML has all five filter legends and available + requested rows without JS.
  for (const heading of ["Species", "Tissue/cell", "Data type", "Disease", "Collection"]) {
    assert.ok(papersHtmlRaw.includes(`<legend class="filter-legend">${heading}</legend>`), heading);
  }
  assert.ok(papersHtmlRaw.includes("Cross-species multiomic atlas of the primate basal ganglia"));
  assert.ok(papersHtmlRaw.includes("PMID"));
  assert.match(papersHtmlRaw, /<span class="panel-count"><b>\d+<\/b>figure panels<\/span>/);
  // Every tag on a row is a link to the list filtered by that tag.
  assert.match(papersHtmlRaw, /<a class="tag" href="\.\/\?species=human"/);
  assert.equal(SearchUI.formatPanelsSentence(["Figure 1B", "Figure 2F"]), "Reproduces Figure 1B and Figure 2F.");
});

test("searching marmoset, Callithrix, DOI, PMID, or SMYD2 finds 10.1016/j.cell.2026.10.012 without umbrella or mid-word leaks", () => {
  const targetDoi = "10.1016/j.cell.2026.10.012";
  for (const q of [
    "marmoset",
    "Callithrix",
    "Callithrix jacchus",
    targetDoi,
    "43020019",
    "PMID: 43020019",
    "10.64898/2025.12.15.694496",
    "SMYD2",
    "MERFISH",
  ]) {
    const res = SearchUI.filterSearchIndex(searchData, { query: q });
    assert.ok(res.entries.length >= 1, `expected match for ${q}`);
    assert.equal(res.entries[0].status, "available", `available pack must rank first for ${q}`);
    const firstNonAvail = res.entries.findIndex((e) => e.status !== "available");
    if (firstNonAvail !== -1) {
      assert.ok(
        res.entries.slice(firstNonAvail).every((e) => e.status !== "available"),
        `all available packs must precede non-available papers for ${q}`,
      );
    }
    assert.ok(
      res.entries.some((e) => e.doi === targetDoi && e.status === "available"),
      `expected ${targetDoi} in available results for ${q}`,
    );
  }
  // Unique identifier queries (including PMCID, PMC URLs, www.doi.org, bare doi.org, percent-encoded DOI, and trailing sentence punctuation) match only 10.1016/j.cell.2026.10.012.
  for (const exactQ of [
    targetDoi,
    `${targetDoi}.`,
    `https://www.doi.org/${targetDoi}`,
    `doi.org/${targetDoi}`,
    `doi ${targetDoi}`,
    "https://doi.org/10.1016%2Fj.cell.2026.10.012",
    "43020019",
    "PMID: 43020019",
    "https://www.ncbi.nlm.nih.gov/pubmed/43020019/",
    "PMC13786409",
    "PMCID: PMC13786409",
    "https://pmc.ncbi.nlm.nih.gov/articles/PMC13786409/",
    "10.64898/2025.12.15.694496",
  ]) {
    const res = SearchUI.filterSearchIndex(searchData, { query: exactQ });
    assert.deepEqual(res.entries.map((e) => e.doi), [targetDoi], `exact ID match for ${exactQ}`);
  }
  // Literal `%` queries ("50%", "10% striatal") and `/papers/?q=50%25` never throw URIError and render zero-results state cleanly.
  assert.deepEqual(SearchUI.filterSearchIndex(searchData, { query: "50%" }).entries, []);
  assert.deepEqual(SearchUI.filterSearchIndex(searchData, { query: "10% striatal" }).entries, []);
  const pctDom = createMiniDom("?q=50%25");
  const pctCtrl = SearchUI.initPapersPage(pctDom.doc, pctDom.win);
  assert.equal(pctCtrl.getState().query, "50%");
  assert.ok(pctDom.results.walk().some((n) => n.className === "zero-box"));
  // Gene query "SMYD2" returns 10.1016/j.cell.2026.10.012 and only available packs whose search_text contains "smyd2".
  const smyd2Entries = SearchUI.filterSearchIndex(searchData, { query: "SMYD2" }).entries;
  assert.ok(smyd2Entries.some((e) => e.doi === targetDoi && e.status === "available"));
  assert.ok(smyd2Entries.every((e) => e.status === "available" && e.search_text.includes("smyd2")));
  // `other_dois` on promoted packs match in browser `search.js` with exact parity to `search.py` and MCP `search_papers`.
  const otherDoiData = {
    vocab: searchData.vocab,
    entries: searchData.entries.map((e) =>
      e.doi === targetDoi ? { ...e, other_dois: ["10.1101/2025.01.01.555999"], search_text: e.search_text + " 10.1101/2025.01.01.555999" } : e
    ),
  };
  assert.deepEqual(
    SearchUI.filterSearchIndex(otherDoiData, { query: "https://doi.org/10.1101/2025.01.01.555999" }).entries.map((e) => e.doi),
    [targetDoi],
  );
  // "marmoset" and "Callithrix" never leak via "NHP" to Macaque-only papers (e.g. 10.1016/j.cell.2026.09.014).
  for (const q of ["marmoset", "Callithrix"]) {
    const dois = SearchUI.filterSearchIndex(searchData, { query: q }).entries.map((e) => e.doi);
    assert.equal(dois.includes("10.1016/j.cell.2026.09.014"), false);
    assert.equal(dois.includes("10.1016/j.cell.2026.10.028"), false);
  }
  // "rat" and "ALS" do not match mid-word substrings ("integrated", "individuals", "mammals").
  assert.deepEqual(SearchUI.filterSearchIndex(searchData, { query: "rat" }).entries, []);
  assert.deepEqual(SearchUI.filterSearchIndex(searchData, { query: "ALS" }).entries, []);
});

test("Species = Marmoset AND Data type = Patch-seq intersects groups, ORs within group, and counts match visible results", () => {
  const res = SearchUI.filterSearchIndex(searchData, {
    species: ["Marmoset"],
    data_type: ["Patch-seq"],
  });
  assert.ok(res.entries.length >= 1);
  for (const e of res.entries) {
    assert.ok(e.tag_slugs.species.includes("marmoset"), e.doi);
    assert.ok(e.tag_slugs.data_type.includes("patch-seq"), e.doi);
  }
  assert.equal(res.entries[0].doi, "10.1016/j.cell.2026.10.012");

  // Every single count next to every label equals the visible results carrying that label.
  for (const g of SearchUI.GROUPS) {
    for (const t of searchData.vocab[g]) {
      const want = res.entries.filter((e) => e.tag_slugs[g].includes(t.slug)).length;
      assert.equal(res.counts[g][t.slug], want, `${g}:${t.slug}`);
    }
  }
  assert.equal(res.counts.species["marmoset"], res.entries.length);
  assert.equal(res.counts.data_type["patch-seq"], res.entries.length);
  assert.equal(res.counts.species["squirrel-monkey"], 0);

  // Within-group OR: Marmoset OR Squirrel monkey with Patch-seq adds 10.1016/j.cell.2026.10.028.
  const resOr = SearchUI.filterSearchIndex(searchData, {
    species: ["marmoset", "squirrel-monkey"],
    data_type: ["patch-seq"],
  });
  const doisOr = resOr.entries.map((e) => e.doi);
  assert.ok(doisOr.includes("10.1016/j.cell.2026.10.012"));
  assert.ok(doisOr.includes("10.1016/j.cell.2026.10.028"));
});

test("requested papers with high votes always appear after available packs, with vote counts, sort modes, and XSS-safe zero-results prefill", () => {
  const repoAvail = searchData.entries.filter((e) => e.status === "available");
  assert.ok(repoAvail.length >= 1, "expected at least one available pack");
  const anchorDoi = "10.1016/j.cell.2026.10.012";
  const anchorTemplate = repoAvail.find((e) => e.doi === anchorDoi) || repoAvail[0];

  const customData = {
    vocab: searchData.vocab,
    entries: [
      ...repoAvail.map((e) => (
        e.doi === anchorTemplate.doi
          ? {
              ...e,
              published_at: "2026-11-30T12:00:00Z",
              usage: { human_views: 120, agent_views: 45, downloads: 12 },
            }
          : {
              ...e,
              published_at: "2026-06-01T00:00:00Z",
              usage: { human_views: 60, agent_views: 20, downloads: 5 },
            }
      )),
      {
        ...anchorTemplate,
        doi: "10.9999/avail.more.used",
        pmid: "49999999",
        slug: "10-9999-avail-more-used",
        url: "/papers/10-9999-avail-more-used/",
        title: "Alpha available pack with higher usage",
        status: "available",
        published_at: "2025-01-01T00:00:00Z",
        usage: { human_views: 900, agent_views: 300, downloads: 80 },
      },
      {
        doi: "10.1234/req.top.votes",
        pmid: "38888888",
        slug: "10-1234-req-top-votes",
        url: null,
        title: "Requested primate basal ganglia study <img src=x onerror=alert(1)>",
        first_author: "Vera Voter",
        journal: "Nature",
        year: 2026,
        summary: "",
        panels: [],
        status: "requested",
        status_reason: null,
        votes: 42,
        issue_url: "https://github.com/runpapers/runpapers/issues/99",
        tags: { species: ["Marmoset"], tissue_cell: [], data_type: [], disease: [], collection: [] },
        tag_slugs: { species: ["marmoset"], tissue_cell: [], data_type: [], disease: [], collection: [] },
        search_text: "requested primate basal ganglia marmoset callithrix 10.1234/req.top.votes 38888888",
        published_at: null,
        usage: null,
      },
      {
        doi: "10.1234/req.low.votes",
        pmid: null,
        slug: "10-1234-req-low-votes",
        url: null,
        title: "Second requested marmoset study",
        first_author: "Low Voter",
        journal: "Neuron",
        year: 2026,
        summary: "",
        panels: [],
        status: "requested",
        status_reason: null,
        votes: 3,
        issue_url: "https://github.com/runpapers/runpapers/issues/100",
        tags: { species: ["Marmoset"], tissue_cell: [], data_type: [], disease: [], collection: [] },
        tag_slugs: { species: ["marmoset"], tissue_cell: [], data_type: [], disease: [], collection: [] },
        search_text: "second requested marmoset 10.1234/req.low.votes",
        published_at: null,
        usage: null,
      },
    ],
  };

  const totalAvail = repoAvail.length + 1;

  // Default "most_used" places all available packs (by usage descending) ahead of all requested papers (by votes descending).
  const mostUsed = SearchUI.filterSearchIndex(customData, { sort: "most_used" }).entries;
  assert.equal(mostUsed.length, totalAvail + 2);
  assert.ok(mostUsed.slice(0, totalAvail).every((e) => e.status === "available"));
  assert.equal(mostUsed[0].doi, "10.9999/avail.more.used");
  assert.equal(mostUsed[1].doi, anchorTemplate.doi);
  assert.deepEqual(
    mostUsed.slice(totalAvail).map((e) => [e.doi, e.votes]),
    [
      ["10.1234/req.top.votes", 42],
      ["10.1234/req.low.votes", 3],
    ],
  );

  // "newest" sorts available packs by published_at descending while keeping requested papers after all available packs.
  const newest = SearchUI.filterSearchIndex(customData, { sort: "newest" }).entries;
  assert.equal(newest.length, totalAvail + 2);
  assert.ok(newest.slice(0, totalAvail).every((e) => e.status === "available"));
  assert.equal(newest[0].doi, anchorTemplate.doi);
  assert.equal(newest[totalAvail - 1].doi, "10.9999/avail.more.used");
  assert.deepEqual(
    newest.slice(totalAvail).map((e) => e.doi),
    ["10.1234/req.top.votes", "10.1234/req.low.votes"],
  );

  // DOM rendering escapes HTML tags via textContent and renders zero-results DOI/PMID request links.
  const { doc, results, summaryEl, clearBtn } = createMiniDom();
  const vocIdx = SearchUI.buildVocabIndex(customData.vocab);
  SearchUI.renderResults(doc, results, summaryEl, clearBtn, customData, { query: "", sort: "most_used" }, vocIdx, "runpapers/runpapers");
  assert.ok(results.textContent.includes("42 votes"));
  assert.ok(results.textContent.includes("<img src=x onerror=alert(1)>"));
  assert.equal(results.walk().some((n) => n.tagName === "IMG"), false);

  // Zero-results state pre-fills typed DOI or PMID into the GitHub request form URL.
  SearchUI.renderResults(doc, results, summaryEl, clearBtn, customData, { query: "10.1038/s41586-026-99999-1" }, vocIdx, "runpapers/runpapers");
  const reqBtnDoi = results.walk().find((n) => n.className === "btn-request");
  assert.ok(reqBtnDoi);
  assert.ok(reqBtnDoi.getAttribute("href").includes("doi=10.1038%2Fs41586-026-99999-1"));

  SearchUI.renderResults(doc, results, summaryEl, clearBtn, customData, { query: "PMID: 39876543" }, vocIdx, "runpapers/runpapers");
  const reqBtnPmid = results.walk().find((n) => n.className === "btn-request");
  assert.ok(reqBtnPmid.getAttribute("href").includes("doi=39876543"));
});

test("URL query parameters hydrate controls on load and update bidirectionally", () => {
  const { doc, win, clearBtn, results } = createMiniDom("?species=marmoset&data_type=patch-seq");
  const ctrl = SearchUI.initPapersPage(doc, win);
  assert.deepEqual(ctrl.getState().species, ["marmoset"]);
  assert.deepEqual(ctrl.getState().data_type, ["patch-seq"]);

  const marmBox = doc.querySelector('input[type="checkbox"][data-group="species"][data-slug="marmoset"]');
  const patchBox = doc.querySelector('input[type="checkbox"][data-group="data_type"][data-slug="patch-seq"]');
  assert.equal(marmBox.checked, true);
  assert.equal(patchBox.checked, true);

  const renderedArticles = results.children.filter((n) => n.tagName === "ARTICLE");
  assert.equal(renderedArticles[0].getAttribute("data-doi"), "10.1016/j.cell.2026.10.012");

  // Unchecking patch-seq updates window.location.search via history.replaceState.
  patchBox.checked = false;
  patchBox.dispatchEvent({ type: "change" });
  assert.equal(win.location.search, "?species=marmoset");

  // Clearing filters resets checkboxes and removes the query string.
  clearBtn.dispatchEvent({ type: "click", bubbles: false });
  assert.equal(marmBox.checked, false);
  assert.equal(win.location.search, "");

  // Browser back/forward (popstate) restores URL filters.
  win.dispatchPopState("?q=SMYD2&sort=title");
  assert.equal(ctrl.getState().query, "SMYD2");
  assert.equal(ctrl.getState().sort, "title");
});

test("search.js, rp search --json, and MCP search_papers return identical DOIs on the tagged repository", () => {
  const cases = [
    {
      js: { species: ["marmoset"] },
      cli: ["--species", "marmoset"],
      mcp: { species: ["marmoset"] },
    },
    {
      js: { species: ["marmoset"], data_type: ["patch-seq"] },
      cli: ["--species", "marmoset", "--data-type", "patch-seq"],
      mcp: { species: ["marmoset"], data_type: ["patch-seq"] },
    },
    {
      js: { disease: ["alzheimers-disease"] },
      cli: ["--disease", "alzheimers-disease"],
      mcp: { disease: ["Alzheimer's disease"] },
    },
    {
      js: { query: "Callithrix", tissue_cell: ["putamen"] },
      cli: ["Callithrix", "--tissue-cell", "putamen"],
      mcp: { query: "Callithrix", tissue_cell: ["putamen"] },
    },
    {
      js: { query: "MERFISH" },
      cli: ["MERFISH"],
      mcp: { query: "MERFISH" },
    },
    {
      js: { query: "SMYD2" },
      cli: ["SMYD2"],
      mcp: { query: "SMYD2" },
    },
    {
      js: { query: "astrocyte" },
      cli: ["astrocyte"],
      mcp: { query: "astrocyte" },
    },
    {
      js: { query: "PMCID: PMC13786409" },
      cli: ["PMCID: PMC13786409"],
      mcp: { query: "PMCID: PMC13786409" },
    },
    {
      js: { query: "https://pmc.ncbi.nlm.nih.gov/articles/PMC13786409/" },
      cli: ["https://pmc.ncbi.nlm.nih.gov/articles/PMC13786409/"],
      mcp: { query: "https://pmc.ncbi.nlm.nih.gov/articles/PMC13786409/" },
    },
    {
      js: { query: "https://www.doi.org/10.1016/j.cell.2026.10.012" },
      cli: ["https://www.doi.org/10.1016/j.cell.2026.10.012"],
      mcp: { query: "https://www.doi.org/10.1016/j.cell.2026.10.012" },
    },
    {
      js: { query: "doi.org/10.1016/j.cell.2026.10.012" },
      cli: ["doi.org/10.1016/j.cell.2026.10.012"],
      mcp: { query: "doi.org/10.1016/j.cell.2026.10.012" },
    },
    {
      js: { query: "10.1016/j.cell.2026.10.012." },
      cli: ["10.1016/j.cell.2026.10.012."],
      mcp: { query: "10.1016/j.cell.2026.10.012." },
    },
    {
      js: { query: "50%" },
      cli: ["50%"],
      mcp: { query: "50%" },
    },
  ];

  function assertParity(sData, envObj, label) {
    const batchPy = `
import contextlib, io, json, sys
from runpapers import catalog, cli, mcp_server
from runpapers.registry import Registry

root = sys.argv[1]
cases = json.loads(sys.argv[2])
cat = catalog.LocalCatalog(Registry(root))
cli_out = []
mcp_out = []
for c in cases:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        cli.main(["search", *c["cli"], "--limit", "100", "--json"])
    cli_out.append([r["doi"] for r in json.loads(buf.getvalue())])
    res = mcp_server.handle_tool_call(cat, "search_papers", {**c["mcp"], "limit": 100})
    mcp_out.append([m["doi"] for m in res["structuredContent"]["matches"]])
print(json.dumps({"cli": cli_out, "mcp": mcp_out}))
`;
    const batchRaw = execFileSync(PYTHON, ["-c", batchPy, ROOT, JSON.stringify(cases)], {
      cwd: ROOT,
      env: envObj,
      encoding: "utf8",
    });
    const batch = JSON.parse(batchRaw);
    for (let i = 0; i < cases.length; i += 1) {
      const c = cases[i];
      const jsDois = SearchUI.filterSearchIndex(sData, c.js).entries.map((e) => e.doi);
      assert.deepEqual(jsDois, batch.cli[i], `${label} CLI: ${JSON.stringify(c.js)}`);
      assert.deepEqual(jsDois, batch.mcp[i], `${label} MCP: ${JSON.stringify(c.mcp)}`);
    }
  }

  // 1. Default repo environment (uses build/stats.json when present, else zero-usage fallback) + direct CLI subprocess check.
  const defaultEnv = { ...process.env, RUNPAPERS_HOME: ROOT, PYTHONPATH: path.join(ROOT, "src") };
  const subprocCliOut = execFileSync(
    PYTHON,
    ["-m", "runpapers.cli", "search", "--species", "marmoset", "--limit", "100", "--json"],
    { cwd: ROOT, env: defaultEnv, encoding: "utf8" },
  );
  assert.deepEqual(
    SearchUI.filterSearchIndex(searchData, { species: ["marmoset"] }).entries.map((e) => e.doi),
    JSON.parse(subprocCliOut).map((r) => r.doi),
  );
  assertParity(searchData, defaultEnv, "default");

  // 2. Explicit clean-CI state: stats.json absent (RUNPAPERS_STATS pointing to a missing file).
  const missingStatsPath = path.join(tmpRoot, "nonexistent-stats.json");
  const missingIntakePath = path.join(tmpRoot, "nonexistent-intake.json");
  const siteNoStatsDir = path.join(tmpRoot, "site-no-stats");
  const noStatsEnv = {
    ...defaultEnv,
    RUNPAPERS_STATS: missingStatsPath,
    RUNPAPERS_INTAKE: missingIntakePath,
  };
  execFileSync(
    PYTHON,
    [
      "-c",
      "import sys; from pathlib import Path; from runpapers import registry, site; " +
        "site.build(registry.Registry(Path(sys.argv[1])), out=Path(sys.argv[2]), base_url='https://runpapers.com', include_unreleased=True, l1_dir=Path(sys.argv[3]))",
      ROOT,
      siteNoStatsDir,
      emptyL1Dir,
    ],
    { cwd: ROOT, env: noStatsEnv, stdio: "pipe" },
  );
  const noStatsData = JSON.parse(fs.readFileSync(path.join(siteNoStatsDir, "papers", "search.json"), "utf8"));
  assertParity(noStatsData, noStatsEnv, "no-stats");

  // 3. Partial stats.json state: older pack (10.1016/j.cell.2026.10.012) has non-zero usage while newer available pack is omitted/0.
  const partialStatsPath = path.join(tmpRoot, "partial-stats.json");
  fs.writeFileSync(
    partialStatsPath,
    JSON.stringify({
      as_of: "2026-12-04",
      papers: {
        "10.1016/j.cell.2026.10.012": {
          status: "Available",
          first_released: "2026-11-30",
          is_new: true,
          people_views: 120,
          human_views: 120,
          agent_views: 42,
          downloads: 30,
          downloads_breakdown: { rp_get: 10, zenodo: 12, huggingface: 5, github: 3 },
          used_30d: 192,
        },
        "10.1016/j.cell.2026.10.008": {
          status: "Requested",
          website_votes: 6,
          github_votes: 0,
          votes: 6,
          used_30d: 0,
        },
      },
    }),
  );
  const sitePartialStatsDir = path.join(tmpRoot, "site-partial-stats");
  const partialStatsEnv = {
    ...defaultEnv,
    RUNPAPERS_STATS: partialStatsPath,
    RUNPAPERS_INTAKE: missingIntakePath,
  };
  execFileSync(
    PYTHON,
    [
      "-c",
      "import sys; from pathlib import Path; from runpapers import registry, site; " +
        "site.build(registry.Registry(Path(sys.argv[1])), out=Path(sys.argv[2]), base_url='https://runpapers.com', include_unreleased=True, l1_dir=Path(sys.argv[3]))",
      ROOT,
      sitePartialStatsDir,
      emptyL1Dir,
    ],
    { cwd: ROOT, env: partialStatsEnv, stdio: "pipe" },
  );
  const partialStatsData = JSON.parse(fs.readFileSync(path.join(sitePartialStatsDir, "papers", "search.json"), "utf8"));
  const marmPartialDois = SearchUI.filterSearchIndex(partialStatsData, { species: ["marmoset"] }).entries.map((e) => e.doi);
  assert.equal(marmPartialDois[0], "10.1016/j.cell.2026.10.012");
  assertParity(partialStatsData, partialStatsEnv, "partial-stats");
});

test("exact zero counts, download hover breakdown, 7-day New window, and 0-usage tie-breaking work in search.js", () => {
  // Server-rendered /papers/index.html defaults sort to Most used and shows exact zero counts + hover breakdown.
  assert.ok(papersHtmlRaw.includes('<option value="most_used" selected>Most used</option>'));
  // Usage counts live on each paper page; list rows stay minimal (redesign 2026-11-30).
  assert.ok(!papersHtmlRaw.includes("views by people"));

  // 7-day New label: days 0 and 7 are true, day 8 is false, and boolean usage.is_new overrides wall clock.
  assert.equal(SearchUI.isEntryNew({ published_at: "2026-11-25T12:00:00Z" }, Date.UTC(2026, 10, 25, 18, 0, 0)), true);
  assert.equal(SearchUI.isEntryNew({ published_at: "2026-11-25T12:00:00Z" }, Date.UTC(2026, 11, 2, 23, 59, 0)), true);
  assert.equal(SearchUI.isEntryNew({ published_at: "2026-11-25T12:00:00Z" }, Date.UTC(2026, 11, 3, 0, 1, 0)), false);
  assert.equal(SearchUI.isEntryNew({ published_at: "2026-11-25T12:00:00Z", usage: { is_new: false } }, Date.UTC(2026, 10, 25)), false);

  assert.equal(
    SearchUI.downloadsHoverTitle({ downloads_breakdown: { rp_get: 7, zenodo: 12, huggingface: 5, github: 3 } }),
    "Downloads: 7 via rp get, 12 on Zenodo, 5 on Hugging Face, 3 on GitHub releases",
  );

  // Client DOM rendering shows exact zeros and hover tooltip even when usage is null.
  const zeroData = {
    vocab: searchData.vocab,
    entries: [
      {
        ...searchData.entries[0],
        doi: "10.9999/older.zero",
        slug: "10-9999-older-zero",
        title: "Older zero-count pack",
        status: "available",
        published_at: "2026-11-10T00:00:00Z",
        usage: null,
      },
      {
        ...searchData.entries[0],
        doi: "10.9999/newer.zero",
        slug: "10-9999-newer-zero",
        title: "Newer zero-count pack",
        status: "available",
        published_at: "2026-11-25T00:00:00Z",
        usage: { people_views: 0, human_views: 0, agent_views: 0, downloads: 0, used_30d: 0, total_30d: 0, is_new: true },
      },
    ],
  };
  const { doc, results, summaryEl, clearBtn } = createMiniDom();
  const vocIdx = SearchUI.buildVocabIndex(zeroData.vocab);
  const res = SearchUI.renderResults(doc, results, summaryEl, clearBtn, zeroData, { query: "", sort: "most_used" }, vocIdx, "runpapers/runpapers");
  assert.equal(res.entries[0].doi, "10.9999/newer.zero");
  assert.equal(results.walk().filter((n) => n.className === "usage-counts").length, 0);
  assert.equal(results.walk().filter((n) => n.className === "paper-row").length, 2);

  // Combined website + GitHub vote counts and hover breakdown on requested rows.
  assert.deepEqual(SearchUI.entryVoteCounts({ website_votes: 7, github_votes: 5 }), { website_votes: 7, github_votes: 5, votes: 12 });
  assert.equal(SearchUI.votesHoverTitle({ website_votes: 7, github_votes: 5 }), "7 on runpapers.com, 5 on GitHub");
  const reqVoteData = {
    vocab: searchData.vocab,
    entries: [
      {
        doi: "10.1234/split.votes",
        pmid: null,
        slug: "10-1234-split-votes",
        url: null,
        title: "Requested split-vote study",
        first_author: "Lin",
        journal: "Cell",
        year: 2026,
        summary: "",
        panels: [],
        status: "requested",
        status_reason: null,
        website_votes: 7,
        github_votes: 5,
        votes: 12,
        issue_url: "https://github.com/runpapers/runpapers/issues/77",
        tags: { species: ["Human"], tissue_cell: [], data_type: [], disease: [], collection: [] },
        tag_slugs: { species: ["human"], tissue_cell: [], data_type: [], disease: [], collection: [] },
        search_text: "requested split-vote study human 10.1234/split.votes",
        published_at: null,
        usage: null,
      },
    ],
  };
  SearchUI.renderResults(doc, results, summaryEl, clearBtn, reqVoteData, { query: "", sort: "most_used" }, vocIdx, "runpapers/runpapers");
  const reqPill = results.walk().find((n) => n.className === "req-status");
  assert.ok(reqPill);
  assert.equal(reqPill.textContent, "12 votes");
  assert.equal(reqPill.getAttribute("title"), "7 on runpapers.com, 5 on GitHub");

  // In-progress held rows render plain-sentence status_reason safely via textContent while keeping data-status-label="In progress".
  const heldData = {
    vocab: searchData.vocab,
    entries: [
      {
        ...reqVoteData.entries[0],
        doi: "10.1234/held.pack",
        status: "in_progress",
        status_reason: "Temporarily held while checking Table 1 & <donor> metadata.",
      },
    ],
  };
  SearchUI.renderResults(doc, results, summaryEl, clearBtn, heldData, { query: "", sort: "most_used" }, vocIdx, "runpapers/runpapers");
  const heldSummary = results.walk().find((n) => n.className === "paper-note");
  const heldPill = results.walk().find((n) => n.className === "req-status");
  assert.ok(heldSummary);
  assert.equal(heldSummary.textContent, "Temporarily held while checking Table 1 & <donor> metadata.");
  assert.equal(heldPill.getAttribute("data-status-label"), "In progress");
  assert.equal(heldPill.textContent, "12 votes");
  assert.ok(results.walk().some((n) => n.className === "status-tag" && n.textContent === "In progress"));

  // Coupled multi-panel spans (including repeated figure prefixes and concatenated letters) expand accurately in countFigurePanels and .panel-count cards.
  assert.equal(
    SearchUI.countFigurePanels(["Figure 1B-D", "Figure 1E", "Figure 5N–Q", "Figure 6F", "Figure 6F", "Figure 7E-I"]),
    3 + 1 + 4 + 1 + 5,
  );
  assert.equal(SearchUI.countFigurePanels(["Figure 1B–1D"]), 3);
  assert.equal(SearchUI.countFigurePanels(["Figure 1B-1D"]), 3);
  assert.equal(SearchUI.countFigurePanels(["Figure 5D, 5E"]), 2);
  assert.equal(SearchUI.countFigurePanels(["Figure 5D and 5E"]), 2);
  assert.equal(SearchUI.countFigurePanels(["Figure 1BC"]), 2);
  assert.equal(SearchUI.countFigurePanels(["Figure 4BCD"]), 3);
  assert.equal(SearchUI.countFigurePanels(["Figure 1B, 1D–1F"]), 4);
  assert.equal(SearchUI.countFigurePanels(["Figure 1B-2D"]), 1);
  const coupledData = {
    vocab: searchData.vocab,
    entries: [
      {
        doi: "10.1234/coupled.panels",
        pmid: "36608654",
        slug: "10-1234-coupled-panels",
        url: "/papers/10-1234-coupled-panels/",
        title: "Coupled multi-panel differentiation atlas",
        first_author: "Julia Joung",
        journal: "Cell",
        year: 2023,
        panels: ["Figure 1B-D", "Figure 2B-C", "Figure 7E-I"],
        status: "available",
        votes: 0,
        tags: { species: ["Human"], tissue_cell: ["Cerebral cortex"], data_type: ["Single-cell RNA-seq"], disease: [], collection: [] },
        tag_slugs: { species: ["human"], tissue_cell: ["cerebral-cortex"], data_type: ["scrna-seq"], disease: [], collection: [] },
        search_text: "coupled multi-panel differentiation atlas human 10.1234/coupled.panels",
        published_at: "2026-12-01T00:00:00Z",
        usage: { people_views: 5, agent_views: 2, downloads: 1, downloads_breakdown: { rp_get: 1, zenodo: 0, huggingface: 0, github: 0 }, is_new: false },
      },
    ],
  };
  SearchUI.renderResults(doc, results, summaryEl, clearBtn, coupledData, { query: "", sort: "most_used" }, vocIdx, "runpapers/runpapers");
  const pcSpan = results.walk().find((n) => n.className === "panel-count");
  assert.ok(pcSpan);
  assert.equal(pcSpan.textContent, "10figure panels");
});

import "./forms_ui.test.mjs";
