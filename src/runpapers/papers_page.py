"""Static `/papers/` search & filter page (`papers/index.html`, `papers/index.md`) and self-hosted `/search.js`.

Uses the five controlled tag groups only (Species, Tissue/cell, Data type, Disease, Collection) with zero external
libraries, full server-side HTML readability without JavaScript, DOM-safe client updates (`createElement`/`textContent`),
bidirectional URL query sync, and available-before-requested ordering."""
import datetime
import html
import json
import re

from . import ids, requests_log, search, vocab

PAPERS_FILTER_CSS = """
.papers-bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:0 0 8px}
.papers-q{flex:1 1 280px;min-width:0;padding:11px 14px;border:1.5px solid var(--ink);border-radius:9px;
font:16px/1.3 var(--rp-font-sans);color:var(--ink);background:var(--rp-surface)}
.papers-sort-wrap{display:flex;align-items:center;gap:8px;font-size:14px;color:var(--ink-2)}
.papers-sort{padding:9px 10px;border:1px solid var(--rule);border-radius:8px;background:var(--rp-surface);color:var(--ink);font:14px/1.3 var(--rp-font-sans)}
.papers-submit{padding:10px 16px;border:0;border-radius:8px;background:var(--rp-btn-bg);color:var(--rp-btn-fg);font:600 14px/1.3 var(--rp-font-sans);cursor:pointer}
.js-ready .papers-submit{display:none}
.papers-meta-bar{display:flex;flex-wrap:wrap;align-items:center;gap:8px 14px;margin:0 0 8px;font-size:14px;color:var(--ink-2);min-height:30px}
.papers-clear{border:0;background:none;color:var(--accent);padding:0;font:600 14px/1.3 var(--rp-font-sans);cursor:pointer}
.papers-layout{display:grid;grid-template-columns:220px minmax(0,1fr);gap:48px;align-items:start;margin-top:16px}
.papers-filters{position:sticky;top:16px}
.filters-summary{display:none}
.filter-group{border:0;margin:0 0 22px;padding:0;min-width:0}
.filter-legend{font-weight:600;font-size:13.5px;color:var(--ink);margin:0 0 6px;padding:0}
.filter-list{display:flex;flex-direction:column;gap:1px}
.filter-opt{display:flex;align-items:baseline;justify-content:space-between;gap:8px;font-size:14px;line-height:1.35;color:var(--ink);cursor:pointer;padding:3px 0}
.filter-opt:hover{color:var(--accent)}
.filter-opt-left{display:flex;align-items:baseline;gap:8px;min-width:0}
.filter-opt input{margin:0;accent-color:var(--accent);flex:0 0 auto;transform:translateY(1px)}
.filter-opt.zero{display:none}
.filter-count{font-size:12.5px;color:var(--ink-2);font-variant-numeric:tabular-nums;flex:0 0 auto}
.filter-more>summary{cursor:pointer;color:var(--accent);font-size:13.5px;font-weight:600;padding:4px 0;list-style:none}
.filter-more>summary::-webkit-details-marker{display:none}
.filter-more[open]>summary{display:none}
.papers-main{min-width:0}
.papers-section-title{font-size:1.05rem;margin:40px 0 0;padding-bottom:8px;border-bottom:1px solid var(--ink)}
.papers-main>.papers-section-title:first-child{margin-top:0}
.zero-box{border:1px dashed var(--rule);border-radius:12px;padding:22px;margin:8px 0}
.zero-msg{margin:0 0 12px;font-size:15px}
@media(max-width:860px){
  .papers-layout{grid-template-columns:1fr;gap:8px}
  .papers-filters{position:static;border:1px solid var(--rule);border-radius:10px;padding:4px 14px}
  .filters-summary{display:block;cursor:pointer;font-weight:600;padding:10px 0}
}
"""

PAPERS_SHARED_CSS = ""

PAPERS_CSS = PAPERS_FILTER_CSS + PAPERS_SHARED_CSS

SEARCH_JS = r"""/* Self-hosted five-group search, filter, sort, and URL sync for /papers/ (zero external libraries). */
(function () {
  "use strict";

  const GROUPS = ["species", "tissue_cell", "data_type", "disease", "collection"];
  const GROUP_TITLES = {
    species: "Species",
    tissue_cell: "Tissue/cell",
    data_type: "Data type",
    disease: "Disease",
    collection: "Collection"
  };
  const STOPWORDS = new Set([
    "a", "an", "and", "are", "as", "at", "across", "about", "between", "by", "compare", "data",
    "do", "does", "for", "from", "how", "in", "into", "is", "of", "on", "or", "paper", "papers",
    "show", "study", "studies", "that", "the", "their", "to", "using", "what", "which", "with"
  ]);
  const ID_PREFIX_RX = /^(?:https?:\/\/(?:dx\.)?doi\.org\/|https?:\/\/pubmed\.ncbi\.nlm\.nih\.gov\/|doi:|pmid:)/i;
  const rxCache = new Map();

  function escapeRx(s) {
    return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function termRx(v) {
    let cached = rxCache.get(v);
    if (cached) return cached;
    const pat = (v.length <= 4 || /^\d+$/.test(v) || v.includes("/"))
      ? "(?<![a-z0-9])" + escapeRx(v) + "(?![a-z0-9])"
      : "(?<![a-z0-9])" + escapeRx(v);
    cached = new RegExp(pat);
    rxCache.set(v, cached);
    return cached;
  }

  function termInText(v, text) {
    if (!v || !text) return false;
    return termRx(v).test(text);
  }

  function buildVocabIndex(vocabObj) {
    const raw = vocabObj || {};
    const groups = {};
    const byLabel = {};
    const bySlug = {};
    const lookup = {};
    const synSlugs = {};
    const exclusiveAliases = {};
    const groupExpand = {};
    const globalExpand = {};

    for (const g of GROUPS) {
      const terms = Array.isArray(raw[g]) ? raw[g] : [];
      groups[g] = terms;
      byLabel[g] = {};
      bySlug[g] = {};
      lookup[g] = {};
      synSlugs[g] = {};
      exclusiveAliases[g] = {};
      groupExpand[g] = {};

      const termAliases = {};
      for (const t of terms) {
        const slug = String(t.slug || "");
        const label = String(t.label || "");
        byLabel[g][label] = t;
        bySlug[g][slug] = t;
        const aliases = [slug, label];
        if (t.scientific_name) aliases.push(String(t.scientific_name));
        if (Array.isArray(t.synonyms)) {
          for (const s of t.synonyms) aliases.push(String(s));
        }
        const lowerSet = new Set();
        for (const a of aliases) {
          const low = a.trim().toLowerCase();
          if (low) lowerSet.add(low);
        }
        termAliases[slug] = lowerSet;
        for (const low of lowerSet) {
          if (!(low in lookup[g])) lookup[g][low] = t;
          if (!synSlugs[g][low]) synSlugs[g][low] = new Set();
          synSlugs[g][low].add(slug);
        }
      }
      for (const t of terms) {
        lookup[g][String(t.slug).toLowerCase()] = t;
        lookup[g][String(t.label).toLowerCase()] = t;
        if (t.scientific_name) lookup[g][String(t.scientific_name).toLowerCase()] = t;
      }
      for (const [slug, aset] of Object.entries(termAliases)) {
        const excl = new Set();
        for (const low of aset) {
          if (synSlugs[g][low].size === 1) excl.add(low);
        }
        exclusiveAliases[g][slug] = excl;
      }
      for (const [low, owners] of Object.entries(synSlugs[g])) {
        const expanded = new Set();
        if (owners.size === 1) {
          const onlySlug = owners.values().next().value;
          for (const x of exclusiveAliases[g][onlySlug]) expanded.add(x);
        } else {
          expanded.add(low);
          for (const s of owners) {
            for (const x of exclusiveAliases[g][s]) expanded.add(x);
          }
          for (const [otherLow, otherOwners] of Object.entries(synSlugs[g])) {
            if (otherOwners.size > 1) {
              let subset = true;
              for (const os of otherOwners) {
                if (!owners.has(os)) { subset = false; break; }
              }
              if (subset) expanded.add(otherLow);
            }
          }
        }
        groupExpand[g][low] = expanded;
        if (!globalExpand[low]) globalExpand[low] = new Set();
        for (const x of expanded) globalExpand[low].add(x);
      }
    }

    function resolve(group, value) {
      if (!(group in lookup) || typeof value !== "string") return null;
      const q = value.trim();
      if (!q) return null;
      if (q in byLabel[group]) return byLabel[group][q];
      if (q in bySlug[group]) return bySlug[group][q];
      const low = q.toLowerCase();
      if (low in lookup[group]) return lookup[group][low];
      if (low.endsWith("s") && low.length > 3 && (low.slice(0, -1) in lookup[group])) {
        return lookup[group][low.slice(0, -1)];
      }
      return null;
    }

    function resolveSlug(group, value) {
      const t = resolve(group, value);
      return t ? t.slug : null;
    }

    function matchingSlugs(group, value) {
      if (!(group in groups) || typeof value !== "string") return new Set();
      const q = value.trim();
      if (!q) return new Set();
      const low = q.toLowerCase();
      for (const t of groups[group]) {
        if (
          low === String(t.slug).toLowerCase() ||
          low === String(t.label).toLowerCase() ||
          (t.scientific_name && low === String(t.scientific_name).toLowerCase())
        ) {
          return new Set([t.slug]);
        }
      }
      if (synSlugs[group][low]) return new Set(synSlugs[group][low]);
      if (low.endsWith("s") && low.length > 3 && synSlugs[group][low.slice(0, -1)]) {
        return new Set(synSlugs[group][low.slice(0, -1)]);
      }
      return new Set();
    }

    function expand(text, group) {
      const q = String(text || "").trim().toLowerCase();
      if (!q) return new Set();
      const out = new Set([q]);
      const table = (group && groupExpand[group]) ? groupExpand[group] : globalExpand;
      if (table[q]) {
        for (const x of table[q]) out.add(x);
      } else if (q.endsWith("s") && q.length > 3 && table[q.slice(0, -1)]) {
        for (const x of table[q.slice(0, -1)]) out.add(x);
      }
      return out;
    }

    return { groups, byLabel, bySlug, resolve, resolveSlug, matchingSlugs, expand };
  }

  function normalizeDoiCandidate(s) {
    const clean = decodeURIComponent(String(s || "").trim())
      .replace(/^https?:\/\/(?:dx\.)?doi\.org\//i, "")
      .replace(/^doi:\s*/i, "")
      .replace(/[.,;:)\]]+$/, "")
      .trim()
      .toLowerCase();
    return /^10\.\d{4,9}\/\S+$/.test(clean) ? clean : null;
  }

  function parseIdentifier(raw) {
    const s = String(raw || "").trim();
    if (!s) return null;
    const pmUrl = s.match(/^https?:\/\/pubmed\.ncbi\.nlm\.nih\.gov\/(\d{1,9})\/?$/i);
    if (pmUrl) return { kind: "pmid", value: pmUrl[1] };
    const pmPref = s.match(/^pmid:\s*(\d{1,9})$/i);
    if (pmPref) return { kind: "pmid", value: pmPref[1] };
    if (/^\d{1,9}$/.test(s)) return { kind: "pmid", value: s };
    if (/^pmc\d+$/i.test(s)) return { kind: "pmcid", value: s.toUpperCase() };
    const doi = normalizeDoiCandidate(s);
    if (doi) return { kind: "doi", value: doi };
    return null;
  }

  function extractRequestIdentifier(raw) {
    const direct = parseIdentifier(raw);
    if (direct && (direct.kind === "doi" || direct.kind === "pmid")) return direct.value;
    const s = String(raw || "").trim();
    const mDoi = s.match(/10\.\d{4,9}\/[^\s<>",;)\]]+/i);
    if (mDoi) return mDoi[0].toLowerCase();
    const mPmid = s.match(/\bpmid[:\s]+(\d{5,9})\b/i);
    if (mPmid) return mPmid[1];
    return null;
  }

  function requestIssueUrl(repo, rawQuery) {
    const ghRepo = repo || "runpapers/runpapers";
    const ident = extractRequestIdentifier(rawQuery);
    const trimmed = String(rawQuery || "").trim();
    const params = new URLSearchParams();
    params.set("template", "request-paper.yml");
    params.set("labels", "request");
    params.set("title", ident ? "Paper request: " + ident : "Paper request:");
    if (ident) {
      params.set("doi", ident);
    } else if (trimmed) {
      params.set("why", trimmed);
    }
    return "https://github.com/" + ghRepo + "/issues/new?" + params.toString();
  }

  function queryTokens(query) {
    const out = [];
    for (const raw of String(query || "").trim().split(/\s+/)) {
      if (!raw) continue;
      const tok = raw
        .replace(ID_PREFIX_RX, "")
        .replace(/\/+$/, "")
        .replace(/^[,;()[\]{}"']+|[,;()[\]{}"']+$/g, "")
        .toLowerCase();
      if (tok) out.push(tok);
    }
    return out;
  }

  function tokenize(text) {
    const raw = String(text || "").toLowerCase().match(/[a-z0-9][a-z0-9._-]*/g) || [];
    const filtered = raw.filter((t) => !STOPWORDS.has(t));
    return filtered.length ? filtered : raw;
  }

  function idMatch(entry, query) {
    const parsed = parseIdentifier(query);
    if (!parsed) return false;
    if (parsed.kind === "doi") {
      if (String(entry.doi || "").toLowerCase() === parsed.value) return true;
      if (entry.preprint_doi && String(entry.preprint_doi).toLowerCase() === parsed.value) return true;
      if (Array.isArray(entry.other_dois)) {
        for (const od of entry.other_dois) {
          if (od && String(od).toLowerCase() === parsed.value) return true;
        }
      }
      return false;
    }
    if (parsed.kind === "pmid") {
      return String(entry.pmid || "") === parsed.value;
    }
    return false;
  }

  function tokenInSearchText(tok, searchText, vocIdx) {
    if (termInText(tok, searchText)) return true;
    if (tok.length >= 4 && tok.endsWith("s") && termInText(tok.slice(0, -1), searchText)) return true;
    for (const variant of vocIdx.expand(tok)) {
      if (termInText(variant, searchText)) return true;
    }
    return false;
  }

  function valueMatches(variants, haystacks) {
    for (const h of haystacks) {
      const hl = String(h || "").toLowerCase();
      if (!hl) continue;
      for (const v of variants) {
        if (termInText(v, hl)) return true;
      }
    }
    return false;
  }

  function scoreEntry(entry, query, vocIdx) {
    const q = String(query || "").trim();
    if (!q) return 1.0;
    if (idMatch(entry, q)) return 1000.0;
    const stext = String(entry.search_text || "");
    const qToks = queryTokens(q);
    if (!qToks.length) return 0.0;
    for (const t of qToks) {
      if (!tokenInSearchText(t, stext, vocIdx)) return 0.0;
    }
    const toks = tokenize(q);
    const useToks = toks.length ? toks : qToks;
    const tagVals = [];
    for (const g of GROUPS) {
      for (const lbl of (entry.tags && entry.tags[g]) || []) tagVals.push(lbl);
    }
    const idTexts = [
      entry.doi || "",
      entry.pmid || "",
      entry.preprint_doi || "",
      ...(Array.isArray(entry.other_dois) ? entry.other_dois : []),
    ];
    const titles = [entry.title || ""];
    const authors = [entry.first_author || "", entry.senior_author || "", entry.slug || ""];
    const summaries = [entry.summary || "", entry.journal || ""];
    const panels = Array.isArray(entry.panels) ? entry.panels : [];

    let total = 0.0;
    let matched = 0;
    for (const tok of useToks) {
      const variants = vocIdx.expand(tok);
      let s = 0.0;
      if (valueMatches(variants, idTexts)) s += 6.0;
      if (valueMatches(variants, tagVals)) s += 5.0;
      if (valueMatches(variants, titles)) s += 4.0;
      if (valueMatches(variants, authors)) s += 3.0;
      if (valueMatches(variants, summaries)) s += 2.0;
      if (valueMatches(variants, panels)) s += 1.5;
      if (s === 0.0 && tokenInSearchText(tok, stext, vocIdx)) s += 2.0;
      if (s > 0.0) {
        matched += 1;
        total += s;
      }
    }
    if (matched === 0) return 0.0;
    const coverage = matched / useToks.length;
    return Math.round((total * (0.5 + 0.5 * coverage)) * 10000) / 10000;
  }

  function asList(val) {
    if (!val) return [];
    if (Array.isArray(val)) return val.map((x) => String(x).trim()).filter(Boolean);
    const s = String(val).trim();
    return s ? [s] : [];
  }

  function groupFilterOk(group, wantedList, tagSlugsMap, vocIdx) {
    const wanted = asList(wantedList);
    if (!wanted.length) return true;
    const have = new Set((tagSlugsMap && tagSlugsMap[group]) || []);
    if (!have.size) return false;
    const targets = new Set();
    for (const w of wanted) {
      const matched = vocIdx.matchingSlugs(group, w);
      if (matched.size) {
        for (const s of matched) targets.add(s);
      } else if (group === "collection") {
        targets.add(w.trim().toLowerCase());
      } else {
        targets.add("__unknown__:" + w.trim().toLowerCase());
      }
    }
    for (const s of targets) {
      if (have.has(s)) return true;
    }
    return false;
  }

  function usageTotal(entry) {
    const u = entry && entry.usage;
    if (!u || typeof u !== "object") return null;
    for (const k of ["score_30d", "total_30d", "used_30d", "total"]) {
      if (typeof u[k] === "number") return u[k];
    }
    let sum = 0;
    let found = false;
    const pv = typeof u.people_views === "number" ? u.people_views : (typeof u.human_views === "number" ? u.human_views : null);
    if (pv !== null) { sum += pv; found = true; }
    for (const k of ["agent_views", "downloads"]) {
      if (typeof u[k] === "number") { sum += u[k]; found = true; }
    }
    return found ? sum : null;
  }

  function cmpStr(a, b) {
    return a < b ? -1 : (a > b ? 1 : 0);
  }

  function cmpNewest(a, b) {
    const pa = String(a.published_at || "").trim();
    const pb = String(b.published_at || "").trim();
    if (Boolean(pa) !== Boolean(pb)) return pa ? -1 : 1;
    if (pa && pb && pa !== pb) return cmpStr(pb, pa);
    const ya = Number(a.year || 0);
    const yb = Number(b.year || 0);
    if (ya !== yb) return yb - ya;
    const ta = String(a.title || "").toLowerCase();
    const tb = String(b.title || "").toLowerCase();
    if (ta !== tb) return cmpStr(ta, tb);
    return cmpStr(String(a.doi || ""), String(b.doi || ""));
  }

  function entryVoteCounts(entry, doc) {
    const hasSplit = entry && (typeof entry.website_votes === "number" || typeof entry.github_votes === "number");
    let wv = hasSplit ? Math.max(0, Number(entry.website_votes || 0)) : 0;
    const gv = hasSplit ? Math.max(0, Number(entry.github_votes || 0)) : Math.max(0, Number((entry && entry.votes) || 0));
    const doiLow = String((entry && entry.doi) || "").trim().toLowerCase();
    if (doiLow && doc && doc.__rpFormsState && doc.__rpFormsState.liveWebsiteVotes && doc.__rpFormsState.liveWebsiteVotes.has(doiLow)) {
      wv = Math.max(wv, Number(doc.__rpFormsState.liveWebsiteVotes.get(doiLow) || 0));
    }
    return { website_votes: wv, github_votes: gv, votes: (hasSplit || wv > 0) ? (wv + gv) : gv };
  }

  function votesHoverTitle(entry, doc) {
    const vc = entryVoteCounts(entry, doc);
    return vc.website_votes.toLocaleString("en-US") + " on runpapers.com, " + vc.github_votes.toLocaleString("en-US") + " on GitHub";
  }

  function compareItems(itemA, itemB, hasQuery, sortMode) {
    const a = itemA.entry;
    const b = itemB.entry;
    const availA = a.status === "available" ? 0 : 1;
    const availB = b.status === "available" ? 0 : 1;
    if (availA !== availB) return availA - availB;

    if (availA === 1) {
      const va = entryVoteCounts(a).votes;
      const vb = entryVoteCounts(b).votes;
      if (va !== vb) return vb - va;
      const ya = Number(a.year || 0);
      const yb = Number(b.year || 0);
      if (ya !== yb) return yb - ya;
      const ta = String(a.title || "").toLowerCase();
      const tb = String(b.title || "").toLowerCase();
      if (ta !== tb) return cmpStr(ta, tb);
      return cmpStr(String(a.doi || ""), String(b.doi || ""));
    }

    if (hasQuery) {
      if (itemA.score !== itemB.score) return itemB.score - itemA.score;
      const ya = Number(a.year || 0);
      const yb = Number(b.year || 0);
      if (ya !== yb) return yb - ya;
      const ta = String(a.title || "").toLowerCase();
      const tb = String(b.title || "").toLowerCase();
      if (ta !== tb) return cmpStr(ta, tb);
      return cmpStr(String(a.doi || ""), String(b.doi || ""));
    }

    if (sortMode === "title") {
      const ta = String(a.title || "").toLowerCase();
      const tb = String(b.title || "").toLowerCase();
      if (ta !== tb) return cmpStr(ta, tb);
      return cmpStr(String(a.doi || ""), String(b.doi || ""));
    }

    if (sortMode === "most_used") {
      const ua = usageTotal(a);
      const ub = usageTotal(b);
      if ((ua !== null) !== (ub !== null)) return ua !== null ? -1 : 1;
      if (ua !== null && ub !== null && ua !== ub) return ub - ua;
    }

    return cmpNewest(a, b);
  }

  function filterSearchIndex(searchData, opts) {
    const options = opts || {};
    const vocIdx = options._vocIdx || buildVocabIndex(searchData && searchData.vocab);
    const entries = Array.isArray(searchData && searchData.entries) ? searchData.entries : [];
    const query = String(options.query || "");
    const hasQuery = Boolean(query.trim());
    const sortMode = options.sort || "most_used";

    const scored = [];
    for (const e of entries) {
      const tslugs = e.tag_slugs || {};
      if (!groupFilterOk("species", options.species, tslugs, vocIdx)) continue;
      if (!groupFilterOk("tissue_cell", options.tissue_cell, tslugs, vocIdx)) continue;
      if (!groupFilterOk("data_type", options.data_type, tslugs, vocIdx)) continue;
      if (!groupFilterOk("disease", options.disease, tslugs, vocIdx)) continue;
      if (!groupFilterOk("collection", options.collection, tslugs, vocIdx)) continue;
      const score = scoreEntry(e, query, vocIdx);
      if (score > 0) scored.push({ score, entry: e });
    }

    scored.sort((a, b) => compareItems(a, b, hasQuery, sortMode));
    const visible = scored.map((x) => x.entry);

    const counts = {};
    for (const g of GROUPS) {
      counts[g] = {};
      for (const t of vocIdx.groups[g]) counts[g][t.slug] = 0;
    }
    for (const e of visible) {
      const ts = e.tag_slugs || {};
      for (const g of GROUPS) {
        for (const slug of ts[g] || []) {
          if (slug in counts[g]) counts[g][slug] += 1;
        }
      }
    }

    return { entries: visible, counts };
  }

  function parseSearchParams(searchStr, vocIdx) {
    const params = new URLSearchParams(String(searchStr || "").replace(/^\?/, ""));
    const state = {
      query: params.get("q") || "",
      species: [],
      tissue_cell: [],
      data_type: [],
      disease: [],
      collection: [],
      sort: "most_used"
    };
    const rawSort = params.get("sort");
    if (rawSort === "newest" || rawSort === "title" || rawSort === "most_used") {
      state.sort = rawSort;
    }
    for (const g of GROUPS) {
      const seen = new Set();
      for (const rawVal of params.getAll(g)) {
        for (const piece of String(rawVal).split(",")) {
          const v = piece.trim();
          if (!v) continue;
          const canonical = (vocIdx && vocIdx.resolveSlug(g, v)) || v.toLowerCase();
          if (!seen.has(canonical)) {
            seen.add(canonical);
            state[g].push(canonical);
          }
        }
      }
    }
    return state;
  }

  function buildSearchParams(state, vocIdx) {
    const params = new URLSearchParams();
    const q = String((state && state.query) || "").trim();
    if (q) params.set("q", q);
    for (const g of GROUPS) {
      const seen = new Set();
      for (const raw of asList(state && state[g])) {
        const slug = (vocIdx && vocIdx.resolveSlug(g, raw)) || raw.trim().toLowerCase();
        if (slug && !seen.has(slug)) {
          seen.add(slug);
          params.append(g, slug);
        }
      }
    }
    if (state && (state.sort === "newest" || state.sort === "title")) {
      params.set("sort", state.sort);
    }
    return params.toString();
  }

  function expandLetterRange(a, b) {
    const ca = a.toUpperCase().charCodeAt(0);
    const cb = b.toUpperCase().charCodeAt(0);
    if (a.length === 1 && b.length === 1 && ca >= 65 && ca <= 90 && cb >= ca && cb <= 90) {
      const out = [];
      for (let c = ca; c <= cb; c += 1) out.push(String.fromCharCode(c));
      return out;
    }
    return [a.toUpperCase(), b.toUpperCase()];
  }

  function parseStructuredPanel(rawStr) {
    const raw = String(rawStr || "").trim();
    if (!raw) return null;
    const mu = /^\s*(?:fig(?:ure)?\.?\s*)?(\d+)\s*$/i.exec(raw);
    if (mu) return { figure: String(parseInt(mu[1], 10)), letters: [] };
    const chunks = raw.split(/\s*(?:,|\band\b)\s*/i).map((c) => c.trim());
    if (!chunks.length || chunks.some((c) => !c)) return null;
    const rangeRx = /^(?:fig(?:ure)?\.?\s*)?(\d+)?(\s*)([A-Za-z])\s*[-\u2013]\s*(?:(?:fig(?:ure)?\.?\s*)?(\d+)\s*)?([A-Za-z])$/i;
    const atomRx = /^(?:fig(?:ure)?\.?\s*)?(\d+)?(\s*)([A-Za-z]{1,8})$/i;
    let figNum = null;
    const letters = [];
    for (const chTok of chunks) {
      if (chTok.indexOf("-") !== -1 || chTok.indexOf("\u2013") !== -1) {
        const mr = rangeRx.exec(chTok);
        if (!mr) return null;
        const f1 = mr[1] ? parseInt(mr[1], 10) : figNum;
        if (f1 === null || (figNum !== null && f1 !== figNum)) return null;
        const f2 = mr[4] ? parseInt(mr[4], 10) : f1;
        if (f2 !== f1) return null;
        const c1 = mr[3].toUpperCase();
        const c2 = mr[5].toUpperCase();
        if (c1.charCodeAt(0) > c2.charCodeAt(0)) return null;
        figNum = f1;
        for (const l of expandLetterRange(c1, c2)) {
          if (letters.indexOf(l) === -1) letters.push(l);
        }
      } else {
        const ma = atomRx.exec(chTok);
        if (!ma) return null;
        const f1 = ma[1] ? parseInt(ma[1], 10) : figNum;
        if (f1 === null || (figNum !== null && f1 !== figNum)) return null;
        const hasFig = Boolean(ma[1]);
        const hasSpace = Boolean(ma[2]);
        const alphaRaw = ma[3];
        const u = alphaRaw.toUpperCase();
        if (u.length >= 2) {
          let isConsec = true;
          for (let i = 0; i < u.length - 1; i += 1) {
            if (u.charCodeAt(i + 1) - u.charCodeAt(i) !== 1) {
              isConsec = false;
              break;
            }
          }
          if (!((hasFig && !hasSpace) || alphaRaw === u || isConsec)) return null;
        }
        figNum = f1;
        for (let i = 0; i < u.length; i += 1) {
          const l = u[i];
          if (letters.indexOf(l) === -1) letters.push(l);
        }
      }
    }
    return figNum === null ? null : { figure: String(figNum), letters };
  }

  function countFigurePanels(panels) {
    const byFig = Object.create(null);
    const unlettered = Object.create(null);
    const rawOther = Object.create(null);
    for (const item of panels || []) {
      const s = String(item || "").trim();
      if (!s) continue;
      const parsed = parseStructuredPanel(s);
      if (!parsed) {
        rawOther[s] = true;
        continue;
      }
      const fnum = parsed.figure;
      if (!parsed.letters.length) {
        unlettered[fnum] = true;
        continue;
      }
      if (!byFig[fnum]) byFig[fnum] = Object.create(null);
      for (const l of parsed.letters) byFig[fnum][l] = true;
    }
    let total = Object.keys(rawOther).length;
    const allFigs = Object.assign(Object.create(null), unlettered, byFig);
    for (const fnum of Object.keys(allFigs)) {
      const nLet = byFig[fnum] ? Object.keys(byFig[fnum]).length : 0;
      total += nLet > 0 ? nLet : 1;
    }
    return total;
  }

  function formatPanelsSentence(panels) {
    const clean = (panels || []).map((p) => String(p || "").trim()).filter(Boolean);
    if (!clean.length) return "";
    if (clean.length === 1) return "Reproduces " + clean[0] + ".";
    if (clean.length === 2) return "Reproduces " + clean[0] + " and " + clean[1] + ".";
    return "Reproduces " + clean.slice(0, -1).join(", ") + " and " + clean[clean.length - 1] + ".";
  }

  function parseUtcDateMs(dateLike) {
    const m = String(dateLike || "").trim().match(/^(\d{4})-(\d{2})-(\d{2})/);
    if (!m) return null;
    return Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]));
  }

  function isEntryNew(entry, nowMs) {
    if (!entry || typeof entry !== "object") return false;
    if (entry.usage && typeof entry.usage === "object" && typeof entry.usage.is_new === "boolean") {
      return entry.usage.is_new;
    }
    if (typeof entry.is_new === "boolean") return entry.is_new;
    const relStr = (entry.usage && entry.usage.first_released) || entry.published_at;
    const relMs = parseUtcDateMs(relStr);
    if (relMs === null) return false;
    let refMs = null;
    if (typeof nowMs === "number") {
      const d = new Date(nowMs);
      refMs = Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate());
    } else if (entry.usage && entry.usage.as_of) {
      refMs = parseUtcDateMs(entry.usage.as_of);
    }
    if (refMs === null) {
      const now = new Date();
      refMs = Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate());
    }
    const diffDays = Math.round((refMs - relMs) / 86400000);
    return diffDays >= 0 && diffDays <= 7;
  }

  function downloadsHoverTitle(u) {
    const bd = (u && typeof u.downloads_breakdown === "object" && u.downloads_breakdown) || {};
    const rg = Number(bd.rp_get || 0).toLocaleString("en-US");
    const zn = Number(bd.zenodo || 0).toLocaleString("en-US");
    const hf = Number(bd.huggingface || 0).toLocaleString("en-US");
    const gh = Number(bd.github || 0).toLocaleString("en-US");
    return "Downloads: " + rg + " via rp get, " + zn + " on Zenodo, " + hf + " on Hugging Face, " + gh + " on GitHub releases";
  }

  function el(doc, tag, className, text) {
    const node = doc.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function bylineText(entry) {
    const who = String(entry.first_author || "").trim();
    const where = [entry.journal, entry.year].filter(Boolean).join(" ");
    return [who ? who + " et al." : "", where].filter(Boolean).join(", ");
  }

  function buildCitationLine(doc, entry, withLinks) {
    const bits = bylineText(entry);
    if (!bits && !withLinks) return null;
    const line = el(doc, "p", "paper-cite");
    if (bits) line.appendChild(doc.createTextNode(bits));
    if (withLinks) {
      const doiLink = el(doc, "a", null, "DOI");
      doiLink.setAttribute("href", "https://doi.org/" + encodeURIComponent(entry.doi).replace(/%2F/gi, "/"));
      doiLink.setAttribute("rel", "noopener");
      if (bits) line.appendChild(doc.createTextNode(" · "));
      line.appendChild(doiLink);
      if (entry.pmid && /^\d+$/.test(String(entry.pmid))) {
        line.appendChild(doc.createTextNode(" · "));
        const pmLink = el(doc, "a", null, "PubMed");
        pmLink.setAttribute("href", "https://pubmed.ncbi.nlm.nih.gov/" + encodeURIComponent(String(entry.pmid)) + "/");
        pmLink.setAttribute("rel", "noopener");
        line.appendChild(pmLink);
      }
    }
    return line;
  }

  const ROW_TAG_GROUPS = ["species", "data_type", "tissue_cell", "disease"];
  const ROW_TAG_LIMIT = 5;

  function buildTagChips(doc, tags, vocIdx) {
    const items = [];
    for (const g of ROW_TAG_GROUPS) {
      for (const lbl of (tags && tags[g]) || []) {
        if (g === "disease" && String(lbl).indexOf("None") === 0) continue;
        items.push([g, lbl]);
      }
    }
    if (!items.length) return null;
    const wrap = el(doc, "ul", "tags");
    wrap.setAttribute("aria-label", "Tags");
    for (const [g, lbl] of items.slice(0, ROW_TAG_LIMIT)) {
      const li = el(doc, "li");
      const a = el(doc, "a", "tag", lbl);
      const slug = (vocIdx && vocIdx.resolveSlug(g, lbl)) || String(lbl).trim().toLowerCase();
      a.setAttribute("href", "./?" + g + "=" + encodeURIComponent(slug));
      a.setAttribute("data-tag-group", g);
      a.setAttribute("data-tag-slug", slug);
      li.appendChild(a);
      wrap.appendChild(li);
    }
    if (items.length > ROW_TAG_LIMIT) {
      wrap.appendChild(el(doc, "li", "tag-more", "+" + (items.length - ROW_TAG_LIMIT) + " more"));
    }
    return wrap;
  }

  function buildAvailableRow(doc, entry, vocIdx) {
    const row = el(doc, "article", "paper-row");
    row.setAttribute("data-doi", entry.doi);
    row.setAttribute("data-status", "available");

    const h = el(doc, "h3", "paper-title");
    const slug = String(entry.slug || "").replace(/[^a-z0-9-]/g, "");
    const link = el(doc, "a", null, entry.title || entry.doi);
    link.setAttribute("href", "./" + slug + "/");
    h.appendChild(link);
    if (isEntryNew(entry)) {
      h.appendChild(doc.createTextNode(" "));
      h.appendChild(el(doc, "span", "flag-new", "New"));
    }
    row.appendChild(h);
    const cite = buildCitationLine(doc, entry, false);
    if (cite) row.appendChild(cite);
    const tagsEl = buildTagChips(doc, entry.tags, vocIdx);
    if (tagsEl) row.appendChild(tagsEl);

    const n = countFigurePanels(entry.panels);
    if (n) {
      const side = el(doc, "div", "paper-side");
      const pc = el(doc, "span", "panel-count");
      pc.appendChild(el(doc, "b", null, String(n)));
      pc.appendChild(doc.createTextNode(n === 1 ? "figure panel" : "figure panels"));
      side.appendChild(pc);
      row.appendChild(side);
    }
    return row;
  }

  function voteWordJs(votes) {
    return votes === 1 ? "1 vote" : votes.toLocaleString("en-US") + " votes";
  }

  function buildRequestedRow(doc, entry, repo, vocIdx) {
    const rawSt = String(entry.status || "requested");
    const st = (rawSt === "in_progress" || rawSt === "checking_data" || rawSt === "checking" || rawSt === "building")
      ? "in_progress"
      : (rawSt === "not_possible" ? "not_possible" : "requested");
    const row = el(doc, "article", "paper-row paper-row-requested");
    row.setAttribute("data-doi", entry.doi);
    row.setAttribute("data-status", st);

    row.appendChild(el(doc, "h3", "paper-title", entry.title || entry.doi));
    row.appendChild(buildCitationLine(doc, entry, true));

    const vc = entryVoteCounts(entry, doc);
    const votes = vc.votes;
    let statusLabel = "Requested";
    let statusTxt = voteWordJs(votes);
    let note = "";
    if (st === "in_progress") {
      statusLabel = "In progress";
      note = entry.status_reason ? String(entry.status_reason) : "";
    } else if (st === "not_possible") {
      statusLabel = entry.status_reason ? "Not possible: " + entry.status_reason : "Not possible";
      statusTxt = "Not possible";
      note = entry.status_reason ? "Not possible: " + entry.status_reason : "";
    }
    if (note) row.appendChild(el(doc, "p", "paper-note", note));
    const tagsEl = buildTagChips(doc, entry.tags, vocIdx);
    if (tagsEl) row.appendChild(tagsEl);

    const side = el(doc, "div", "paper-side");
    if (st === "in_progress") side.appendChild(el(doc, "span", "status-tag", "In progress"));
    const statusSpan = el(doc, "span", "req-status", statusTxt);
    statusSpan.setAttribute("data-vote-status-doi", entry.doi);
    statusSpan.setAttribute("data-status-kind", st);
    statusSpan.setAttribute("data-status-label", statusLabel);
    statusSpan.setAttribute("data-website-votes", String(vc.website_votes));
    statusSpan.setAttribute("data-github-votes", String(vc.github_votes));
    statusSpan.setAttribute("title", votesHoverTitle(entry, doc));
    side.appendChild(statusSpan);

    const rawIssue = String(entry.issue_url || "");
    const safeIssue = rawIssue.startsWith("https://github.com/") ? rawIssue : requestIssueUrl(repo, entry.doi);
    const votable = st !== "not_possible" && st !== "available";
    if (votable) {
      const doiLow = String(entry.doi || "").trim().toLowerCase();
      const alreadyVoted = Boolean(doc && doc.__rpFormsState && doc.__rpFormsState.votedToday && doc.__rpFormsState.votedToday.has(doiLow));
      const voteBtn = el(doc, "button", alreadyVoted ? "btn-vote voted" : "btn-vote", alreadyVoted ? "Voted today" : "Vote");
      voteBtn.setAttribute("type", "button");
      voteBtn.setAttribute("data-vote-doi", entry.doi);
      voteBtn.setAttribute("data-website-votes", String(vc.website_votes));
      voteBtn.setAttribute("data-github-votes", String(vc.github_votes));
      voteBtn.setAttribute("data-fallback-href", safeIssue);
      voteBtn.setAttribute("aria-label", "Vote for " + (entry.title || entry.doi));
      if (alreadyVoted) voteBtn.disabled = true;
      side.appendChild(voteBtn);
    }
    const act = el(doc, "a", votable ? "vote-link" : "vote-link details-link", votable ? "Vote on GitHub" : "Details");
    act.setAttribute("href", safeIssue);
    act.setAttribute("rel", "noopener");
    side.appendChild(act);
    row.appendChild(side);

    if (votable) {
      const fb = el(doc, "span", "vote-feedback");
      fb.setAttribute("role", "status");
      fb.setAttribute("aria-live", "polite");
      row.appendChild(fb);
    }
    return row;
  }

  function buildZeroResultsBox(doc, repo, rawQuery) {
    const ghRepo = repo || "runpapers/runpapers";
    const qTrim = String(rawQuery || "").trim();
    const ghHref = requestIssueUrl(ghRepo, qTrim);
    const box = el(doc, "div", "zero-box");
    const msg = qTrim
      ? 'No pack matches "' + qTrim + '" yet. Request it below — papers with the most votes are built first.'
      : "No pack matches the selected filters yet. Request a paper below — papers with the most votes are built first.";
    box.appendChild(el(doc, "p", "zero-msg", msg));

    const form = el(doc, "form", "rp-intake-form");
    form.setAttribute("data-rp-form", "request");
    form.setAttribute("data-repo", ghRepo);
    form.setAttribute("data-fallback-href", ghHref);
    form.setAttribute("action", "https://github.com/" + ghRepo + "/issues/new");
    form.setAttribute("method", "get");

    for (const [hName, hVal] of [["template", "request-paper.yml"], ["labels", "request"], ["title", "Paper request:"]]) {
      const hid = el(doc, "input");
      hid.setAttribute("type", "hidden");
      hid.setAttribute("name", hName);
      hid.setAttribute("value", hVal);
      form.appendChild(hid);
    }

    const fQuery = el(doc, "div", "form-field");
    const lQuery = el(doc, "label", null, "DOI, PMID, or paper title");
    lQuery.setAttribute("for", "papers-req-query");
    fQuery.appendChild(lQuery);
    const iQuery = el(doc, "input");
    iQuery.id = "papers-req-query";
    iQuery.setAttribute("name", "doi");
    iQuery.setAttribute("type", "text");
    iQuery.setAttribute("maxlength", "300");
    iQuery.setAttribute("required", "");
    iQuery.setAttribute("autocomplete", "off");
    iQuery.setAttribute("placeholder", "10.1038/... or PMID or paper title");
    iQuery.setAttribute("value", qTrim);
    iQuery.value = qTrim;
    fQuery.appendChild(iQuery);
    form.appendChild(fQuery);

    const fWhy = el(doc, "div", "form-field");
    const lWhy = el(doc, "label", null, "Why this paper? (optional)");
    lWhy.setAttribute("for", "papers-req-why");
    fWhy.appendChild(lWhy);
    const tWhy = el(doc, "textarea");
    tWhy.id = "papers-req-why";
    tWhy.setAttribute("name", "why");
    tWhy.setAttribute("rows", "2");
    tWhy.setAttribute("maxlength", "500");
    tWhy.setAttribute("placeholder", "Which figure or biological question do you want to explore?");
    fWhy.appendChild(tWhy);
    form.appendChild(fWhy);

    form.appendChild(el(doc, "p", "form-help", "No account or email needed — please don't include email addresses."));

    const slot = el(doc, "div", "turnstile-slot");
    slot.setAttribute("data-turnstile-slot", "");
    form.appendChild(slot);

    const actions = el(doc, "div", "form-actions");
    const submitBtn = el(doc, "button", "btn-primary form-submit", "Request paper");
    submitBtn.setAttribute("type", "submit");
    actions.appendChild(submitBtn);

    const ghBtn = el(doc, "a", "btn-request", "Request on GitHub");
    ghBtn.setAttribute("href", ghHref);
    ghBtn.setAttribute("rel", "noopener");
    actions.appendChild(ghBtn);
    form.appendChild(actions);

    const statusDiv = el(doc, "div", "form-status");
    statusDiv.setAttribute("role", "status");
    statusDiv.setAttribute("aria-live", "polite");
    form.appendChild(statusDiv);

    box.appendChild(form);
    return box;
  }

  function renderResults(doc, container, summaryEl, clearBtn, searchData, state, vocIdx, repo) {
    const res = filterSearchIndex(searchData, Object.assign({}, state, { _vocIdx: vocIdx }));
    const visible = res.entries;
    const counts = res.counts;

    for (const g of GROUPS) {
      for (const t of vocIdx.groups[g]) {
        const cEl = doc.querySelector('[data-count-for="' + g + ":" + t.slug + '"]');
        const n = counts[g][t.slug] || 0;
        if (cEl) cEl.textContent = String(n);
        const inp = doc.querySelector('input[type="checkbox"][data-group="' + g + '"][data-slug="' + t.slug + '"]');
        if (inp && inp.closest(".filter-opt")) {
          inp.closest(".filter-opt").classList.toggle("zero", n === 0 && !inp.checked);
        }
      }
    }

    const avail = visible.filter((e) => e.status === "available");
    const rest = visible.filter((e) => e.status !== "available");

    if (summaryEl) {
      const aPart = avail.length === 1 ? "1 available paper" : avail.length + " available papers";
      const rPart = rest.length === 1 ? "1 requested paper" : rest.length + " requested papers";
      summaryEl.textContent = aPart + ", " + rPart;
    }

    const hasActive = Boolean(String(state.query || "").trim()) || GROUPS.some((g) => asList(state[g]).length > 0);
    if (clearBtn) clearBtn.hidden = !hasActive;

    while (container.firstChild) container.removeChild(container.firstChild);

    if (!visible.length) {
      container.appendChild(buildZeroResultsBox(doc, repo, state.query));
      return res;
    }

    function sectionTitle(label, n) {
      const h = el(doc, "h2", "papers-section-title", label + " ");
      h.appendChild(el(doc, "span", "mut", String(n)));
      return h;
    }
    if (avail.length) container.appendChild(sectionTitle("Available", avail.length));
    for (const e of avail) {
      container.appendChild(buildAvailableRow(doc, e, vocIdx));
    }
    if (rest.length) {
      container.appendChild(sectionTitle("Requested", rest.length));
      for (const e of rest) {
        container.appendChild(buildRequestedRow(doc, e, repo, vocIdx));
      }
    }
    return res;
  }

  function initPapersPage(doc, win) {
    const rootEl = doc.getElementById("papers-app");
    if (!rootEl) return null;
    doc.documentElement.classList.add("js-ready");

    const repo = rootEl.getAttribute("data-repo") || "runpapers/runpapers";
    const qInput = doc.getElementById("papers-q");
    const sortSelect = doc.getElementById("papers-sort");
    const resultsEl = doc.getElementById("papers-results");
    const summaryEl = doc.getElementById("papers-summary");
    const clearBtn = doc.getElementById("papers-clear");
    const formEl = doc.getElementById("papers-form");

    let searchData = null;
    const inlineEl = doc.getElementById("rp-search-data");
    if (inlineEl && inlineEl.textContent) {
      try {
        searchData = JSON.parse(inlineEl.textContent);
      } catch (_err) {
        searchData = null;
      }
    }

    let vocIdx = buildVocabIndex(searchData && searchData.vocab);
    let state = parseSearchParams(win.location.search, vocIdx);

    function syncControlsFromState() {
      if (qInput) qInput.value = state.query || "";
      if (sortSelect) sortSelect.value = state.sort || "most_used";
      for (const g of GROUPS) {
        const selected = new Set(state[g] || []);
        const boxes = doc.querySelectorAll('input[type="checkbox"][data-group="' + g + '"]');
        for (const box of boxes) {
          box.checked = selected.has(box.getAttribute("data-slug"));
          const more = box.checked && box.closest ? box.closest("details.filter-more") : null;
          if (more) more.setAttribute("open", "");
        }
      }
    }

    function readStateFromControls() {
      const next = {
        query: qInput ? qInput.value : "",
        species: [],
        tissue_cell: [],
        data_type: [],
        disease: [],
        collection: [],
        sort: sortSelect ? sortSelect.value : "most_used"
      };
      for (const g of GROUPS) {
        const boxes = doc.querySelectorAll('input[type="checkbox"][data-group="' + g + '"]:checked');
        for (const box of boxes) {
          next[g].push(box.getAttribute("data-slug"));
        }
      }
      return next;
    }

    function applyAndSyncUrl(pushUrl) {
      if (!searchData || !resultsEl) return;
      renderResults(doc, resultsEl, summaryEl, clearBtn, searchData, state, vocIdx, repo);
      if (pushUrl && win.history && typeof win.history.replaceState === "function") {
        const qs = buildSearchParams(state, vocIdx);
        const targetUrl = win.location.pathname + (qs ? "?" + qs : "") + (win.location.hash || "");
        if (targetUrl !== win.location.pathname + win.location.search + (win.location.hash || "")) {
          win.history.replaceState(null, "", targetUrl);
        }
      }
    }

    if (searchData) {
      syncControlsFromState();
      applyAndSyncUrl(true);
    }

    if (win.location && (win.location.protocol === "http:" || win.location.protocol === "https:") && typeof win.fetch === "function") {
      win.fetch("./search.json")
        .then((r) => (r.ok ? r.json() : null))
        .then((fresh) => {
          if (!fresh || !Array.isArray(fresh.entries)) return;
          searchData = fresh;
          vocIdx = buildVocabIndex(searchData.vocab);
          state = parseSearchParams(win.location.search, vocIdx);
          syncControlsFromState();
          applyAndSyncUrl(false);
        })
        .catch(() => {});
    }

    if (formEl) {
      formEl.addEventListener("submit", function (ev) {
        ev.preventDefault();
        state = readStateFromControls();
        applyAndSyncUrl(true);
      });
    }
    if (qInput) {
      qInput.addEventListener("input", function () {
        state = readStateFromControls();
        applyAndSyncUrl(true);
      });
    }
    if (sortSelect) {
      sortSelect.addEventListener("change", function () {
        state = readStateFromControls();
        applyAndSyncUrl(true);
      });
    }
    rootEl.addEventListener("change", function (ev) {
      const t = ev.target;
      if (t && t.matches && t.matches('input[type="checkbox"][data-group]')) {
        state = readStateFromControls();
        applyAndSyncUrl(true);
      }
    });
    if (clearBtn) {
      clearBtn.addEventListener("click", function () {
        state = { query: "", species: [], tissue_cell: [], data_type: [], disease: [], collection: [], sort: state.sort || "most_used" };
        syncControlsFromState();
        applyAndSyncUrl(true);
      });
    }
    win.addEventListener("popstate", function () {
      state = parseSearchParams(win.location.search, vocIdx);
      syncControlsFromState();
      applyAndSyncUrl(false);
    });
    // A tag on a row filters the list in place (its href works without the script too).
    rootEl.addEventListener("click", function (ev) {
      const a = ev.target && ev.target.closest ? ev.target.closest("a.tag[data-tag-group]") : null;
      if (!a || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.button) return;
      const g = a.getAttribute("data-tag-group");
      const slug = a.getAttribute("data-tag-slug");
      if (!g || !slug || GROUPS.indexOf(g) < 0) return;
      ev.preventDefault();
      const next = {};
      next[g] = asList(state[g]).indexOf(slug) >= 0 ? asList(state[g]) : asList(state[g]).concat([slug]);
      state = Object.assign({}, state, next);
      syncControlsFromState();
      applyAndSyncUrl(true);
      if (typeof win.scrollTo === "function") win.scrollTo(0, 0);
    });
    // Filters start folded on narrow screens; a checked value inside "Show more" stays visible.
    const filterBox = doc.getElementById("papers-filter-box");
    if (filterBox && typeof win.matchMedia === "function" && win.matchMedia("(max-width: 860px)").matches) {
      const anyChecked = GROUPS.some((g) => asList(state[g]).length > 0);
      if (!anyChecked) filterBox.removeAttribute("open");
    }
    for (const inp of rootEl.querySelectorAll('.filter-more input[type="checkbox"]')) {
      if (inp.checked && inp.closest) {
        const d = inp.closest("details");
        if (d) d.setAttribute("open", "");
      }
    }

    return {
      getState: function () { return state; },
      setState: function (next) { state = Object.assign({}, state, next); syncControlsFromState(); applyAndSyncUrl(true); }
    };
  }

  const api = {
    GROUPS,
    GROUP_TITLES,
    buildVocabIndex,
    parseIdentifier,
    extractRequestIdentifier,
    requestIssueUrl,
    queryTokens,
    filterSearchIndex,
    parseSearchParams,
    buildSearchParams,
    countFigurePanels,
    formatPanelsSentence,
    isEntryNew,
    downloadsHoverTitle,
    entryVoteCounts,
    votesHoverTitle,
    renderResults,
    initPapersPage
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (typeof globalThis !== "undefined") {
    globalThis.RunPapersSearch = api;
  }
  if (typeof document !== "undefined" && typeof window !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", function () { initPapersPage(document, window); });
    } else {
      initPapersPage(document, window);
    }
  }
})();
"""


def _esc(val):
    return html.escape(str(val if val is not None else ""))


def _format_panels_sentence(panels):
    clean = [str(p).strip() for p in (panels or []) if p and str(p).strip()]
    if not clean:
        return ""
    if len(clean) == 1:
        return f"Reproduces {clean[0]}."
    if len(clean) == 2:
        return f"Reproduces {clean[0]} and {clean[1]}."
    return f"Reproduces {', '.join(clean[:-1])} and {clean[-1]}."


def _entry_is_new(entry):
    if not isinstance(entry, dict):
        return False
    u = entry.get("usage")
    if isinstance(u, dict) and isinstance(u.get("is_new"), bool):
        return u["is_new"]
    if isinstance(entry.get("is_new"), bool):
        return entry["is_new"]
    rel_raw = ((u or {}).get("first_released") if isinstance(u, dict) else None) or entry.get("published_at")
    if not rel_raw:
        return False
    try:
        rel_date = datetime.date.fromisoformat(str(rel_raw).strip()[:10])
        as_of_raw = (u or {}).get("as_of") if isinstance(u, dict) else None
        ref_date = (
            datetime.date.fromisoformat(str(as_of_raw).strip()[:10])
            if as_of_raw
            else datetime.datetime.now(datetime.timezone.utc).date()
        )
        delta = (ref_date - rel_date).days
        return 0 <= delta <= 7
    except ValueError:
        return False


def _entry_public_usage(entry):
    u = entry.get("usage") if isinstance(entry, dict) and isinstance(entry.get("usage"), dict) else {}
    people = int(u.get("people_views", u.get("human_views", 0)) or 0)
    agents = int(u.get("agent_views", 0) or 0)
    bd_raw = u.get("downloads_breakdown") if isinstance(u.get("downloads_breakdown"), dict) else {}
    rp_get = int(bd_raw.get("rp_get", 0) or 0)
    zenodo = int(bd_raw.get("zenodo", 0) or 0)
    hf = int(bd_raw.get("huggingface", 0) or 0)
    gh = int(bd_raw.get("github", 0) or 0)
    downloads = int(u["downloads"] or 0) if ("downloads" in u and u.get("downloads") is not None) else (rp_get + zenodo + hf + gh)
    return {
        "people_views": people,
        "agent_views": agents,
        "downloads": downloads,
        "downloads_breakdown": {
            "rp_get": rp_get,
            "zenodo": zenodo,
            "huggingface": hf,
            "github": gh,
        },
    }


def _downloads_hover_text(u):
    bd = u.get("downloads_breakdown") or {}
    return (
        f"Downloads: {int(bd.get('rp_get', 0)):,} via rp get, "
        f"{int(bd.get('zenodo', 0)):,} on Zenodo, "
        f"{int(bd.get('huggingface', 0)):,} on Hugging Face, "
        f"{int(bd.get('github', 0)):,} on GitHub releases"
    )


_VOCAB_CACHE = {}


def _voc(voc=None):
    if voc is not None:
        return voc
    if "v" not in _VOCAB_CACHE:
        _VOCAB_CACHE["v"] = vocab.load()
    return _VOCAB_CACHE["v"]


# Order tags are shown in on compact rows: what was studied, how, then where.
ROW_TAG_GROUPS = ("species", "data_type", "tissue_cell", "disease")
ROW_TAG_LIMIT = 5
FILTER_SHOWN = 6


def tag_href(group, label, prefix="./", voc=None):
    """Link for one tag: the papers list filtered to it (available and requested papers alike)."""
    slug = _voc(voc).resolve_slug(group, label) or str(label).strip().lower()
    return f"{prefix}?{group}={_esc(slug)}"


def _byline_text(entry):
    who = (entry.get("first_author") or "").strip()
    where = " ".join(str(x) for x in (entry.get("journal"), entry.get("year")) if x)
    return ", ".join(x for x in ((who + " et al.") if who else "", where) if x)


def _citation_html(entry, links=False):
    """`First author et al., Journal Year`, plus short DOI and PubMed links on rows that have no page of their own."""
    parts = [_esc(_byline_text(entry))] if _byline_text(entry) else []
    if links:
        parts.append(f'<a href="{_esc(ids.doi_url(entry["doi"]))}" rel="noopener">DOI</a>')
        if entry.get("pmid"):
            parts.append(f'<a href="{_esc(ids.pubmed_url(entry["pmid"]))}" rel="noopener">PubMed</a>')
    return f'<p class="paper-cite">{" · ".join(parts)}</p>' if parts else ""


def row_tags(tags):
    """[(group, label)] for a compact row: no Collection, no "None (healthy donors)"."""
    tags = vocab.normalize_tags(tags)
    out = []
    for g in ROW_TAG_GROUPS:
        for lbl in tags.get(g) or []:
            if g == "disease" and lbl.startswith("None"):
                continue
            out.append((g, lbl))
    return out


def _tags_html(tags, prefix="./", limit=ROW_TAG_LIMIT, voc=None):
    items = row_tags(tags)
    if not items:
        return ""
    shown = items[:limit] if limit else items
    lis = "".join(
        f'<li><a class="tag" href="{tag_href(g, lbl, prefix, voc)}" title="{_esc(vocab.GROUP_TITLES[g])}: {_esc(lbl)}">{_esc(lbl)}</a></li>'
        for g, lbl in shown
    )
    extra = len(items) - len(shown)
    more = f'<li class="tag-more">+{extra} more</li>' if extra > 0 else ""
    return f'<ul class="tags" aria-label="Tags">{lis}{more}</ul>'


def _panel_count(entry):
    from . import figures as figures_mod
    return figures_mod.count_panel_strings(entry.get("panels") or [])


def _available_row_html(entry, href_prefix="./", about_prefix="../about/", tag_prefix="./"):
    new_flag = ' <span class="flag-new">New</span>' if _entry_is_new(entry) else ""
    n = _panel_count(entry)
    side = (
        f'<div class="paper-side"><span class="panel-count"><b>{n}</b>{"figure panel" if n == 1 else "figure panels"}</span></div>'
        if n else ""
    )
    return (
        f'<article class="paper-row" data-doi="{_esc(entry["doi"])}" data-status="available">'
        f'<h3 class="paper-title"><a href="{_esc(href_prefix)}{_esc(entry["slug"])}/">{_esc(entry["title"])}</a>{new_flag}</h3>'
        f'{_citation_html(entry)}'
        f'{_tags_html(entry.get("tags"), tag_prefix)}'
        f'{side}'
        f'</article>'
    )


def _entry_vote_counts(entry):
    if not isinstance(entry, dict):
        return 0, 0, 0
    if "website_votes" in entry or "github_votes" in entry:
        wv = max(0, int(entry.get("website_votes") or 0))
        gv = max(0, int(entry.get("github_votes") or 0))
        return wv, gv, wv + gv
    gv = max(0, int(entry.get("votes") or 0))
    return 0, gv, gv


def _votes_hover_text(wv, gv):
    return f"{int(wv):,} on runpapers.com, {int(gv):,} on GitHub"


def vote_word(votes):
    return "1 vote" if votes == 1 else f"{votes:,} votes"


def _requested_row_html(entry, repo, tag_prefix="./", show_tags=True):
    """One requested paper: title, byline with DOI/PubMed links, tags, and the vote count with a Vote button.
    Without JavaScript the button is hidden and "Vote on GitHub" shows instead."""
    wv, gv, votes = _entry_vote_counts(entry)
    vote_hover = _votes_hover_text(wv, gv)
    st = requests_log.normalize_public_status_key(entry.get("status"))
    if st == "available":
        href = entry.get("page_href") or f"/{ids.page_path(entry['doi'])}/"
        return (
            f'<article class="paper-row paper-row-requested" data-doi="{_esc(entry["doi"])}" data-status="available">'
            f'<h3 class="paper-title"><a href="{_esc(href)}">{_esc(entry["title"])}</a></h3>'
            f'{_citation_html(entry)}'
            f'{_tags_html(entry.get("tags"), tag_prefix) if show_tags else ""}'
            f'<div class="paper-side"><span class="status-tag">Available</span>'
            f'<span class="req-status" title="{_esc(vote_hover)}">{_esc(vote_word(votes))}</span></div>'
            f'</article>'
        )
    if st == "in_progress":
        status_lbl = "In progress"
        status_txt = vote_word(votes)
        note = entry.get("status_reason") or ""
        badge = '<span class="status-tag">In progress</span>'
    elif st == "not_possible":
        reason = entry.get("status_reason")
        status_lbl = f"Not possible: {reason}" if reason else "Not possible"
        status_txt = "Not possible"
        note = f"Not possible: {reason}" if reason else ""
        badge = ""
    else:
        st = "requested"
        status_lbl = "Requested"
        status_txt = vote_word(votes)
        note = ""
        badge = ""
    issue = entry.get("issue_url") or requests_log.issue_url(repo, entry["doi"])
    votable = st not in ("available", "not_possible")
    status_attrs = (
        f' data-vote-status-doi="{_esc(entry["doi"])}" data-status-kind="{_esc(st)}" '
        f'data-status-label="{_esc(status_lbl)}" data-website-votes="{wv}" data-github-votes="{gv}"'
    )
    vote_btn_html = (
        f'<button type="button" class="btn-vote" data-vote-doi="{_esc(entry["doi"])}" '
        f'data-website-votes="{wv}" data-github-votes="{gv}" data-fallback-href="{_esc(issue)}" '
        f'aria-label="Vote for {_esc(entry["title"])}">Vote</button>'
        if votable else ""
    )
    action = (
        f'<a class="vote-link" href="{_esc(issue)}" rel="noopener">Vote on GitHub</a>' if votable
        else f'<a class="vote-link details-link" href="{_esc(issue)}" rel="noopener">Details</a>'
    )
    feedback_html = '<span class="vote-feedback" role="status" aria-live="polite"></span>' if votable else ""
    note_html = f'<p class="paper-note">{_esc(note)}</p>' if note else ""
    return (
        f'<article class="paper-row paper-row-requested" data-doi="{_esc(entry["doi"])}" data-status="{_esc(st)}">'
        f'<h3 class="paper-title">{_esc(entry["title"])}</h3>'
        f'{_citation_html(entry, links=True)}'
        f'{note_html}'
        f'{_tags_html(entry.get("tags"), tag_prefix) if show_tags else ""}'
        f'<div class="paper-side">{badge}<span class="req-status"{status_attrs} title="{_esc(vote_hover)}">{_esc(status_txt)}</span>'
        f'{vote_btn_html}{action}</div>'
        f'{feedback_html}'
        f'</article>'
    )


def papers_body_html(search_index, repo="runpapers/runpapers"):
    """Render the `<main>` body for `/papers/index.html` with full server-side rows and inline JSON."""
    initial = search.filter_search_index(search_index)
    entries = initial["entries"]
    counts = initial["counts"]
    vocab_map = search_index.get("vocab") or {}

    avail = [e for e in entries if e.get("status") == "available"]
    rest = [e for e in entries if e.get("status") != "available"]

    filter_groups_html = []
    for g in vocab.GROUPS:
        terms = vocab_map.get(g) or []
        # Most-used values first; values no paper has yet stay in the page (for the script) but hidden.
        ranked = sorted(terms, key=lambda t: (-counts.get(g, {}).get(t["slug"], 0), t["label"].lower()))
        opts = []
        for t in ranked:
            slug = t["slug"]
            lbl = t["label"]
            cnt = counts.get(g, {}).get(slug, 0)
            zero_cls = " zero" if cnt == 0 else ""
            opts.append(
                f'<label class="filter-opt{zero_cls}">'
                f'<span class="filter-opt-left">'
                f'<input type="checkbox" form="papers-form" name="{_esc(g)}" value="{_esc(slug)}" data-group="{_esc(g)}" data-slug="{_esc(slug)}">'
                f'<span>{_esc(lbl)}</span></span>'
                f'<span class="filter-count" data-count-for="{_esc(g)}:{_esc(slug)}">{cnt}</span>'
                f'</label>'
            )
        nonzero = sum(1 for t in ranked if counts.get(g, {}).get(t["slug"], 0))
        if not nonzero:
            continue
        head, tail = opts[:FILTER_SHOWN], opts[FILTER_SHOWN:]
        n_more = max(0, nonzero - FILTER_SHOWN)
        more_html = (
            f'<details class="filter-more"><summary>Show {n_more} more</summary>{"".join(tail)}</details>'
            if n_more else "".join(tail)
        )
        filter_groups_html.append(
            f'<fieldset class="filter-group">'
            f'<legend class="filter-legend">{_esc(vocab.GROUP_TITLES[g])}</legend>'
            f'<div class="filter-list">{"".join(head)}{more_html}</div>'
            f'</fieldset>'
        )

    rows_html = []
    if not entries:
        req_url = requests_log.issue_url(repo)
        gh_new_issue = f"https://github.com/{repo}/issues/new"
        rows_html.append(
            f'<div class="zero-box">'
            f'<p class="zero-msg">No papers are listed yet. Request a paper below — papers with the most votes are built first.</p>'
            f'<form class="rp-intake-form" data-rp-form="request" data-repo="{_esc(repo)}" '
            f'data-fallback-href="{_esc(req_url)}" action="{_esc(gh_new_issue)}" method="get">'
            f'<input type="hidden" name="template" value="request-paper.yml">'
            f'<input type="hidden" name="labels" value="request">'
            f'<input type="hidden" name="title" value="Paper request:">'
            f'<div class="form-field">'
            f'<label for="papers-req-query">DOI, PMID, or paper title</label>'
            f'<input id="papers-req-query" name="doi" type="text" maxlength="300" required autocomplete="off" '
            f'placeholder="10.1038/... or PMID or paper title">'
            f'</div>'
            f'<div class="form-field">'
            f'<label for="papers-req-why">Why this paper? (optional)</label>'
            f'<textarea id="papers-req-why" name="why" rows="2" maxlength="500" '
            f'placeholder="Which figure or biological question do you want to explore?"></textarea>'
            f'</div>'
            f'<p class="form-help">No account or email needed — please don\'t include email addresses.</p>'
            f'<div class="turnstile-slot" data-turnstile-slot></div>'
            f'<div class="form-actions">'
            f'<button type="submit" class="btn-primary form-submit">Request paper</button>'
            f'<a class="btn-request" href="{_esc(req_url)}" rel="noopener">Request on GitHub</a>'
            f'</div>'
            f'<div class="form-status" role="status" aria-live="polite"></div>'
            f'</form>'
            f'</div>'
        )
    else:
        if avail:
            rows_html.append(f'<h2 class="papers-section-title">Available <span class="mut">{len(avail)}</span></h2>')
        for e in avail:
            rows_html.append(_available_row_html(e))
        if rest:
            rows_html.append(f'<h2 class="papers-section-title">Requested <span class="mut">{len(rest)}</span></h2>')
            for e in rest:
                rows_html.append(_requested_row_html(e, repo))

    a_part = "1 available paper" if len(avail) == 1 else f"{len(avail)} available papers"
    r_part = "1 requested paper" if len(rest) == 1 else f"{len(rest)} requested papers"
    summary_txt = f"{a_part}, {r_part}"

    safe_json = (
        json.dumps(search_index, separators=(",", ":"))
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )

    return (
        f'<div id="papers-app" data-repo="{_esc(repo)}">'
        f'<header class="page-head"><h1>Papers</h1>'
        f'<p class="lead">Papers your AI agent can reproduce from the original data, and papers people have asked for.</p></header>'
        f'<form id="papers-form" class="papers-bar" method="get" action="" role="search">'
        f'<input id="papers-q" class="papers-q" type="search" name="q" '
        f'placeholder="Title, author, DOI, PMID, species, tissue or data type" aria-label="Search papers">'
        f'<label class="papers-sort-wrap" for="papers-sort">Sort '
        f'<select id="papers-sort" class="papers-sort" name="sort">'
        f'<option value="most_used" selected>Most used</option>'
        f'<option value="newest">Newest</option>'
        f'<option value="title">Title</option>'
        f'</select></label>'
        f'<button type="submit" class="papers-submit">Search</button>'
        f'</form>'
        f'<div class="papers-meta-bar">'
        f'<span id="papers-summary" aria-live="polite">{_esc(summary_txt)}</span>'
        f'<button type="button" id="papers-clear" class="papers-clear" hidden>Clear search and filters</button>'
        f'</div>'
        f'<div class="papers-layout">'
        f'<aside class="papers-filters" aria-label="Filter papers by tag"><details id="papers-filter-box" open>'
        f'<summary class="filters-summary">Filters</summary>{"".join(filter_groups_html)}</details></aside>'
        f'<section id="papers-results" class="papers-main" aria-label="Matching papers">{"".join(rows_html)}</section>'
        f'</div>'
        f'<script id="rp-search-data" type="application/json">{safe_json}</script>'
        f'</div>'
    )


def papers_md(search_index, base, install="uvx runpapers", repo="runpapers/runpapers"):
    """Markdown twin `/papers/index.md` for AI agents (zero stage, badge, or tier strings)."""
    entries = search_index.get("entries") or []
    avail = [e for e in entries if e.get("status") == "available"]
    rest = [e for e in entries if e.get("status") != "available"]
    lines = [
        "# Papers · RunPapers",
        "",
        "Published papers your own AI agent can run: reproduce the figures from the original data, then ask your own question.",
        "",
        f"- Machine-readable search index: `{base}/papers/search.json`",
        f"- CLI search: `{install} search \"<query>\" --species <slug> --tissue-cell <slug> --data-type <slug> --disease <slug> --collection <slug> --json`",
        "",
        f"## Available packs ({len(avail)})",
        "",
    ]
    if avail:
        for e in avail:
            new_txt = " · New" if _entry_is_new(e) else ""
            pmid_txt = f" · PMID {e['pmid']}" if e.get("pmid") else ""
            tag_list = [lbl for g in vocab.GROUPS for lbl in (e.get("tags") or {}).get(g, [])]
            tag_txt = f" · Tags: {', '.join(tag_list)}" if tag_list else ""
            panels_txt = _format_panels_sentence(e.get("panels"))
            p_part = f" {panels_txt}" if panels_txt else ""
            u = _entry_public_usage(e)
            usage_txt = f" · {u['people_views']:,} views by people, {u['agent_views']:,} by AI agents, {u['downloads']:,} downloads"
            lines.append(
                f"- **[{e['title']}]({base}/papers/{e['slug']}/index.md)**{new_txt} — "
                f"{e.get('first_author', '')} et al., *{e.get('journal', '')}* {e.get('year', '')} · "
                f"DOI {e['doi']}{pmid_txt}.{p_part}{tag_txt}{usage_txt}"
            )
    else:
        lines.append("- No packs available yet.")

    if rest:
        lines += ["", f"## Requested and upcoming papers ({len(rest)})", ""]
        for e in rest:
            pmid_txt = f" · PMID {e['pmid']}" if e.get("pmid") else ""
            _, _, votes = _entry_vote_counts(e)
            vote_word = "1 vote" if votes == 1 else f"{votes:,} votes"
            st = requests_log.normalize_public_status_key(e.get("status"))
            if st == "in_progress":
                st_txt = f"In progress, {vote_word}" if votes > 0 else "In progress"
                if e.get("status_reason"):
                    safe_r = re.sub(r"([\\\[\]*_`~])", r"\\\1", html.escape(" ".join(str(e["status_reason"]).split()), quote=False))
                    st_txt += f" — {safe_r}"
            elif st == "not_possible":
                st_txt = f"Not possible: {e['status_reason']}" if e.get("status_reason") else "Not possible"
            else:
                st_txt = f"Requested, {vote_word}"
            issue = e.get("issue_url") or requests_log.issue_url(repo, e["doi"])
            au = f"{e['first_author']} et al., " if e.get("first_author") else ""
            jn = f"*{e['journal']}* {e.get('year', '')} · " if e.get("journal") else ""
            lines.append(
                f"- **{e['title']}** — {au}{jn}DOI {e['doi']}{pmid_txt} · {st_txt} · [Vote on GitHub]({issue})"
            )
    return "\n".join(lines) + "\n"
