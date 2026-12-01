"""The static website, generated from the registry. Every page has a machine twin (`index.md`), plus `llms.txt`,
`index.json`, `robots.txt`, `sitemap.xml`, and a per-paper `AGENT.md` that a user's agent follows. No server code:
any static host works."""
import datetime
import hashlib
import html
import http.server
import json
import os
import re
import shutil
import urllib.parse
from functools import partial
from pathlib import Path

from . import DEFAULT_BASE, __version__, ids, papers_page, requests_log, search, stats, vocab
from .recipes import check_tolerance, format_expected
from .registry import read_json, sha256_file
from .requests_log import closed_not_planned_issues
from .requests_log import in_progress_github_issues
from .requests_log import issue_url as requests_issue_url
from .requests_log import normalize_public_status_key
from .requests_log import normalize_votes_map
from .requests_log import summary as requests_summary
from .verify import PUBLIC_TARGETS, _measured_mem_gb, _measured_minutes, fits_ci, now, record, resources, status
from .workspace import shipped

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REPO_BRAND_DIR = _REPO_ROOT / "brand"
_REPO_SKILL_MD = _REPO_ROOT / "skills" / "runpapers" / "SKILL.md"
_PKG_SKILL_MD = Path(__file__).resolve().parent / "_skills" / "runpapers" / "SKILL.md"


def _default_skill_md_path(reg_root=None):
    if reg_root is not None:
        reg_skill = Path(reg_root) / "skills" / "runpapers" / "SKILL.md"
        if reg_skill.is_file():
            return reg_skill
    if (_REPO_ROOT / "pyproject.toml").is_file() and _REPO_SKILL_MD.is_file():
        return _REPO_SKILL_MD
    if _PKG_SKILL_MD.is_file():
        return _PKG_SKILL_MD
    return None

ONE_SENTENCE = (
    "RunPapers turns published papers into packs your own AI agent can run: "
    "it reproduces the figures from the original data, then answers your questions."
)

SPDX_LICENSE_URLS = {
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC-BY-NC-4.0": "https://creativecommons.org/licenses/by-nc/4.0/",
    "CC-BY-NC-ND-4.0": "https://creativecommons.org/licenses/by-nc-nd/4.0/",
    "CC-BY-SA-4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
    "CC0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "MIT": "https://opensource.org/licenses/MIT",
}

FALLBACK_TOKENS_CSS = """/* RunPapers colour and type tokens. */
:root {
  --rp-hematoxylin: #2A2C6B;
  --rp-eosin: #D9466F;
  --rp-eosin-ink: #C2335E;
  --rp-eosin-bright: #FF6B93;
  --rp-eosin-wash: #FCEEF2;
  --rp-slide: #F7F7FB;
  --rp-coverslip: #E3E2EE;
  --rp-counterstain: #5D5A85;
  --rp-font-sans: "IBM Plex Sans", -apple-system, "Segoe UI", Roboto, sans-serif;
  --rp-font-serif: "Source Serif 4", Georgia, serif;
  --rp-font-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root {
    --rp-hematoxylin: #ECEBF7;
    --rp-slide: #14152E;
    --rp-coverslip: #34366A;
    --rp-counterstain: #A9A6CF;
    --rp-eosin-ink: #FF7FA3;
    --rp-eosin-wash: #2A1F3F;
    --rp-eosin: #FF6B93;
  }
}
"""

_LATIN1_RANGE = (
    "U+0020-007E,U+00A0-00FF,U+0131,U+0152-0153,U+02C6,U+02DA,U+02DC,"
    "U+2013-2014,U+2018-201A,U+201C-201E,U+2020-2022,U+2026,U+2030,"
    "U+2039-203A,U+2044,U+20AC,U+2122,U+2212,U+FB01-FB02"
)
_SERIF_EXT_RANGE = (
    "U+0100-0130,U+0132-0151,U+0154-024F,U+0370-03FF,U+2000-2012,"
    "U+2015-2017,U+201B,U+201F,U+2023-2025,U+2027-202F,U+2031-2038,"
    "U+203B-2043,U+2045-206F,U+2190,U+2192,U+2206,U+221E,U+2248,U+2264-2265,U+2713"
)

FONT_FACES_CSS = f"""
@font-face{{font-family:"IBM Plex Sans";src:url("assets/fonts/IBMPlexSans-Var-Roman-Latin1.woff2") format("woff2");font-weight:100 700;font-style:normal;font-display:swap;unicode-range:{_LATIN1_RANGE}}}
@font-face{{font-family:"IBM Plex Sans";src:url("assets/fonts/IBMPlexSans-Var-Roman-Greek.woff2") format("woff2");font-weight:100 700;font-style:normal;font-display:swap;unicode-range:U+0370-03FF}}
@font-face{{font-family:"IBM Plex Sans";src:url("assets/fonts/IBMPlexSans-Var-Italic-Latin1.woff2") format("woff2");font-weight:100 700;font-style:italic;font-display:swap;unicode-range:{_LATIN1_RANGE}}}
@font-face{{font-family:"Source Serif 4";src:url("assets/fonts/SourceSerif4-Var-Roman-Latin1.woff2") format("woff2");font-weight:400 600;font-style:normal;font-display:swap;unicode-range:{_LATIN1_RANGE}}}
@font-face{{font-family:"Source Serif 4";src:url("assets/fonts/SourceSerif4-Var-Roman-LatinExt.woff2") format("woff2");font-weight:400 600;font-style:normal;font-display:swap;unicode-range:{_SERIF_EXT_RANGE}}}
"""

CSS = """
:root{
  --rp-surface:#FFFFFF;
  --rp-btn-bg:var(--rp-eosin-ink);
  --rp-btn-fg:#FFFFFF;
  --rp-tab-bg:var(--rp-hematoxylin);
  --rp-tab-fg:#FFFFFF;
}
@media (prefers-color-scheme: dark){
  :root{
    --rp-surface:#1B1D3C;
    --rp-btn-bg:var(--rp-eosin-ink);
    --rp-btn-fg:#14152E;
    --rp-tab-bg:var(--rp-hematoxylin);
    --rp-tab-fg:#14152E;
  }
}
*{box-sizing:border-box}
html{max-width:100%}
body{margin:0;max-width:100%;background:var(--rp-slide);color:var(--rp-hematoxylin);font:400 17px/1.6 var(--rp-font-sans);overflow-wrap:break-word}
a{color:var(--rp-eosin-ink);text-decoration:none}
a:hover{text-decoration:underline}
a:focus-visible,button:focus-visible,input:focus-visible,textarea:focus-visible,select:focus-visible,summary:focus-visible{outline:3px solid var(--rp-eosin);outline-offset:2px}
.wrap{max-width:1000px;margin:0 auto;padding:0 20px}
header.site-header{background:var(--rp-surface);border-bottom:1px solid var(--rp-coverslip)}
header.site-header .wrap{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px 20px;min-height:64px;padding-top:10px;padding-bottom:10px}
.brand-link{display:inline-flex;align-items:center;padding:4px 0;text-decoration:none}
.brand-link:hover{text-decoration:none}
.brand-pic{display:inline-flex;align-items:center}
.brand-logo{display:block;height:30px;width:auto}
nav.site-nav{display:flex;flex-wrap:wrap;align-items:center;gap:6px 18px}
nav.site-nav a{color:var(--rp-counterstain);font-size:15.5px;font-weight:500;padding:4px 0}
nav.site-nav a:hover,nav.site-nav a[aria-current="page"]{color:var(--rp-hematoxylin);text-decoration:none}
nav.site-nav a[aria-current="page"]{font-weight:700;border-bottom:2px solid var(--rp-eosin)}
main.wrap{padding-top:28px;padding-bottom:44px}
h1{font:700 2.15rem/1.18 var(--rp-font-sans);letter-spacing:-.015em;margin:8px 0 12px;color:var(--rp-hematoxylin)}
h1.paper-h1{font:400 2.05rem/1.24 var(--rp-font-serif);font-optical-sizing:auto;letter-spacing:-.005em;margin:6px 0 10px}
h2{font:700 1.32rem/1.3 var(--rp-font-sans);margin:34px 0 10px;padding-top:16px;border-top:1px solid var(--rp-coverslip);color:var(--rp-hematoxylin)}
h2.no-rule{border-top:0;padding-top:0}
h3{font:700 1.08rem/1.35 var(--rp-font-sans);margin:20px 0 6px;color:var(--rp-hematoxylin)}
p,ul,ol{max-width:72ch}
p{margin:0 0 14px}
ul,ol{margin:0 0 16px;padding-left:22px}
li{margin:0 0 6px}
.mut{color:var(--rp-counterstain)}
.small{font-size:.88rem;line-height:1.5}
.hero{padding:14px 0 8px}
.hero h1{font-size:clamp(1.85rem,4.2vw,2.65rem);line-height:1.14;margin:0 0 12px;max-width:24ch}
.hero-lead{font-size:1.08rem;line-height:1.55;color:var(--rp-counterstain);max-width:64ch;margin:0 0 20px}
.home-search{display:flex;flex-wrap:wrap;gap:10px;max-width:720px;margin:0 0 26px}
.home-search input{flex:1 1 240px;min-width:0;padding:12px 14px;border:1px solid var(--rp-coverslip);border-radius:10px;background:var(--rp-surface);color:var(--rp-hematoxylin);font:400 16px/1.35 var(--rp-font-sans)}
.btn-primary{display:inline-flex;align-items:center;justify-content:center;background:var(--rp-btn-bg);color:var(--rp-btn-fg);border:0;border-radius:9px;padding:10px 16px;font:700 15px/1.3 var(--rp-font-sans);cursor:pointer;text-decoration:none}
.btn-primary:hover{text-decoration:none;opacity:.92;color:var(--rp-btn-fg)}
.btn-secondary{display:inline-flex;align-items:center;justify-content:center;background:var(--rp-surface);color:var(--rp-eosin-ink);border:1px solid var(--rp-coverslip);border-radius:9px;padding:9px 15px;font:600 14.5px/1.3 var(--rp-font-sans);text-decoration:none}
.btn-secondary:hover{text-decoration:none;border-color:var(--rp-eosin-ink)}
ol.steps{list-style:none;padding:0;margin:18px 0 12px;max-width:none;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
ol.steps li{margin:0;background:var(--rp-surface);border:1px solid var(--rp-coverslip);border-radius:12px;padding:16px 18px;display:flex;flex-direction:column;gap:6px}
.step-num{display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;border-radius:999px;background:var(--rp-eosin-wash);color:var(--rp-hematoxylin);font:700 13.5px/1 var(--rp-font-sans)}
.step-body{font-size:15.5px;line-height:1.48;color:var(--rp-hematoxylin)}
.cards-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:18px 0;max-width:none}
.info-card{background:var(--rp-surface);border:1px solid var(--rp-coverslip);border-radius:12px;padding:16px 18px;font-size:15px;line-height:1.5}
.info-card b{display:block;margin-bottom:4px;color:var(--rp-hematoxylin)}
.callout{background:var(--rp-eosin-wash);border:1px solid var(--rp-coverslip);border-radius:12px;padding:18px 20px;margin:28px 0 8px;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px 20px}
.callout p{margin:0;color:var(--rp-hematoxylin);font-size:15.5px;max-width:56ch}
.callout-actions{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.empty-panel{background:var(--rp-surface);border:1px solid var(--rp-coverslip);border-radius:12px;padding:20px 22px;margin:12px 0;max-width:760px}
.empty-panel p{margin:0 0 8px}
.empty-panel p:last-child{margin-bottom:0}
.note{background:var(--rp-eosin-wash);border-left:3px solid var(--rp-eosin);border-radius:8px;padding:12px 15px;margin:12px 0;font-size:15px;max-width:76ch}
.paper-meta{font-size:15px;color:var(--rp-counterstain);margin:0 0 8px;max-width:none}
.authors-collapse{display:inline-block;margin:0 0 6px}
.authors-collapse summary{cursor:pointer;color:var(--rp-counterstain);font-size:15px}
.prompt-wrap{background:var(--rp-eosin-wash);border:1px solid var(--rp-coverslip);border-radius:12px;padding:16px 18px;margin:12px 0;max-width:820px}
.prompt-bar{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px 12px;margin:0 0 10px}
.tabs{display:flex;flex-wrap:wrap;gap:6px}
.tabs button{border:1px solid var(--rp-coverslip);background:var(--rp-surface);color:var(--rp-hematoxylin);border-radius:8px;padding:5px 11px;font:600 13.5px/1.3 var(--rp-font-sans);cursor:pointer}
.tabs button.on{background:var(--rp-tab-bg);color:var(--rp-tab-fg);border-color:var(--rp-tab-bg)}
.copy{background:var(--rp-btn-bg);color:var(--rp-btn-fg);border:0;border-radius:8px;padding:7px 14px;font:700 13.5px/1.3 var(--rp-font-sans);cursor:pointer}
.prompt-how{font-size:13.5px;color:var(--rp-counterstain);margin:0 0 10px;max-width:none}
.prompt{margin:0;background:var(--rp-surface);color:var(--rp-hematoxylin);border:1px solid var(--rp-coverslip);border-radius:9px;padding:14px 16px;font:400 15px/1.55 var(--rp-font-sans);white-space:pre-wrap;overflow-wrap:anywhere}
.tscroll{overflow-x:auto;max-width:100%;margin:10px 0;background:var(--rp-surface);border:1px solid var(--rp-coverslip);border-radius:10px}
table{border-collapse:collapse;width:100%;font-size:14.5px}
td,th{border-bottom:1px solid var(--rp-coverslip);padding:9px 11px;text-align:left;vertical-align:top}
tr:last-child td{border-bottom:0}
th{font-weight:700;color:var(--rp-hematoxylin);background:var(--rp-slide);font-size:13.5px}
tr.data-src th{background:var(--rp-eosin-wash);font-size:13px}
table.t-tbl td:first-child{font:500 .88em/1.4 var(--rp-font-mono);overflow-wrap:anywhere;word-break:break-word}
.figs{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,280px),1fr));gap:14px;margin:12px 0}
.figs figure{margin:0}
.figs figcaption{font-size:.88rem;line-height:1.5;color:var(--rp-counterstain)}
.figs img{width:100%;height:auto;border:1px solid var(--rp-coverslip);border-radius:8px;background:#FFFFFF}
.pill{display:inline-block;font-size:12px;font-weight:600;padding:2px 8px;border-radius:999px;background:var(--rp-slide);color:var(--rp-hematoxylin);border:1px solid var(--rp-coverslip);white-space:nowrap}
.pill.hpc{background:var(--rp-eosin-wash)}
details.targets{background:var(--rp-surface);border:1px solid var(--rp-coverslip);border-radius:10px;padding:9px 13px;margin:8px 0}
details.targets summary{cursor:pointer;font-size:14.5px}
.q-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin:12px 0}
.q-box{background:var(--rp-surface);border:1px solid var(--rp-coverslip);border-radius:12px;padding:16px 18px;min-width:0}
.q-box h3{margin:0 0 8px}
.q-box ul{margin:0;padding-left:20px}
.tag-groups{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,200px),1fr));gap:10px 16px;margin:10px 0}
.tag-group-row{font-size:14px}
.tag-group-row b{display:block;font-size:12.5px;color:var(--rp-counterstain);margin-bottom:4px}
code{font:500 .88em/1.4 var(--rp-font-mono);background:var(--rp-surface);border:1px solid var(--rp-coverslip);padding:1px 5px;border-radius:5px;overflow-wrap:anywhere;word-break:break-word}
.status-legend{display:flex;flex-wrap:wrap;gap:6px;margin:14px 0 18px;max-width:none;padding:0;list-style:none}
.status-legend li{margin:0;font-size:13px;padding:3px 10px;border-radius:999px;background:var(--rp-surface);border:1px solid var(--rp-coverslip);color:var(--rp-counterstain)}
.req-list{display:flex;flex-direction:column;gap:10px;margin:14px 0}
.comments-section{margin:24px 0 12px}
.comment-list{display:flex;flex-direction:column;gap:10px;margin:12px 0;max-width:76ch}
.comment-card{background:var(--rp-surface);border:1px solid var(--rp-coverslip);border-radius:10px;padding:12px 15px}
.comment-meta{font-size:13px;color:var(--rp-counterstain);margin:0 0 6px}
.comment-body{font-size:15px;line-height:1.55;color:var(--rp-hematoxylin);margin:0;white-space:pre-line;overflow-wrap:anywhere}
footer.site-footer{margin-top:44px;border-top:1px solid var(--rp-coverslip);background:var(--rp-surface);color:var(--rp-counterstain);font-size:13.5px;line-height:1.55}
footer.site-footer .wrap{padding-top:22px;padding-bottom:28px;display:flex;flex-direction:column;gap:6px}
footer.site-footer p{margin:0;max-width:none}
.footer-links{display:flex;flex-wrap:wrap;gap:4px 14px}
@media(max-width:760px){
  ol.steps,.cards-grid,.q-grid{grid-template-columns:1fr}
  .wrap{padding:0 16px}
  main.wrap{padding-top:20px;padding-bottom:32px}
  h1{font-size:1.75rem}
  h1.paper-h1{font-size:1.65rem}
}
"""

SITE_JS = """/* Minimal progressive enhancement for prompt copying and agent-tab instructions. */
function cp(id, b) {
  var el = document.getElementById(id);
  if (!el || !navigator.clipboard) return;
  navigator.clipboard.writeText(el.innerText || el.textContent || "");
  var orig = b.getAttribute("data-label") || "Copy prompt";
  b.textContent = "Copied";
  setTimeout(function () { b.textContent = orig; }, 1600);
}
function tab(btn) {
  document.querySelectorAll(".tabs button").forEach(function (x) {
    x.classList.remove("on");
    x.setAttribute("aria-selected", "false");
  });
  btn.classList.add("on");
  btn.setAttribute("aria-selected", "true");
  var how = document.getElementById("how");
  if (how) how.textContent = btn.dataset.how || "";
}
"""

FORMS_CSS = """
.sr-only{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}
.btn-vote{display:none}
.js-forms .btn-vote{display:inline-flex;align-items:center;justify-content:center;min-height:44px;min-width:72px;padding:8px 14px;border-radius:9px;border:1px solid var(--rp-eosin-ink);background:var(--rp-surface);color:var(--rp-eosin-ink);font:700 14px/1.2 var(--rp-font-sans);cursor:pointer}
.js-forms .btn-vote:hover:not(:disabled){background:var(--rp-eosin-wash)}
.js-forms .btn-vote:disabled,.js-forms .btn-vote.voted{background:var(--rp-eosin-wash);color:var(--rp-hematoxylin);border-color:var(--rp-coverslip);cursor:default}
.vote-feedback{font-size:13.5px;color:var(--rp-hematoxylin);line-height:1.45}
.pack-feedback{display:none}
.js-forms .pack-feedback{display:flex;flex-wrap:wrap;align-items:center;gap:8px 10px;margin:20px 0 6px}
.fb-q{font-weight:600}
.btn-fb{min-height:44px;min-width:64px;padding:8px 12px;border-radius:9px;border:1px solid var(--rp-coverslip);background:var(--rp-surface);color:inherit;font:600 14px/1.2 var(--rp-font-sans);cursor:pointer}
.btn-fb:hover:not(:disabled){border-color:var(--rp-eosin-ink)}
.btn-fb[aria-pressed="true"]{border-color:var(--rp-eosin-ink);background:var(--rp-eosin-wash)}
.btn-fb:disabled{cursor:default}
.fb-status{font-size:13.5px;color:var(--rp-hematoxylin)}
.fb-status:empty{display:none}
.vote-feedback a,.form-status a{color:var(--rp-eosin-ink);text-decoration:underline;font-weight:600}
.vote-feedback:empty,.form-status:empty,.turnstile-slot:empty{display:none;margin:0}
.intake-box{background:var(--rp-surface);border:1px solid var(--rp-coverslip);border-radius:12px;padding:18px 20px;margin:18px 0 22px;max-width:760px;min-width:0}
.intake-box h2{margin:0 0 6px;padding-top:0;border-top:0;font-size:1.2rem}
.intake-lead{margin:0 0 14px;color:var(--rp-counterstain);font-size:15px}
.rp-intake-form{display:flex;flex-direction:column;gap:12px;max-width:100%;min-width:0;margin:0}
.zero-box .rp-intake-form{margin-top:12px}
.form-field{display:flex;flex-direction:column;gap:5px;min-width:0}
.form-field label{font:600 14.5px/1.35 var(--rp-font-sans);color:var(--rp-hematoxylin)}
.rp-intake-form input[type="text"],.rp-intake-form textarea{width:100%;max-width:100%;min-width:0;padding:10px 12px;border:1px solid var(--rp-coverslip);border-radius:9px;background:var(--rp-slide);color:var(--rp-hematoxylin);font:400 16px/1.45 var(--rp-font-sans)}
.rp-intake-form textarea{resize:vertical;min-height:84px}
.form-help{margin:0;color:var(--rp-counterstain);font-size:13.5px;line-height:1.45}
.intake-kind-group{border:0;padding:0;margin:0;display:flex;flex-wrap:wrap;gap:8px;min-width:0}
.kind-pill{display:inline-flex;align-items:center;gap:8px;min-height:44px;padding:8px 14px;border:1px solid var(--rp-coverslip);border-radius:9px;background:var(--rp-slide);color:var(--rp-hematoxylin);font:600 14.5px/1.25 var(--rp-font-sans);cursor:pointer}
.kind-pill input[type="radio"]{margin:0;width:16px;height:16px;accent-color:var(--rp-eosin-ink);flex:0 0 auto}
.kind-pill.on,.kind-pill:has(input:checked){background:var(--rp-eosin-wash);border-color:var(--rp-eosin-ink)}
.kind-pill:focus-within{outline:3px solid var(--rp-eosin);outline-offset:2px}
.turnstile-slot{max-width:100%;overflow-x:auto;margin:2px 0}
.form-actions{display:flex;flex-wrap:wrap;align-items:center;gap:10px 16px;margin-top:2px}
.rp-intake-form .form-submit{min-height:44px;padding:10px 18px;font-size:15px}
.form-actions .btn-request,.form-actions .btn-secondary,.form-gh-fallback{min-height:44px;display:inline-flex;align-items:center}
.form-gh-fallback{font-size:14px;font-weight:600;color:var(--rp-eosin-ink)}
.form-status{padding:11px 14px;border-radius:9px;background:var(--rp-eosin-wash);border-left:3px solid var(--rp-eosin);color:var(--rp-hematoxylin);font-size:14.5px;line-height:1.5;overflow-wrap:anywhere}
@media(max-width:760px){
  .intake-box,.zero-box{padding:16px}
}
"""

FORMS_JS = r"""/* Self-hosted progressive enhancement for no-sign-in votes, paper requests, comments, and problem reports. */
(function () {
  "use strict";

  const TURNSTILE_SRC = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
  const FALLBACK_PREFIX = "Verification is unavailable right now — please try again later, or ";
  const COMMENT_OK_TEXT = "Thank you — your comment is posted below.";
  const PROBLEM_OK_TEXT = "Thank you — our maintainers check every problem report.";

  function normalizeDoiKey(raw) {
    const clean = String(raw || "")
      .trim()
      .replace(/^https?:\/\/(?:dx\.)?doi\.org\//i, "")
      .replace(/^doi:\s*/i, "")
      .replace(/[.,;:)\]]+$/, "")
      .trim()
      .toLowerCase();
    return /^10\.\d{4,9}\/\S+$/.test(clean) ? clean : "";
  }

  function formatVotesHover(wv, gv) {
    const w = Math.max(0, Math.floor(Number(wv) || 0));
    const g = Math.max(0, Math.floor(Number(gv) || 0));
    return w.toLocaleString("en-US") + " on runpapers.com, " + g.toLocaleString("en-US") + " on GitHub";
  }

  function formatStatusWithVotes(statusLabel, statusKind, totalVotes) {
    const v = Math.max(0, Math.floor(Number(totalVotes) || 0));
    const voteWord = v === 1 ? "1 vote" : v.toLocaleString("en-US") + " votes";
    const kind = String(statusKind || "requested");
    const lbl = String(statusLabel || "Requested");
    if (kind === "not_possible" || kind === "available") return lbl;
    if (kind === "requested" || kind === "planned") return "Requested, " + voteWord;
    return v > 0 ? lbl + ", " + voteWord : lbl;
  }

  function buildGithubRequestHref(repo, rawQuery, rawWhy) {
    const ghRepo = String(repo || "runpapers/runpapers").trim() || "runpapers/runpapers";
    const q = String(rawQuery || "").trim();
    const why = String(rawWhy || "").trim();
    const doiMatch = q.match(/10\.\d{4,9}\/[^\s<>",;)\]]+/i);
    const pmidMatch = q.match(/^(?:https?:\/\/pubmed\.ncbi\.nlm\.nih\.gov\/|pmid:\s*)?(\d{5,9})\/?$/i);
    const ident = doiMatch ? doiMatch[0].toLowerCase() : (pmidMatch ? pmidMatch[1] : "");
    const params = new URLSearchParams();
    params.set("template", "request-paper.yml");
    params.set("labels", "request");
    params.set("title", ident ? "Paper request: " + ident : "Paper request:");
    if (ident) {
      params.set("doi", ident);
      if (why) params.set("why", why);
    } else {
      const combinedWhy = [q, why].filter(Boolean).join(" — ");
      if (combinedWhy) params.set("why", combinedWhy);
    }
    return "https://github.com/" + ghRepo + "/issues/new?" + params.toString();
  }

  function buildGithubProblemHref(repo, doi) {
    const ghRepo = String(repo || "runpapers/runpapers").trim() || "runpapers/runpapers";
    const d = String(doi || "").trim();
    const params = new URLSearchParams();
    params.set("template", "pack-problem.yml");
    params.set("title", "Pack problem: " + d);
    if (d) params.set("doi", d);
    return "https://github.com/" + ghRepo + "/issues/new?" + params.toString();
  }

  function clearNode(node) {
    if (!node) return;
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function setStatusText(statusEl, text) {
    if (!statusEl) return;
    clearNode(statusEl);
    statusEl.textContent = String(text || "");
  }

  function renderTurnstileFallback(doc, statusEl, fallbackHref) {
    if (!statusEl) return;
    clearNode(statusEl);
    statusEl.appendChild(doc.createTextNode(FALLBACK_PREFIX));
    const link = doc.createElement("a");
    link.setAttribute("href", String(fallbackHref || "https://github.com/runpapers/runpapers/issues"));
    link.setAttribute("rel", "noopener");
    link.textContent = "use GitHub";
    statusEl.appendChild(link);
    statusEl.appendChild(doc.createTextNode("."));
  }

  function initFormsPage(doc, win, options) {
    if (!doc || !doc.documentElement || !win) return null;
    const opts = options || {};
    doc.documentElement.classList.add("js-forms");

    const bodyEl = doc.body || doc.querySelector("body");
    const defaultRepo = (bodyEl && bodyEl.getAttribute && bodyEl.getAttribute("data-repo")) || "runpapers/runpapers";
    let sitekey = String(
      opts.turnstileSitekey !== undefined
        ? opts.turnstileSitekey
        : ((bodyEl && bodyEl.getAttribute && bodyEl.getAttribute("data-turnstile-sitekey")) || "")
    ).trim();

    const fetchFn = opts.fetch || (typeof win.fetch === "function" ? win.fetch.bind(win) : null);
    const scriptTimeoutMs = typeof opts.scriptTimeoutMs === "number" ? opts.scriptTimeoutMs : 10000;
    const tokenTimeoutMs = typeof opts.tokenTimeoutMs === "number" ? opts.tokenTimeoutMs : 15000;

    const liveWebsiteVotes = new Map();
    const votedToday = new Set();
    doc.__rpFormsState = { liveWebsiteVotes, votedToday };

    let publicCountsPromise = null;
    let turnstileScriptPromise = null;

    function updateRowVoteDom(doiKey, nextWebsiteVotes, markVoted) {
      const d = normalizeDoiKey(doiKey);
      if (!d) return;
      if (typeof nextWebsiteVotes === "number" && !Number.isNaN(nextWebsiteVotes)) {
        liveWebsiteVotes.set(d, Math.max(0, Math.floor(nextWebsiteVotes)));
      }
      if (markVoted) votedToday.add(d);

      const pills = doc.querySelectorAll('[data-vote-status-doi]');
      for (const pill of pills) {
        if (normalizeDoiKey(pill.getAttribute("data-vote-status-doi")) !== d) continue;
        const staticWv = Math.max(0, Math.floor(Number(pill.getAttribute("data-website-votes") || 0)));
        const gv = Math.max(0, Math.floor(Number(pill.getAttribute("data-github-votes") || 0)));
        const wv = liveWebsiteVotes.has(d) ? Math.max(staticWv, liveWebsiteVotes.get(d)) : staticWv;
        pill.setAttribute("data-website-votes", String(wv));
        const kind = pill.getAttribute("data-status-kind") || "requested";
        const lbl = pill.getAttribute("data-status-label") || "Requested";
        pill.textContent = formatStatusWithVotes(lbl, kind, wv + gv);
        pill.setAttribute("title", formatVotesHover(wv, gv));
      }

      const btns = doc.querySelectorAll(".btn-vote");
      for (const btn of btns) {
        if (normalizeDoiKey(btn.getAttribute("data-vote-doi")) !== d) continue;
        const staticWv = Math.max(0, Math.floor(Number(btn.getAttribute("data-website-votes") || 0)));
        const wv = liveWebsiteVotes.has(d) ? Math.max(staticWv, liveWebsiteVotes.get(d)) : staticWv;
        btn.setAttribute("data-website-votes", String(wv));
        if (votedToday.has(d)) {
          btn.disabled = true;
          btn.classList.add("voted");
          btn.textContent = "Voted today";
        }
      }
    }

    // Requests and comments show the moment they are made (the PI, 2026-11-30): added from the Worker's snapshot, or
    // from the reply to the visitor's own submission, until the next site build lists them.
    function mk(tag, cls, attrs, text) {
      const n = doc.createElement(tag);
      if (cls) n.className = cls;
      for (const k in attrs || {}) n.setAttribute(k, attrs[k]);
      if (text !== undefined) n.appendChild(doc.createTextNode(String(text)));
      return n;
    }

    function insertRequestRow(r) {
      const d = normalizeDoiKey(r && r.doi), title = String((r && r.title) || "").trim();
      if (!d || !title) return;
      for (const el of doc.querySelectorAll("[data-doi]")) if (normalizeDoiKey(el.getAttribute("data-doi")) === d) return;
      let list = doc.querySelector(".req-list");
      const empty = doc.querySelector(".empty-panel");
      if (!list && empty && empty.parentNode) {
        list = mk("div", "req-list");
        empty.parentNode.insertBefore(list, empty);
        empty.parentNode.removeChild(empty);
      }
      if (!list) return;
      const wv = Math.max(0, Math.floor(Number(r.website_votes) || 0)), issue = String(r.github_issue_url || "");
      const gh = issue.startsWith("https://github.com/"), pmid = String(r.pmid || "");
      const art = mk("article", "paper-row paper-row-requested", { "data-doi": d, "data-status": "requested" });
      const tl = mk("div", "paper-title-line");
      tl.appendChild(mk("span", "paper-title", {}, title));
      art.appendChild(tl);
      const bits = [r.first_author && r.first_author + " et al.", [r.journal, r.year].filter(Boolean).join(" ")].filter(Boolean);
      const cite = mk("div", "paper-cite", {}, (bits.length ? bits.join(", ") + " · " : "") + "DOI ");
      cite.appendChild(mk("a", "", { href: "https://doi.org/" + d, rel: "noopener" }, d));
      if (/^\d+$/.test(pmid)) {
        cite.appendChild(doc.createTextNode(" · PMID "));
        cite.appendChild(mk("a", "", { href: "https://pubmed.ncbi.nlm.nih.gov/" + pmid + "/", rel: "noopener" }, pmid));
      }
      art.appendChild(cite);
      const line = mk("div", "paper-req-line");
      line.appendChild(mk("span", "req-status", { "data-vote-status-doi": d, "data-status-kind": "requested",
        "data-status-label": "Requested", "data-website-votes": wv, "data-github-votes": 0 }));
      line.appendChild(mk("button", "btn-vote", { type: "button", "data-vote-doi": d, "data-website-votes": wv,
        "data-github-votes": 0, "aria-label": "Vote for " + title }, "Vote"));
      if (gh) line.appendChild(mk("a", "vote-link", { href: issue, rel: "noopener" }, "Vote on GitHub"));
      line.appendChild(mk("span", "vote-feedback", { role: "status", "aria-live": "polite" }));
      art.appendChild(line);
      let before = null;
      for (const row of list.children || []) {
        const pill = row.querySelector && row.querySelector("[data-vote-status-doi]");
        const v = pill ? Number(pill.getAttribute("data-website-votes") || 0) + Number(pill.getAttribute("data-github-votes") || 0) : 0;
        if (v < wv) { before = row; break; }
      }
      if (before) list.insertBefore(art, before);
      else list.appendChild(art);
      updateRowVoteDom(d, wv, false);
    }

    function insertCommentCard(rawDoi, c) {
      const sec = doc.querySelector("[data-comments-doi]");
      const id = String((c && c.id) || ""), body = String((c && c.body) || "").trim();
      if (!sec || normalizeDoiKey(sec.getAttribute("data-comments-doi")) !== normalizeDoiKey(rawDoi)) return;
      if (!/^[0-9a-f]{6,32}$/.test(id) || !body) return;
      for (const el of sec.querySelectorAll(".comment-card")) if (el.getAttribute("data-comment-id") === id) return;
      const card = mk("article", "comment-card", { "data-comment-id": id });
      const meta = mk("div", "comment-meta");
      if (c.name) {
        meta.appendChild(mk("b", "", {}, String(c.name)));
        meta.appendChild(doc.createTextNode(" · "));
      }
      const date = String(c.created_date || "").slice(0, 10);
      meta.appendChild(mk("time", "", { datetime: date }, date));
      card.appendChild(meta);
      card.appendChild(mk("p", "comment-body", {}, body));
      sec.querySelector(".comment-list").appendChild(card);
      sec.removeAttribute("hidden");
    }

    function setFeedbackCounts(rawDoi, counts) {
      const sec = doc.querySelector("[data-feedback-doi]");
      if (!sec || !counts || normalizeDoiKey(sec.getAttribute("data-feedback-doi")) !== normalizeDoiKey(rawDoi)) return;
      for (const n of sec.querySelectorAll("[data-fb-count]")) {
        const v = Math.floor(Number(counts[n.getAttribute("data-fb-count")]));
        if (v >= 0) n.textContent = String(v);
      }
    }

    // "Did this pack work for you?": one thumbs up or down per reader per paper per day; a thumbs down opens the
    // problem box below so the reader can say what went wrong.
    function handleFeedbackClick(btn) {
      const sec = btn.closest ? btn.closest("[data-feedback-doi]") : null;
      if (!sec || btn.disabled) return Promise.resolve();
      const doi = normalizeDoiKey(sec.getAttribute("data-feedback-doi"));
      const value = btn.getAttribute("data-feedback-value") === "down" ? "down" : "up";
      const status = sec.querySelector(".fb-status");
      const btns = sec.querySelectorAll(".btn-fb");
      for (const b of btns) b.disabled = true;
      setStatusText(status, "");
      return acquireTurnstileToken(sec.querySelector("[data-turnstile-slot]")).then(function (tokRes) {
        if (!tokRes.ok) {
          for (const b of btns) b.disabled = false;
          setStatusText(status, "Could not check that you are a person right now — please try again.");
          return;
        }
        return postJson("/_rp/api/feedback", { doi, value, turnstile_token: tokRes.token }).then(function (res) {
          const d = res.data || {};
          if (!(res.ok && d.ok)) {
            for (const b of btns) b.disabled = false;
            setStatusText(status, d.error || "Could not record that right now — please try again.");
            return;
          }
          setFeedbackCounts(doi, d);
          btn.setAttribute("aria-pressed", "true");
          if (value === "down") {
            const form = doc.querySelector('form[data-rp-form="comment"]');
            if (form) {
              syncCommentKindUi(form, "problem");
              const box = form.querySelector('textarea[name="body"]');
              if (box && typeof box.focus === "function") box.focus();
            }
          }
          setStatusText(status, d.counted
            ? (value === "up" ? "Thank you." : "Thank you — please tell us below what went wrong.")
            : "Already counted today.");
        });
      });
    }

    function applyLiveCountsPayload(payload) {
      if (!payload || typeof payload !== "object") return;
      if (payload.feedback && typeof payload.feedback === "object") {
        for (const [rawDoi, counts] of Object.entries(payload.feedback)) setFeedbackCounts(rawDoi, counts);
      }
      if (Array.isArray(payload.requests)) {
        for (const r of payload.requests) insertRequestRow(r);
      }
      if (payload.approved_comments && typeof payload.approved_comments === "object") {
        for (const [rawDoi, items] of Object.entries(payload.approved_comments)) {
          if (Array.isArray(items)) for (const c of items) insertCommentCard(rawDoi, c);
        }
      }
      if (typeof payload.turnstile_sitekey === "string" && payload.turnstile_sitekey.trim() && !sitekey) {
        sitekey = payload.turnstile_sitekey.trim();
      }
      if (payload.votes && typeof payload.votes === "object") {
        for (const [rawDoi, rawVal] of Object.entries(payload.votes)) {
          const d = normalizeDoiKey(rawDoi);
          if (!d) continue;
          const wv = Math.max(0, Math.floor(Number(rawVal) || 0));
          updateRowVoteDom(d, wv, false);
        }
      }
    }

    function fetchPublicCounts() {
      if (publicCountsPromise) return publicCountsPromise;
      if (typeof fetchFn !== "function") return Promise.resolve(null);
      publicCountsPromise = Promise.resolve()
        .then(function () {
          return fetchFn("/_rp/api/public-counts", {
            method: "GET",
            headers: { Accept: "application/json" }
          });
        })
        .then(function (resp) {
          if (!resp || !resp.ok) return null;
          return resp.json();
        })
        .then(function (data) {
          applyLiveCountsPayload(data);
          return data;
        })
        .catch(function () {
          publicCountsPromise = null;
          return null;
        });
      return publicCountsPromise;
    }

    function ensureSitekey() {
      if (sitekey) return Promise.resolve(sitekey);
      return fetchPublicCounts().then(function () {
        return sitekey;
      });
    }

    function loadTurnstileScript() {
      if (win.turnstile && typeof win.turnstile.render === "function") {
        return Promise.resolve(win.turnstile);
      }
      if (turnstileScriptPromise) return turnstileScriptPromise;
      turnstileScriptPromise = new Promise(function (resolve) {
        let settled = false;
        const script = doc.createElement("script");
        script.setAttribute("src", TURNSTILE_SRC);
        script.setAttribute("async", "");
        script.setAttribute("defer", "");
        script.setAttribute("data-rp-turnstile", "1");

        const timer = setTimeout(function () {
          finish(null);
        }, scriptTimeoutMs);
        if (timer && typeof timer.unref === "function") timer.unref();

        function finish(tsObj) {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          if (!tsObj) {
            turnstileScriptPromise = null;
            if (script.parentNode && typeof script.parentNode.removeChild === "function") {
              try { script.parentNode.removeChild(script); } catch (_e) {}
            }
          }
          resolve(tsObj);
        }

        script.onload = function () {
          const ts = win.turnstile && typeof win.turnstile.render === "function" ? win.turnstile : null;
          finish(ts);
        };
        script.onerror = function () {
          finish(null);
        };
        if (typeof script.addEventListener === "function") {
          script.addEventListener("load", script.onload);
          script.addEventListener("error", script.onerror);
        }

        const parent = doc.head || doc.querySelector("head") || doc.documentElement;
        parent.appendChild(script);
      });
      return turnstileScriptPromise;
    }

    function preloadTurnstile() {
      return ensureSitekey()
        .then(function (key) {
          if (!key) return null;
          return loadTurnstileScript();
        })
        .catch(function () {
          return null;
        });
    }

    function acquireTurnstileToken(slotEl) {
      return ensureSitekey().then(function (key) {
        if (!key) return { ok: false, reason: "missing_sitekey" };
        return loadTurnstileScript().then(function (ts) {
          if (!ts || typeof ts.render !== "function") {
            return { ok: false, reason: "script_unavailable" };
          }
          const container = slotEl || doc.createElement("div");
          clearNode(container);
          return new Promise(function (resolve) {
            let settled = false;
            let widgetId = null;
            const timer = setTimeout(function () {
              finish({ ok: false, reason: "timeout" });
            }, tokenTimeoutMs);
            if (timer && typeof timer.unref === "function") timer.unref();

            function finish(result) {
              if (settled) return;
              settled = true;
              clearTimeout(timer);
              if (widgetId !== null && widgetId !== undefined && typeof ts.remove === "function") {
                try { ts.remove(widgetId); } catch (_e) {}
              }
              clearNode(container);
              resolve(result);
            }

            try {
              widgetId = ts.render(container, {
                sitekey: key,
                theme: "auto",
                appearance: "interaction-only",
                callback: function (tok) {
                  const cleanTok = String(tok || "").trim();
                  if (cleanTok) finish({ ok: true, token: cleanTok });
                  else finish({ ok: false, reason: "empty_token" });
                },
                "error-callback": function () {
                  finish({ ok: false, reason: "turnstile_error" });
                },
                "expired-callback": function () {
                  finish({ ok: false, reason: "turnstile_expired" });
                }
              });
            } catch (_err) {
              finish({ ok: false, reason: "render_exception" });
            }
          });
        });
      });
    }

    function syncCommentKindUi(formEl, forceKind) {
      if (!formEl) return;
      const radios = formEl.querySelectorAll('input[type="radio"][name="kind"]');
      if (forceKind) {
        for (const r of radios) {
          r.checked = r.value === forceKind;
        }
      }
      let activeKind = "comment";
      for (const r of radios) {
        if (r.checked) activeKind = r.value;
        const pill = r.closest ? r.closest(".kind-pill") : r.parentNode;
        if (pill && pill.classList) {
          pill.classList.toggle("on", Boolean(r.checked));
        }
      }
      const submitBtn = formEl.querySelector(".form-submit");
      if (submitBtn && !submitBtn.disabled) {
        submitBtn.textContent = activeKind === "problem" ? "Send problem report" : "Post comment";
      }
    }

    function syncFromHash() {
      const h = String((win.location && win.location.hash) || "");
      if (h === "#report-problem") {
        const forms = doc.querySelectorAll('form[data-rp-form="comment"]');
        for (const f of forms) syncCommentKindUi(f, "problem");
      }
    }

    function postJson(urlPath, payload) {
      if (typeof fetchFn !== "function") {
        return Promise.resolve({ status: 0, data: null });
      }
      return Promise.resolve()
        .then(function () {
          return fetchFn(urlPath, {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              Accept: "application/json"
            },
            body: JSON.stringify(payload)
          });
        })
        .then(function (resp) {
          return Promise.resolve()
            .then(function () { return resp.json(); })
            .then(function (data) { return { status: resp.status || 0, ok: Boolean(resp.ok), data }; })
            .catch(function () { return { status: resp.status || 0, ok: false, data: null }; });
        })
        .catch(function () {
          return { status: 0, ok: false, data: null };
        });
    }

    function handleVoteClick(btn) {
      if (!btn || btn.disabled) return Promise.resolve();
      const doi = normalizeDoiKey(btn.getAttribute("data-vote-doi"));
      const fallbackHref = btn.getAttribute("data-fallback-href") || buildGithubRequestHref(defaultRepo, doi, "");
      const row = btn.closest ? btn.closest(".paper-row-requested, .paper-row") : btn.parentNode;
      const feedbackEl = row ? row.querySelector(".vote-feedback") : null;
      let slotEl = row ? row.querySelector("[data-turnstile-slot]") : null;
      if (!slotEl && row) {
        slotEl = doc.createElement("div");
        slotEl.className = "turnstile-slot";
        slotEl.setAttribute("data-turnstile-slot", "");
        row.appendChild(slotEl);
      }

      btn.disabled = true;
      btn.setAttribute("aria-busy", "true");
      btn.textContent = "Voting…";
      setStatusText(feedbackEl, "");

      return acquireTurnstileToken(slotEl).then(function (tokRes) {
        if (!tokRes.ok) {
          btn.disabled = false;
          btn.removeAttribute("aria-busy");
          btn.textContent = "Vote";
          renderTurnstileFallback(doc, feedbackEl, fallbackHref);
          return;
        }
        return postJson("/_rp/api/vote", { doi, turnstile_token: tokRes.token }).then(function (res) {
          btn.removeAttribute("aria-busy");
          if (res.ok && res.data && res.data.ok) {
            updateRowVoteDom(doi, res.data.website_votes, true);
            setStatusText(
              feedbackEl,
              res.data.already_voted ? "Already counted today." : "Vote counted — thank you."
            );
            return;
          }
          btn.disabled = false;
          btn.textContent = "Vote";
          if (res.status === 0 || res.status >= 500) {
            renderTurnstileFallback(doc, feedbackEl, fallbackHref);
          } else {
            setStatusText(
              feedbackEl,
              (res.data && res.data.error) || "Could not record vote right now — please try again or use GitHub."
            );
          }
        });
      });
    }

    function handleRequestSubmit(formEl) {
      const repo = formEl.getAttribute("data-repo") || defaultRepo;
      const qInput = formEl.querySelector('input[name="query"], input[name="doi"]');
      const whyInput = formEl.querySelector('textarea[name="why"]');
      const submitBtn = formEl.querySelector('button[type="submit"]');
      const statusEl = formEl.querySelector(".form-status");
      const slotEl = formEl.querySelector("[data-turnstile-slot]");

      const query = String((qInput && qInput.value) || "").trim();
      const why = String((whyInput && whyInput.value) || "").trim();
      const fallbackHref = buildGithubRequestHref(repo, query, why);

      if (!query) {
        setStatusText(statusEl, "Please enter a DOI, PMID, or paper title.");
        return Promise.resolve();
      }

      const origLabel = (submitBtn && submitBtn.textContent) || "Request paper";
      if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.setAttribute("aria-busy", "true");
        submitBtn.textContent = "Checking…";
      }
      setStatusText(statusEl, "");

      return acquireTurnstileToken(slotEl).then(function (tokRes) {
        if (!tokRes.ok) {
          if (submitBtn) {
            submitBtn.disabled = false;
            submitBtn.removeAttribute("aria-busy");
            submitBtn.textContent = origLabel;
          }
          renderTurnstileFallback(doc, statusEl, fallbackHref);
          return;
        }
        return postJson("/_rp/api/request", {
          query,
          why,
          turnstile_token: tokRes.token
        }).then(function (res) {
          if (submitBtn) {
            submitBtn.disabled = false;
            submitBtn.removeAttribute("aria-busy");
            submitBtn.textContent = origLabel;
          }
          if (res.ok && res.data && res.data.ok) {
            const d = res.data;
            if (d.mode === "already_available") {
              clearNode(statusEl);
              statusEl.appendChild(
                doc.createTextNode("Good news — “" + (d.title || d.doi) + "” is already available on RunPapers: ")
              );
              const link = doc.createElement("a");
              link.setAttribute("href", String(d.url || ("/papers/" + String(d.doi || "").replace(/[^a-z0-9]+/gi, "-").toLowerCase() + "/")));
              link.textContent = "open the paper pack";
              statusEl.appendChild(link);
              statusEl.appendChild(doc.createTextNode("."));
              return;
            }
            if (d.mode === "voted_existing") {
              updateRowVoteDom(d.doi, d.website_votes, true);
              clearNode(statusEl);
              const msg = d.already_voted
                ? "“" + (d.title || d.doi) + "” (DOI " + d.doi + ") is already requested — your vote was already counted today."
                : "“" + (d.title || d.doi) + "” (DOI " + d.doi + ") is already requested — we added your vote.";
              statusEl.appendChild(doc.createTextNode(msg));
              if (d.github_issue_url && String(d.github_issue_url).startsWith("https://github.com/")) {
                statusEl.appendChild(doc.createTextNode(" "));
                const ghLink = doc.createElement("a");
                ghLink.setAttribute("href", String(d.github_issue_url));
                ghLink.setAttribute("rel", "noopener");
                ghLink.textContent = "Follow on GitHub";
                statusEl.appendChild(ghLink);
                statusEl.appendChild(doc.createTextNode("."));
              }
              return;
            }
            insertRequestRow(d);
            updateRowVoteDom(d.doi, d.website_votes, true);
            if (qInput) qInput.value = "";
            if (whyInput) whyInput.value = "";
            setStatusText(
              statusEl,
              "Thank you — we recorded your request and vote for “" + (d.title || d.doi) + "” (DOI " + d.doi + "). Papers with the most votes are built first."
            );
            return;
          }
          if (res.status === 0 || res.status === 503) {
            renderTurnstileFallback(doc, statusEl, fallbackHref);
            return;
          }
          setStatusText(
            statusEl,
            (res.data && res.data.error) || "Could not submit your request right now — please try again or use GitHub."
          );
        });
      });
    }

    function handleCommentSubmit(formEl) {
      const repo = formEl.getAttribute("data-repo") || defaultRepo;
      const doi = formEl.getAttribute("data-doi") || "";
      const nameInput = formEl.querySelector('input[name="name"]');
      const bodyInput = formEl.querySelector('textarea[name="body"]');
      const submitBtn = formEl.querySelector('button[type="submit"]');
      const statusEl = formEl.querySelector(".form-status");
      const slotEl = formEl.querySelector("[data-turnstile-slot]");

      let kind = "comment";
      for (const r of formEl.querySelectorAll('input[type="radio"][name="kind"]')) {
        if (r.checked) kind = r.value;
      }

      const name = String((nameInput && nameInput.value) || "").trim();
      const messageBody = String((bodyInput && bodyInput.value) || "").trim();
      const fallbackHref = formEl.getAttribute("data-fallback-href") || buildGithubProblemHref(repo, doi);

      if (!messageBody) {
        setStatusText(statusEl, "Please enter a message before submitting.");
        return Promise.resolve();
      }

      const origLabel = (submitBtn && submitBtn.textContent) || (kind === "problem" ? "Send problem report" : "Post comment");
      if (submitBtn) {
        submitBtn.disabled = true;
        submitBtn.setAttribute("aria-busy", "true");
        submitBtn.textContent = "Sending…";
      }
      setStatusText(statusEl, "");

      return acquireTurnstileToken(slotEl).then(function (tokRes) {
        if (!tokRes.ok) {
          if (submitBtn) {
            submitBtn.disabled = false;
            submitBtn.removeAttribute("aria-busy");
            submitBtn.textContent = origLabel;
          }
          renderTurnstileFallback(doc, statusEl, fallbackHref);
          return;
        }
        return postJson("/_rp/api/comment", {
          doi,
          kind,
          name,
          body: messageBody,
          turnstile_token: tokRes.token
        }).then(function (res) {
          if (submitBtn) {
            submitBtn.disabled = false;
            submitBtn.removeAttribute("aria-busy");
            submitBtn.textContent = origLabel;
          }
          if (res.ok && res.data && res.data.ok) {
            if (bodyInput) bodyInput.value = "";
            if (res.data.visible) insertCommentCard(res.data.doi, res.data);
            setStatusText(statusEl, kind === "problem" ? PROBLEM_OK_TEXT : COMMENT_OK_TEXT);
            return;
          }
          if (res.status === 0 || res.status >= 500) {
            renderTurnstileFallback(doc, statusEl, fallbackHref);
            return;
          }
          setStatusText(
            statusEl,
            (res.data && res.data.error) || "Could not send your message right now — please try again or use GitHub."
          );
        });
      });
    }

    // Delegated listeners so dynamically rendered /papers/ rows and zero-results forms work automatically.
    const rootTarget = doc.documentElement;

    rootTarget.addEventListener("focusin", function (ev) {
      const t = ev.target;
      if (!t || !t.closest) return;
      if (t.closest("[data-rp-form]") || t.closest(".btn-vote") || t.closest(".btn-fb")) {
        preloadTurnstile();
      }
    });

    // "Or request on GitHub" carries what the visitor typed, so the issue opens with the DOI in its title and form.
    function syncGithubRequestLink(formEl) {
      const link = formEl.querySelector("a[data-gh-request]");
      if (!link) return;
      const qInput = formEl.querySelector('input[name="query"], input[name="doi"]');
      const whyInput = formEl.querySelector('textarea[name="why"]');
      link.setAttribute("href", buildGithubRequestHref(
        formEl.getAttribute("data-repo") || defaultRepo,
        String((qInput && qInput.value) || "").trim(),
        String((whyInput && whyInput.value) || "").trim(),
      ));
    }

    rootTarget.addEventListener("input", function (ev) {
      const t = ev.target;
      const formEl = t && t.closest ? t.closest('form[data-rp-form="request"]') : null;
      if (formEl) syncGithubRequestLink(formEl);
    });

    rootTarget.addEventListener("change", function (ev) {
      const t = ev.target;
      if (!t || !t.closest) return;
      if (t.tagName === "INPUT" && t.getAttribute("name") === "kind") {
        const formEl = t.closest('form[data-rp-form="comment"]');
        if (formEl) syncCommentKindUi(formEl);
      }
    });

    rootTarget.addEventListener("click", function (ev) {
      const t = ev.target;
      if (!t || !t.closest) return;
      const problemLink = t.closest('[data-select-kind="problem"]');
      if (problemLink) {
        const formEl = doc.querySelector('form[data-rp-form="comment"]');
        if (formEl) {
          syncCommentKindUi(formEl, "problem");
          const msgBox = formEl.querySelector('textarea[name="body"]');
          if (msgBox && typeof msgBox.focus === "function") msgBox.focus();
        }
        return;
      }
      const fbBtn = t.closest(".btn-fb");
      if (fbBtn) {
        if (typeof ev.preventDefault === "function") ev.preventDefault();
        handleFeedbackClick(fbBtn);
        return;
      }
      const voteBtn = t.closest(".btn-vote");
      if (voteBtn) {
        if (typeof ev.preventDefault === "function") ev.preventDefault();
        handleVoteClick(voteBtn);
      }
    });

    rootTarget.addEventListener("submit", function (ev) {
      const t = ev.target;
      const formEl = t && t.getAttribute && t.getAttribute("data-rp-form")
        ? t
        : (t && t.closest ? t.closest("form[data-rp-form]") : null);
      if (!formEl) return;
      if (typeof ev.preventDefault === "function") ev.preventDefault();
      const formKind = formEl.getAttribute("data-rp-form");
      if (formKind === "request") {
        handleRequestSubmit(formEl);
      } else if (formKind === "comment") {
        handleCommentSubmit(formEl);
      }
    });

    if (typeof win.addEventListener === "function") {
      win.addEventListener("hashchange", syncFromHash);
    }

    for (const f of doc.querySelectorAll('form[data-rp-form="comment"]')) {
      syncCommentKindUi(f);
    }
    syncFromHash();

    // Live-refresh displayed vote counts on HTTP(S) pages that render vote rows (same-origin only, zero external scripts).
    const proto = String((win.location && win.location.protocol) || "");
    const hasVoteSurface = Boolean(
      doc.querySelector("[data-vote-status-doi]") || doc.getElementById("papers-app") || doc.querySelector("[data-comments-doi]")
    );
    if (!opts.skipAutoPublicCounts && (proto === "http:" || proto === "https:") && hasVoteSurface) {
      fetchPublicCounts();
    }

    return {
      getSitekey: function () { return sitekey; },
      ensureSitekey,
      fetchPublicCounts,
      preloadTurnstile,
      handleVoteClick,
      handleFeedbackClick,
      handleRequestSubmit,
      handleCommentSubmit,
      syncFromHash
    };
  }

  const api = {
    TURNSTILE_SRC,
    FALLBACK_PREFIX,
    COMMENT_OK_TEXT,
    PROBLEM_OK_TEXT,
    normalizeDoiKey,
    formatVotesHover,
    formatStatusWithVotes,
    buildGithubRequestHref,
    buildGithubProblemHref,
    initFormsPage
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  if (typeof globalThis !== "undefined") {
    globalThis.RunPapersForms = api;
  }
  if (typeof document !== "undefined" && typeof window !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", function () { initFormsPage(document, window); });
    } else {
      initFormsPage(document, window);
    }
  }
})();
"""

HOW = {
    "Claude Code": "Open an empty folder in a terminal, start claude, and paste the prompt below.",
    "Codex": "Open an empty folder in a terminal, start codex, and paste the prompt below.",
    "Antigravity": "Open an empty folder in Antigravity and paste the prompt into the agent panel.",
    "Other": "Use any AI agent that can read a web page and run commands on your computer (Gemini CLI, Cursor, Windsurf, goose, OpenCode).",
}

REQUEST_STATUS_LABELS = {
    "requested": "Requested",
    "in_progress": "In progress",
    "available": "Available",
    "not_possible": "Not possible",
}

GUIDE = r'''# How to use RunPapers

RunPapers turns published papers into packs your own AI agent can run. You do not need to write code: pick a paper, copy
one prompt into your AI agent in an empty folder, and watch it reproduce a figure from the original data with the
paper's numbers next to its own. Then ask it your own questions about the same data.

## What you need {#need}

- **An AI agent that can run commands on your computer**: Claude Code, Codex, Antigravity, Gemini CLI, Cursor or
  another agent that works in a folder. A chat-only website cannot download data or run figure scripts.
- **A computer or computing cluster** (macOS, Linux or Windows) with an internet connection and free disk space. Every
  paper page states how much data its figures download before you start.
- **A few minutes.** Nothing needs to be set up beforehand: if `uv` (a small, open-source Python tool manager) is not on
  your computer yet, your agent asks permission and installs it from the official installer.

## Use a paper in three steps {#steps}

1. **Find a paper.** Search on the [Papers](../papers/) page by title, DOI, PMID, gene, cell type or species, or narrow
   the list with the five tag filters (Species, Tissue/cell, Data type, Disease, Collection).
2. **Copy its prompt into your AI agent, in an empty folder.** Create a new empty folder on your computer, open your AI
   agent in that folder, and paste the copied prompt. There is nothing to fill in first: your agent asks you in one
   short message whether to run on your computer or on a computing cluster, and what question you want to explore.
3. **See the figure and the paper's numbers next to your agent's. Then ask your own question.** Your agent downloads
   only the files needed for that figure from the original public archive, checks each file's checksum, runs the figure
   script, and shows you the figure alongside a comparison table. After that, ask follow-up questions in plain English.

What your agent creates inside your folder:

- `SKILL.md`: plain-language notes on what the paper measured, how the data tables fit together, and the biological
  guardrails (such as using donors rather than individual cells as replicates).
- `data/`: links to the original files downloaded from the public archive, cached once so files are never downloaded twice.
- `recipes/`: the scripts that reproduce the paper's figures.
- `out/`: the reproduced figures and `result.json`, showing the paper's printed numbers next to your agent's numbers.
- `analyses/`: where your agent saves the scripts it writes for your own questions so you can inspect, re-run or share them.

## Ask good biological questions {#questions}

Each paper page lists questions its data can answer and questions its data cannot answer. Helpful habits when working
with your agent:

- Ask for numbers per donor or per animal, not only pooled cell counts. Donors, not cells, are the biological replicates.
- Ask your agent to save every script it writes in `analyses/` and tell you which file and column it read.
- Ask "What can't this dataset answer?" before planning follow-up experiments.
- When a paper's text and supplementary table disagree slightly with each other, the pack documents that openly so your
  agent can point it out.
- To continue another day, open your agent in the same folder; it reads `AGENTS.md` and picks up where you left off.

## Data terms, privacy and citing {#cite}

- **Original sources, original terms:** RunPapers never re-hosts scientific data. Your agent downloads files straight
  from the original public repository under that repository's terms (for example, the Allen Brain Cell Atlas is for
  noncommercial research with citation required). Every paper page states the source and links to the full terms.
- **Privacy:** RunPapers runs no model and has no server that sees your questions. Your conversation stays between you
  and your own AI agent provider.
- **How to cite:** If you publish work that uses a pack, cite the original paper first, the data repository as its terms
  require, and the permanent archived version of the RunPapers pack shown on the paper page.

## Request a paper or report a problem {#request}

- **Request or vote:** On the [Requests](../requests/) page (or when a search on [Papers](../papers/) finds no match),
  enter a DOI, PMID or paper title to request a paper, or press **Vote** on any requested paper — no account or email
  needed. You can also vote with a thumbs-up on [GitHub](https://github.com/{repo}/issues?q=label%3Arequest); website
  votes and GitHub thumbs-up count together, and papers with the most votes are built first.
- **Comment or report a problem:** Every paper page has a comment and problem box at the bottom — no sign-in or email
  needed — or you can open the [Report a problem](https://github.com/{repo}/issues/new?template=pack-problem.yml) form
  directly on GitHub with the DOI and your agent's last few messages.

## Optional: terminal commands and MCP {#power}

You never need to type commands yourself, because your agent runs them for you. If you prefer working in a terminal or
connecting an MCP client directly:

- **Download a pack:** `{install} get <DOI>` creates the paper's folder without downloading raw data up front.
- **Check data and memory needs:** `{install} needs` lists each figure recipe's download size, memory and runtime.
- **Run one figure:** `{install} run <recipe>` downloads that figure's files, checks checksums and compares numbers.
- **Connect via Model Context Protocol (MCP):** `{install} mcp` (for example, `claude mcp add runpapers -- {install} mcp`).
- **Compare several papers on one topic:** `{install} meeting "<topic>"` builds one workspace with every matching pack.
- **Plain-text files for agents:** every page has an `index.md` twin alongside [llms.txt](../llms.txt) and [index.json](../index.json).
'''

_ANCHOR_RX = re.compile(r"\s*\{#([a-z0-9-]+)\}\s*$")


def _md_link(m):
    label, url = m.group(1), m.group(2)
    rel = ' rel="noopener"' if url.startswith(("http://", "https://")) else ""
    return f'<a href="{html.escape(url)}"{rel}>{label}</a>'


def _inline(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    return re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", _md_link, s)


def md_html(md):
    """Enough Markdown for the guide: headings with {#anchors}, paragraphs, '-' and '1.' lists, inline code/bold/links."""
    out, para, items, kind = [], [], [], None

    def flush():
        nonlocal para, items, kind
        if para:
            out.append(f"<p>{_inline(' '.join(para))}</p>")
        if items:
            out.append(f"<{kind}>" + "".join(f"<li>{_inline(' '.join(i))}</li>" for i in items) + f"</{kind}>")
        para, items, kind = [], [], None

    for line in md.splitlines():
        s = line.strip()
        m = re.match(r"(#{1,3}) (.*)", s)
        if not s:
            flush()
        elif m:
            flush()
            a = _ANCHOR_RX.search(m.group(2))
            title = _ANCHOR_RX.sub("", m.group(2))
            lvl = len(m.group(1))
            out.append(f'<h{lvl}{f" id={chr(34)}{a.group(1)}{chr(34)}" if a else ""}>{_inline(title)}</h{lvl}>')
        elif re.match(r"(- |\d+\. )", s):
            k = "ul" if s.startswith("- ") else "ol"
            if para or (kind and kind != k):
                flush()
            kind = k
            items.append([re.sub(r"^(- |\d+\. )", "", s)])
        elif items and line.startswith(" "):
            items[-1].append(s)
        else:
            para.append(s)
    flush()
    return "\n".join(out)


def guide_text(install, repo):
    return GUIDE.replace("{install}", install).replace("{repo}", repo)


def guide_md(install, repo):
    return "\n".join(_ANCHOR_RX.sub("", line) for line in guide_text(install, repo).splitlines()) + "\n"


_URL_RX = re.compile(r"https?://[^\s<>()]+")


def e(s):
    return html.escape(str(s if s is not None else ""))


def fmt_bytes(n):
    n = int(n or 0)
    if n <= 0:
        return "—"
    if n >= 1_000_000_000:
        return f"{n / 1e9:.1f} GB"
    if n >= 10_000_000:
        return f"{n / 1e6:,.0f} MB"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f} MB"
    if n >= 1_000:
        return f"{n / 1e3:,.0f} KB"
    return f"{n} B"


def linkify(text):
    """Escape plain text while turning bare https:// URLs into clickable links."""
    s = str(text or "")
    out, pos = [], 0
    for m in _URL_RX.finditer(s):
        url = m.group(0).rstrip(".,;:)")
        end = m.start() + len(url)
        out.append(e(s[pos:m.start()]))
        out.append(f'<a href="{e(url)}" rel="noopener">{e(url)}</a>')
        pos = end
    out.append(e(s[pos:]))
    return "".join(out)


def _normalize_license_url(lic):
    raw = str(lic or "").strip()
    if not raw:
        return "https://creativecommons.org/licenses/by/4.0/"
    if raw.startswith(("http://", "https://")):
        return raw
    return SPDX_LICENSE_URLS.get(raw.upper(), raw)


def _copy_brand_assets(out, reg_root):
    brand_dir = (Path(reg_root) / "brand") if (Path(reg_root) / "brand").is_dir() else _REPO_BRAND_DIR
    tokens_css = FALLBACK_TOKENS_CSS
    if brand_dir.is_dir():
        tok_path = brand_dir / "color" / "tokens.css"
        if tok_path.is_file():
            tokens_css = tok_path.read_text()
        asset_map = {
            "fonts": (
                "IBMPlexSans-Var-Roman-Latin1.woff2",
                "IBMPlexSans-Var-Roman-Greek.woff2",
                "IBMPlexSans-Var-Italic-Latin1.woff2",
                "SourceSerif4-Var-Roman-Latin1.woff2",
                "SourceSerif4-Var-Roman-LatinExt.woff2",
            ),
            "logo": (
                "runpapers-logo.svg",
                "runpapers-logo-reverse.svg",
                "runpapers-mark.svg",
                "runpapers-mark-reverse.svg",
            ),
            "icons": (
                "favicon.svg",
                "favicon-32.png",
                "apple-touch-icon.png",
                "icon-192.png",
                "icon-512.png",
            ),
            "social": (
                "og-card.png",
            ),
        }
        for sub, names in asset_map.items():
            dst_dir = out / "assets" / sub
            dst_dir.mkdir(parents=True, exist_ok=True)
            for name in names:
                src_file = brand_dir / sub / name
                if src_file.is_file():
                    shutil.copy2(src_file, dst_dir / name)
    return tokens_css


def page(
    title,
    body,
    depth=0,
    desc="",
    md_twin="index.md",
    extra_scripts=(),
    active="",
    base=DEFAULT_BASE,
    repo="runpapers/runpapers",
    extra_head="",
    turnstile_sitekey="",
):
    up = "../" * depth
    home_href = up if up else "./"
    use_desc = desc or ONE_SENTENCE
    alt = f'<link rel="alternate" type="text/markdown" href="{e(md_twin)}">' if md_twin else ""
    twin_link = f'<a href="{e(md_twin)}">This page in plain text ({e(md_twin)})</a> · ' if md_twin else ""
    nav_items = [
        ("papers", f"{up}papers/", "Papers"),
        ("requests", f"{up}requests/", "Requests"),
        ("guide", f"{up}guide/", "Guide"),
        ("about", f"{up}about/", "About"),
    ]
    nav_html = "".join(
        f'<a href="{href}"{" aria-current=\"page\"" if key == active else ""}>{label}</a>'
        for key, href, label in nav_items
    )
    scripts = (f"{up}site.js", *extra_scripts)
    scripts_html = "".join(f'<script src="{e(src)}" defer></script>' for src in scripts)
    og_img = f"{base.rstrip('/')}/assets/social/og-card.png"
    head_extra = f"\n{extra_head}" if extra_head else ""
    sk_attr = f' data-turnstile-sitekey="{e(turnstile_sitekey)}"' if turnstile_sitekey else ""
    body_attrs = f' data-repo="{e(repo)}"{sk_attr}'
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(title)}</title>
<meta name="description" content="{e(use_desc)}">
<meta property="og:title" content="{e(title)}">
<meta property="og:description" content="{e(use_desc)}">
<meta property="og:type" content="website">
<meta property="og:image" content="{e(og_img)}">
<meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="{up}assets/icons/favicon.svg" type="image/svg+xml">
<link rel="icon" href="{up}assets/icons/favicon-32.png" sizes="32x32" type="image/png">
<link rel="apple-touch-icon" href="{up}assets/icons/apple-touch-icon.png">
{alt}
<link rel="stylesheet" href="{up}style.css">{head_extra}
</head>
<body{body_attrs}>
<header class="site-header"><div class="wrap">
<a class="brand-link" href="{home_href}">
<picture class="brand-pic">
<source srcset="{up}assets/logo/runpapers-logo-reverse.svg" media="(prefers-color-scheme: dark)">
<img class="brand-logo" src="{up}assets/logo/runpapers-logo.svg" width="148" height="30" alt="RunPapers">
</picture>
</a>
<nav class="site-nav" aria-label="Primary">{nav_html}</nav>
</div></header>
<main class="wrap">{body}</main>
<footer class="site-footer"><div class="wrap">
<p>RunPapers is free, open source and non-profit. We never see your questions and never run a model for you.</p>
<div class="footer-links">
<a href="{up}papers/">Papers</a>
<a href="{up}requests/">Requests</a>
<a href="{up}guide/">Guide</a>
<a href="{up}about/">About</a>
<a href="{up}about/#how-we-count">How we count</a>
<a href="https://github.com/{e(repo)}" rel="noopener">GitHub</a>
</div>
<p class="small">For AI agents: {twin_link}<a href="{up}llms.txt">llms.txt</a> · <a href="{up}index.json">index.json</a> · <a href="{up}papers/search.json">papers/search.json</a></p>
</div></footer>
{scripts_html}</body></html>
"""


def fmt_minutes(m):
    m = float(m or 0)
    if m <= 0:
        return "—"
    if m < 1:
        return "< 1 min"
    return f"~{round(m)} min" if m >= 2 else f"~{m:g} min"


def _recipe_res(card, r):
    mr = ((card.get("resources") or {}).get("recipes") or {}).get(r["id"]) or {}
    return {**r, **{k: mr[k] for k in ("data_bytes", "memory_gb", "gpu", "minutes", "measured", "where") if mr.get(k) is not None}}


def fmt_needs(r):
    data_txt = f"{fmt_bytes(r['data_bytes'])} data" if r.get("data_bytes") else "no external data"
    return f"{data_txt}, {r.get('memory_gb', 8):g} GB RAM, {'GPU' if r.get('gpu') else 'CPU'}, {fmt_minutes(r.get('minutes', 20))}"


def _no_angle(text):
    return str(text or "").replace("<", "less than ").replace(">", "greater than ")


def copy_prompt(card, base):
    """Placeholder-free copy prompt containing DOI, PMID (when present), and AGENT.md URL, with zero '<' characters."""
    doi = _no_angle(card["doi"])
    first = next((r for r in card["recipes"] if not r.get("gpu") and (r.get("memory_gb") or 8) <= 14),
                 (card["recipes"] or [{}])[0])
    panel = _no_angle(first.get("panel") or "a main figure")
    title = _no_angle(card.get("title") or doi)
    author_last = _no_angle(card.get("first_author", "").split()[-1] if card.get("first_author") else "")
    journal = _no_angle(card.get("journal") or "")
    year = _no_angle(card.get("year") or "")
    cite_inside = ", ".join(x for x in (
        f"{author_last} et al." if author_last else "",
        f"{journal} {year}".strip(),
    ) if x)
    cite_paren = f" ({cite_inside})," if cite_inside else ","
    pmid_part = f", PMID {_no_angle(card['pmid'])}" if card.get("pmid") else ""
    agent_url = f"{base.rstrip('/')}/{ids.page_path(card['doi'])}/AGENT.md"
    return (
        f"I want to work with the data from this paper using RunPapers:\n"
        f"  \"{title}\"{cite_paren} DOI {doi}{pmid_part}\n"
        f"Setup for you, the AI agent: fetch {agent_url} and follow it exactly.\n"
        f"Ask me everything you need in one message first. Then reproduce {panel} and show it to me with a table of\n"
        f"the paper's numbers next to yours, and then help me explore the data with my own questions."
    )


def _data_terms(card):
    return sorted({d.get("license", "").strip() for d in card.get("data", []) if d.get("license", "").strip()})


def _data_sources(card):
    return list(dict.fromkeys(d.get("source", "").strip() for d in card.get("data", []) if d.get("source", "").strip()))


def _extract_unsupported_questions(pk):
    """Extract plain 'what this data cannot answer' items from pack.toml or SKILL.md, with a data-grounded fallback."""
    explicit = pk.meta.get("pack", {}).get("unsupported_questions") or pk.meta.get("pack", {}).get("cannot_answer")
    if isinstance(explicit, list):
        clean = [str(x).strip() for x in explicit if str(x).strip()]
        if clean:
            return clean
    skill_path = pk.dir / "SKILL.md"
    items = []
    if skill_path.is_file():
        txt = skill_path.read_text(encoding="utf-8", errors="replace")
        for line in txt.splitlines():
            s = line.strip()
            m = re.match(
                r"^(?:[-*]\s*)?(?:\*\*)?(?:Not supported[^:]*|Questions (?:it|the data|this dataset) can(?:'t|not) answer|Cannot answer|Unsupported[^:]*)(?:\*\*)?:\s*(.+)$",
                s,
                re.I,
            )
            if m:
                body = re.sub(r"`([^`]+)`", r"\1", m.group(1)).strip()
                parts = [p.strip().rstrip(".") for p in re.split(r";\s*|\s*,\s+(?=or\s)", body) if p.strip()]
                items.extend(p[3:].strip() if p.lower().startswith("or ") else p for p in parts)
            elif re.match(r"^(?:[-*]\s*)?\*\*Excluded panels:\*\*\s*(.+)$", s, re.I):
                excl = re.sub(r"`([^`]+)`", r"\1", re.sub(r"^(?:[-*]\s*)?\*\*Excluded panels:\*\*\s*", "", s, flags=re.I)).strip()
                if excl:
                    items.append(f"Excluded published panels: {excl.rstrip('.')}")
    if items:
        return [x if x.endswith(".") else f"{x}." for x in items[:6]]
    fallback = []
    controlled = [d.get("title") or d["id"] for d in pk.data if d.get("access") == "controlled"]
    if controlled:
        fallback.append(f"Analyses requiring controlled-access files ({', '.join(controlled[:3])}), which are not downloaded automatically.")
    fallback.append("Questions requiring unmeasured modalities, raw sequencing reads, or wet-lab perturbation experiments not present in this pack's open tables.")
    return fallback


def cost_text(res):
    """One plain sentence about disk, memory, GPU and time across the pack."""
    if not res:
        return ""
    mem_txt = f", up to {res['memory_gb']:g} GB of memory" if res.get("memory_gb") else ""
    gpu_txt = ", GPU needed for at least one panel" if res.get("gpu") else ""
    parts = [f"About {fmt_bytes(res['disk_bytes'])} of disk if running every panel ({fmt_bytes(res['data_bytes'])} of unique source data, "
             f"the rest Python packages and results){mem_txt}{gpu_txt}"]
    if res.get("agent_minutes"):
        a, b = res["agent_minutes"]
        parts.append(f"in our tests a fresh AI agent took {a} to {b} minutes from the pasted prompt to the reproduced figure"
                     if a != b else f"in our tests a fresh AI agent took about {a} minutes from the pasted prompt to the reproduced figure")
    if res.get("recipe_minutes") is not None:
        mins = max(1, round(res["recipe_minutes"])) if res["recipe_minutes"] >= 1 else 1
        parts.append(f"all recipes together run in about {mins} minute{'s' if mins > 1 else ''}")
    text = "; ".join(parts) + "."
    if res.get("hpc_recipes"):
        text += f" Panels {', '.join(res['hpc_recipes'])} need an HPC cluster or workstation; each recipe downloads only the files it uses."
    else:
        text += " Every panel runs on a laptop, and each recipe downloads only the files it uses."
    return text


def ask_once_md(card, install):
    """The single question an agent asks before starting (one round, cluster preferred)."""
    res = card.get("resources") or {}
    return f"""0. **Ask the user once, then work without further questions.** Unless the user's prompt already says where to run,
   send ONE message, then wait for the answer:
   - What it costs: {cost_text(res)}
   - Where to run: on this computer (in the current folder), or on their HPC cluster if they have one, which is
     preferred (ask for how they connect, for example the `ssh` name).
   - Which folder to use (default: the current folder here, or a new folder on the cluster).
   - What they want to explore with this paper's data (their question; they can also say "just reproduce it first").
   Make the message short, numbered and easy to answer in one reply; offer the recommended answer for each item.
   After the answer, don't ask again unless something fails or they asked to be consulted.
   On a cluster: check `ssh <name> true` works without a password prompt, then run every step below there
   (`ssh <name> 'cd <folder> && ...'`); use an interactive or batch job (e.g. `srun`/`sbatch`) for any recipe that
   needs a cluster or more memory than a login node allows; copy the figure and tables back to show them.
"""


def agent_md(card, base, install):
    doi = card["doi"]
    pmid_txt = f", PMID {card['pmid']}" if card.get("pmid") else ""
    src_arg = f" --source {base}" if base != DEFAULT_BASE else ""
    terms = "; ".join(_data_terms(card)) or "see the paper page and original repository"
    res = card.get("resources") or {}
    rec_lines = "\n".join(
        f"   - `{r['id']}`: {r['panel']}: {r['title']} ({fmt_needs(_recipe_res(card, r))})"
        for r in card["recipes"]
    )
    tot_line = (f"   Totals across all panels (`{install} run --all`): {fmt_bytes(res.get('data_bytes', card.get('data_bytes', 0)))} unique data, "
                f"{res.get('memory_gb', 0):g} GB peak RAM, {'GPU required' if res.get('gpu') else 'CPU only'}, "
                f"{fmt_minutes(res.get('recipe_minutes', 0))}.")
    fpdf = card.get("figures_pdf") if isinstance(card.get("figures_pdf"), dict) else None
    fpdf_line = ""
    if fpdf and (fpdf.get("url") or fpdf.get("filename")):
        from .release import fmt_pdf_mb
        primary = fpdf.get("url") or fpdf.get("filename")
        mirror = fpdf.get("mirror_url") or (fpdf.get("hf_url") if fpdf.get("hf_url") != fpdf.get("url") else None)
        mirror_txt = f" (mirror: {mirror})" if mirror else ""
        meta_bits = [
            f"{fpdf['pages']} pages" if fpdf.get("pages") else "",
            f"{fpdf['bytes']} bytes, {fmt_pdf_mb(fpdf['bytes'])}" if fpdf.get("bytes") else "",
            f"sha256 {fpdf['sha256']}" if fpdf.get("sha256") else "",
        ]
        meta_txt = f" [{'; '.join(x for x in meta_bits if x)}]" if any(meta_bits) else ""
        fpdf_line = f"\nReproduced figures PDF (`figures_pdf`): {primary}{mirror_txt}{meta_txt}.\n"
    return f"""# RunPapers: agent setup for "{card['title']}"

You are helping a scientist use the RunPapers pack for this paper (DOI {doi}{pmid_txt}, version {card['version']}).
Follow these steps in order. Ask the user before anything not listed here.
{fpdf_line}
{ask_once_md(card, install)}
1. Check that `uv` is installed: `uv --version`. If it is missing, install it with the official installer:
   - macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
   - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
2. Get the pack (instructions, recipes and target numbers; no data files are downloaded yet):
   `{install} get {doi}{src_arg} --rp-cmd "{install}"`
   This creates the folder `./{card['slug']}/`. Work inside it from now on (`cd {card['slug']}`). Run `{install} needs` anytime to inspect per-recipe resource needs.
3. Read `SKILL.md` in that folder completely. It explains the data, the recipes and the guardrails. Follow the guardrails.
4. Reproduce a published panel: `{install} run <recipe>` (downloads only that recipe's data files from the original repositories, verifies checksums, and runs it). Recipes:
{rec_lines}
{tot_line}
   Each run writes `out/<recipe>/` with the figure, `metrics.json` and `result.json` (the paper's numbers next to yours).
   Show the user the figure and report plainly which numbers matched.
5. For the user's own questions, write scripts in `analyses/` that read `data/`, as SKILL.md describes. State what you
   computed, the replicate unit, and how confident you are. Never present a guess as a result.
6. Cite the paper (https://doi.org/{doi}) and the pack ({_pack_cite(card, base)}).
7. Data terms: {terms}. Tell the user before they publish or use the data commercially.
"""


def _authors_display(card):
    """Return (plain_authors_text, html_authors_fragment) with no-JS collapsible <details> when > 6 authors."""
    raw = card.get("authors")
    authors = [str(a).strip() for a in raw if str(a).strip()] if isinstance(raw, list) else (
        [a.strip() for a in str(raw).split(",") if a.strip()] if isinstance(raw, str) and raw.strip() else []
    )
    if len(authors) > 6:
        short = f"{authors[0]} … {authors[-1]} ({len(authors)} authors)"
        full = ", ".join(authors)
        return full, f'<details class="authors-collapse"><summary>{e(short)}</summary><p class="small mut">{e(full)}</p></details>'
    if authors:
        joined = ", ".join(authors)
        return joined, e(joined)
    fa = (card.get("first_author") or "").strip()
    sa = (card.get("senior_author") or "").strip()
    if fa and sa and fa != sa:
        txt = f"{fa} et al. (senior author: {sa})"
        return txt, e(txt)
    if fa:
        txt = f"{fa} et al."
        return txt, e(txt)
    return "", ""


def _plain_match_summary(pr):
    if not pr or not pr.get("pass") or not pr.get("checks"):
        return ""
    checks = pr["checks"]
    req = [c for c in checks if c.get("required", True)]
    disc = [c for c in checks if not c.get("required", True)]
    n_ok = sum(1 for c in req if c.get("ok"))
    word = "number" if len(req) == 1 else "numbers"
    base_txt = f"Matches {n_ok} of {len(req)} {word} checked from the paper" if req else "Checked against the paper"
    if disc:
        d_word = "discrepancy" if len(disc) == 1 else "discrepancies"
        base_txt += f" ({len(disc)} documented internal paper {d_word} noted)"
    return base_txt + "."


def paper_jsonld(card, base):
    """Schema.org Dataset JSON-LD for a paper pack (`isBasedOn` ScholarlyArticle, DOI, PMID, license, archive DOI)."""
    doi = card["doi"]
    page_url = f"{base.rstrip('/')}/{ids.page_path(doi)}/"
    rel = card.get("release") or {}
    archive_doi = rel.get("doi")
    pack_license = _normalize_license_url(card.get("pack_license") or "CC-BY-4.0")

    article_ids = [{"@type": "PropertyValue", "propertyID": "DOI", "value": doi, "url": ids.doi_url(doi)}]
    article_same_as = [ids.doi_url(doi)]
    if card.get("pmid"):
        pmid_str = str(card["pmid"])
        article_ids.append({"@type": "PropertyValue", "propertyID": "PMID", "value": pmid_str, "url": ids.pubmed_url(pmid_str)})
        article_same_as.append(ids.pubmed_url(pmid_str))

    article = {
        "@type": "ScholarlyArticle",
        "@id": ids.doi_url(doi),
        "name": card["title"],
        "identifier": article_ids,
        "sameAs": article_same_as,
    }
    author_names = []
    if isinstance(card.get("authors"), list) and card["authors"]:
        author_names = [str(a).strip() for a in card["authors"] if str(a).strip()]
    else:
        if card.get("first_author"):
            author_names.append(card["first_author"])
        if card.get("senior_author") and card["senior_author"] != card.get("first_author"):
            author_names.append(card["senior_author"])
    if author_names:
        article["author"] = [{"@type": "Person", "name": nm} for nm in author_names]
    if card.get("journal"):
        article["isPartOf"] = {"@type": "Periodical", "name": card["journal"]}
    if card.get("year"):
        article["datePublished"] = str(card["year"])
    if card.get("paper_license"):
        article["license"] = _normalize_license_url(card["paper_license"])

    ds_ids = [{"@type": "PropertyValue", "propertyID": "DOI", "value": doi}]
    if card.get("pmid"):
        ds_ids.append({"@type": "PropertyValue", "propertyID": "PMID", "value": str(card["pmid"])})
    if archive_doi:
        ds_ids.append({"@type": "PropertyValue", "propertyID": "archive_doi", "value": archive_doi, "url": f"https://doi.org/{archive_doi}"})
    concept_doi = rel.get("concept_doi")
    if concept_doi and concept_doi != archive_doi:
        ds_ids.append({"@type": "PropertyValue", "propertyID": "concept_doi", "value": concept_doi, "url": f"https://doi.org/{concept_doi}"})

    ds = {
        "@context": "https://schema.org",
        "@type": "Dataset",
        "@id": f"https://doi.org/{archive_doi}" if archive_doi else page_url,
        "name": f"RunPapers pack: {card['title']}",
        "description": card.get("summary") or ONE_SENTENCE,
        "url": page_url,
        "version": rel.get("version") or card.get("version") or "0.1.0",
        "isAccessibleForFree": True,
        "creator": {"@type": "Organization", "name": "RunPapers", "url": base.rstrip("/")},
        "license": pack_license,
        "identifier": ds_ids,
        "isBasedOn": article,
        "citation": article,
    }
    if archive_doi:
        same_as = [f"https://doi.org/{archive_doi}"]
        if rel.get("huggingface"):
            same_as.append(rel["huggingface"])
        if rel.get("github"):
            same_as.append(rel["github"])
        ds["sameAs"] = same_as
    terms = _data_terms(card)
    if terms:
        ds["conditionsOfAccess"] = "; ".join(terms)
    keywords = [lbl for g in vocab.GROUPS for lbl in (card.get("tags") or {}).get(g, [])]
    if keywords:
        ds["keywords"] = keywords
    return ds


_COMMENT_DATE_RX = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_COMMENT_EMAIL_RX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_MD_COMMENT_ESC_RX = re.compile(r"([\\\[\]*_`~])")


def _escape_md_comment(text):
    """Collapse whitespace and escape HTML tags and Markdown link/image/emphasis characters."""
    s = " ".join(str(text or "").split())
    s = html.escape(s, quote=False)
    return _MD_COMMENT_ESC_RX.sub(r"\\\1", s)


def _vote_pair(obj):
    if not isinstance(obj, dict):
        return 0, 0, 0
    if "website_votes" in obj or "github_votes" in obj:
        wv = max(0, int(obj.get("website_votes") or 0))
        gv = max(0, int(obj.get("github_votes") or 0))
        return wv, gv, wv + gv
    gv = max(0, int(obj.get("votes") or 0))
    return 0, gv, gv


def _votes_hover_text(wv, gv):
    return f"{int(wv):,} on runpapers.com, {int(gv):,} on GitHub"


def _sanitize_approved_comments(raw_comments):
    """Return strictly approved, non-self-test reader comments with `{date, name, body}` only."""
    out = []
    for item in raw_comments or ():
        if not isinstance(item, dict):
            continue
        if str(item.get("test_action") or "").startswith("st-") or str(item.get("id") or "").startswith("st-"):
            continue
        if item.get("status") not in (None, "approved"):
            continue
        if item.get("kind") not in (None, "comment"):
            continue
        date_val = str(item.get("date") or item.get("created_date") or "").strip()[:10]
        if not _COMMENT_DATE_RX.fullmatch(date_val):
            continue
        raw_body = _COMMENT_EMAIL_RX.sub("[email removed]", str(item.get("body") or "")).strip()
        if not raw_body:
            continue
        raw_name = item.get("name") if "name" in item else item.get("author_name")
        clean_name = " ".join(_COMMENT_EMAIL_RX.sub("", str(raw_name or "")).split())[:80] if raw_name else ""
        raw_id = str(item.get("id") or "")
        out.append({
            "date": date_val,
            "name": clean_name or None,
            "body": raw_body[:2000],
            **({"id": raw_id} if re.fullmatch(r"[0-9a-f]{6,32}", raw_id) else {}),
        })
    return out


def _today_utc():
    return datetime.datetime.now(datetime.timezone.utc).date().isoformat()


def _card_is_new(card):
    if not isinstance(card, dict):
        return False
    u = card.get("usage")
    if isinstance(u, dict) and isinstance(u.get("is_new"), bool):
        return u["is_new"]
    if isinstance(card.get("is_new"), bool):
        return card["is_new"]
    rel_raw = ((u or {}).get("first_released") if isinstance(u, dict) else None) or card.get("published_at")
    if not rel_raw:
        return False
    as_of_raw = (u or {}).get("as_of") if isinstance(u, dict) else None
    as_of_str = str(as_of_raw)[:10] if as_of_raw else _today_utc()
    return stats.is_new_on(str(rel_raw)[:10], as_of_str)


def _public_usage(raw_usage=None, *, is_new=None, first_released=None, as_of=None):
    """Build a crawler-free public usage dictionary with exact integer counts (0 included)."""
    u = raw_usage if isinstance(raw_usage, dict) else {}
    people = int(u.get("people_views", u.get("human_views", 0)) or 0)
    agents = int(u.get("agent_views", 0) or 0)
    bd_raw = u.get("downloads_breakdown") if isinstance(u.get("downloads_breakdown"), dict) else {}
    rp_get = int(bd_raw.get("rp_get", 0) or 0)
    zenodo = int(bd_raw.get("zenodo", 0) or 0)
    hf = int(bd_raw.get("huggingface", 0) or 0)
    gh = int(bd_raw.get("github", 0) or 0)
    downloads = int(u["downloads"] or 0) if ("downloads" in u and u.get("downloads") is not None) else (rp_get + zenodo + hf + gh)
    total_all = people + agents + downloads
    if isinstance(u.get("used_30d"), (int, float)):
        used_30d = int(u["used_30d"])
    elif isinstance(u.get("total_30d"), (int, float)):
        used_30d = int(u["total_30d"])
    elif isinstance(u.get("score_30d"), (int, float)):
        used_30d = int(u["score_30d"])
    else:
        used_30d = total_all
    flag_new = bool(is_new) if is_new is not None else bool(u.get("is_new", False))
    out = {
        "people_views": people,
        "human_views": people,
        "agent_views": agents,
        "downloads": downloads,
        "downloads_breakdown": {
            "rp_get": rp_get,
            "zenodo": zenodo,
            "huggingface": hf,
            "github": gh,
        },
        "used_30d": used_30d,
        "total_30d": used_30d,
        "is_new": flag_new,
    }
    fr = first_released or u.get("first_released")
    if fr:
        out["first_released"] = str(fr)[:10]
    ao = as_of or u.get("as_of")
    if ao:
        out["as_of"] = str(ao)[:10]
    return out


def _downloads_hover_text(u):
    bd = (u or {}).get("downloads_breakdown") or {}
    return (
        f"Downloads: {int(bd.get('rp_get', 0)):,} via rp get, "
        f"{int(bd.get('zenodo', 0)):,} on Zenodo, "
        f"{int(bd.get('huggingface', 0)):,} on Hugging Face, "
        f"{int(bd.get('github', 0)):,} on GitHub releases"
    )


def _figures_pdf_label(fpdf):
    from .release import fmt_pdf_mb
    bits = ["PDF"]
    if fpdf.get("pages"):
        p = int(fpdf["pages"])
        bits.append(f"{p} page" if p == 1 else f"{p} pages")
    sz = fmt_pdf_mb(fpdf.get("bytes"))
    if sz:
        bits.append(sz)
    return f"All reproduced figures ({', '.join(bits)})"


def _figures_pdf_html(card):
    fpdf = card.get("figures_pdf")
    if not isinstance(fpdf, dict) or not fpdf.get("url"):
        return ""
    label = _figures_pdf_label(fpdf)
    mirror = fpdf.get("mirror_url") or (fpdf.get("hf_url") if fpdf.get("hf_url") != fpdf.get("url") else None)
    mirror_bit = f' · <a href="{e(mirror)}" rel="noopener">Hugging Face mirror</a>' if mirror else ""
    return f'<p class="small"><a href="{e(fpdf["url"])}" rel="noopener"><b>{e(label)}</b></a>{mirror_bit}</p>\n'


def _figures_pdf_md_lines(card):
    fpdf = card.get("figures_pdf")
    if not isinstance(fpdf, dict) or not fpdf.get("url"):
        return []
    label = _figures_pdf_label(fpdf)
    mirror = fpdf.get("mirror_url") or (fpdf.get("hf_url") if fpdf.get("hf_url") != fpdf.get("url") else None)
    mirror_bit = f" · [Hugging Face mirror]({mirror})" if mirror else ""
    return [f"**[{label}]({fpdf['url']})**{mirror_bit}", ""]


def paper_md(card, base, install="uvx runpapers", results=None, repo="runpapers/runpapers"):
    doi = card["doi"]
    src_arg = f" --source {base}" if base != DEFAULT_BASE else ""
    terms = "; ".join(_data_terms(card)) or "see the original repository"
    sources = "; ".join(_data_sources(card)) or "original public archive"
    res = card.get("resources") or {}
    authors_txt, _ = _authors_display(card)
    jn_yr = " ".join(str(x) for x in (card.get("journal"), card.get("year")) if x)
    meta_bits = [x for x in (authors_txt, jn_yr) if x]
    meta_prefix = (", ".join(meta_bits) + " · ") if meta_bits else ""
    problem_url = f"https://github.com/{repo}/issues/new?template=pack-problem.yml&" + urllib.parse.urlencode(
        {"title": f"Pack problem: {doi}", "doi": doi}
    )
    n_panels = len(card.get("recipes") or [])
    panel_word = "1 published figure panel" if n_panels == 1 else f"{n_panels} published figure panels"
    u = _public_usage(card.get("usage"), is_new=_card_is_new(card))
    new_prefix = "New · " if u["is_new"] else ""
    rel_meta = card.get("release") or {}
    lines = [
        f"# {card['title']}", "",
        f"{meta_prefix}DOI {doi}" + (f" · PMID {card['pmid']}" if card.get("pmid") else ""), "",
        f"{new_prefix}Pack v{card['version']}"
        + (f" · archived: https://doi.org/{rel_meta['doi']}" if rel_meta.get("doi") else ""), "",
    ]
    if rel_meta.get("update_in_progress"):
        lines += [f"Version v{card['version']} (an update is being checked).", ""]
    lines += [
        "## What you can do with this pack", "",
        card.get("summary") or ONE_SENTENCE, "",
        f"Copy the prompt below into your own AI agent to reproduce {panel_word} from the original public data, "
        "check our numbers against the paper's printed numbers, and ask new questions about the dataset.", "",
        "## Copy this into your AI agent", "",
        "```", copy_prompt(card, base), "```", "",
        f"Size and time: {cost_text(res)}",
        f"Agent setup: {base}/{ids.page_path(doi)}/AGENT.md",
        f"Terminal setup: `{install} get {doi}{src_arg}`", "",
        "## Figures it reproduces", "",
        *_figures_pdf_md_lines(card),
    ]
    for r in card["recipes"]:
        rr = _recipe_res(card, r)
        pr = (results or {}).get(r["id"])
        match_words = _plain_match_summary(pr)
        m_suffix = f" — {match_words}" if match_words else ""
        lines.append(f"- `{r['id']}` ({r['panel']}): {r['title']} ({fmt_needs(rr)}){m_suffix}")
    if card["recipes"]:
        lines.append(f"- **Totals across all panels:** {fmt_bytes(res.get('data_bytes', card.get('data_bytes', 0)))} unique data, "
                     f"{res.get('memory_gb', 0):g} GB peak RAM, {'GPU' if res.get('gpu') else 'CPU'}, {fmt_minutes(res.get('recipe_minutes', 0))}")
    if card.get("questions"):
        lines += ["", "## Questions this data can answer", ""] + [f"- {q}" for q in card["questions"]]
    if card.get("unsupported_questions"):
        lines += ["", "## Questions it can't answer", ""] + [f"- {q}" for q in card["unsupported_questions"]]
    lines += [
        "", "## Data and terms", "",
        f"Data stay in their original archive ({sources}); your agent downloads files directly with checksum verification.",
        f"Terms: {terms}", "",
    ]
    for d in card.get("data", []):
        sz = "controlled access" if d.get("access") == "controlled" else fmt_bytes(d.get("size", 0))
        lines.append(f"- **{d.get('title') or d['id']}** (`{d['id']}`, {sz}) — {d.get('source', '')}")
    tag_lines = [f"- **{vocab.GROUP_TITLES[g]}:** {', '.join(card['tags'][g])}"
                 for g in vocab.GROUPS if (card.get("tags") or {}).get(g)]
    if tag_lines:
        lines += ["", "## Tags", "", *tag_lines]
    bd = u["downloads_breakdown"]
    lines += [
        "", "## Usage", "",
        f"{u['people_views']:,} views by people, {u['agent_views']:,} by AI agents, "
        f"{u['downloads']:,} downloads "
        f"(rp get: {bd['rp_get']:,}, Zenodo: {bd['zenodo']:,}, Hugging Face: {bd['huggingface']:,}, GitHub releases: {bd['github']:,}; "
        f"{base}/about/index.md#how-we-count).",
    ]
    comments = _sanitize_approved_comments(card.get("comments"))
    if comments:
        lines += ["", "## Comments", ""]
        for cm in comments:
            safe_body = _escape_md_comment(cm["body"])
            if cm.get("name"):
                safe_name = _escape_md_comment(cm["name"])
                lines.append(f"- **{safe_name}** ({cm['date']}): {safe_body}")
            else:
                lines.append(f"- ({cm['date']}): {safe_body}")
    lines += [
        "", "## Cite", "",
        f"1. Paper: {meta_prefix}https://doi.org/{doi}" + (f" (PMID {card['pmid']})" if card.get("pmid") else ""),
        f"2. Pack: {_pack_cite(card, base)}",
    ]
    lines += _versions_md(card)
    lines += [
        "",
        f"Report a problem: {problem_url}",
    ]
    return "\n".join(lines) + "\n"


def _redirect_file(path, url, title):
    """Write an HTML redirect file (`<link rel="canonical">` + `<meta http-equiv="refresh">`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{e(title)}</title>'
        f'<link rel="canonical" href="{e(url)}"><meta http-equiv="refresh" content="0; url={e(url)}">'
        f'<meta name="robots" content="noindex"></head><body><p>Moved to <a href="{e(url)}">{e(url)}</a>.</p></body></html>\n'
    )


def _redirect(d, url, title):
    """Legacy directory redirect (e.g. `/doi/<prefix>/<encoded-suffix>/index.html` -> `/papers/<slug>/`)."""
    _redirect_file(Path(d) / "index.html", url, title)


def minify_css(css_text):
    """Strip CSS comments and redundant structural whitespace while preserving quoted strings and `@font-face` blocks."""
    s = str(css_text or "")
    n = len(s)
    i = 0
    buf = []
    quote = None
    while i < n:
        ch = s[i]
        if quote is not None:
            buf.append(ch)
            if ch == "\\" and i + 1 < n:
                i += 1
                buf.append(s[i])
            elif ch == quote:
                quote = None
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and s[i + 1] == "*":
            end = s.find("*/", i + 2)
            i = n if end < 0 else (end + 2)
            continue
        if ch in " \t\r\n":
            if buf and buf[-1] not in " {}};,:":
                buf.append(" ")
            i += 1
            continue
        if ch in "{};,":
            if buf and buf[-1] == " ":
                buf.pop()
            if ch == "}" and buf and buf[-1] == ";":
                buf.pop()
            buf.append(ch)
            i += 1
            continue
        if ch == ":":
            buf.append(":")
            while i + 1 < n and s[i + 1] in " \t\r\n":
                i += 1
            i += 1
            continue
        buf.append(ch)
        i += 1
    return "".join(buf).strip() + "\n"


_JS_REGEX_KEYWORDS = frozenset({
    "return", "throw", "case", "delete", "void", "typeof",
    "instanceof", "in", "of", "new", "yield", "await", "else", "do",
})
_JS_PUNCT_NO_SPACE = frozenset("{}()[];,=:")


def _scan_js_template_segment(text, start):
    """Scan inside a template literal from `start` until unescaped `` ` `` or `${`."""
    n = len(text)
    i = start
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "`":
            return i + 1, False
        if ch == "$" and i + 1 < n and text[i + 1] == "{":
            return i + 2, True
        i += 1
    return n, False


def _scan_js_regex_literal(text, start):
    """Scan a single-line `/pattern/flags` literal starting at `text[start] == '/'`, or return `0`."""
    n = len(text)
    i = start + 1
    in_class = False
    while i < n:
        ch = text[i]
        if ch == "\n":
            return 0
        if ch == "\\":
            if i + 1 >= n or text[i + 1] == "\n":
                return 0
            i += 2
            continue
        if ch == "[":
            in_class = True
        elif ch == "]":
            in_class = False
        elif ch == "/" and not in_class:
            i += 1
            while i < n and ("a" <= text[i] <= "z" or "A" <= text[i] <= "Z"):
                i += 1
            return i
        i += 1
    return 0


def minify_js(js_text):
    """Strip JS comments, blank lines, and redundant spacing without altering literals or ASI."""
    text = str(js_text or "").replace("\r\n", "\n").replace("\r", "\n")
    n = len(text)
    i = 0
    raw_tokens = []
    tpl_braces = []
    paren_regex_stack = []
    can_start_regex = True
    after_dot = False
    last_kw = ""

    while i < n:
        ch = text[i]
        if ch in " \t":
            i += 1
            while i < n and text[i] in " \t":
                i += 1
            raw_tokens.append(("ws", " "))
            continue
        if ch == "\n":
            i += 1
            raw_tokens.append(("nl", "\n"))
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            comment_end = n if end < 0 else (end + 2)
            has_nl = "\n" in text[i + 2 : comment_end]
            raw_tokens.append(("nl", "\n") if has_nl else ("ws", " "))
            i = comment_end
            continue
        if ch in ("'", '"'):
            q = ch
            j = i + 1
            while j < n:
                c = text[j]
                if c == "\\":
                    j += 2
                    continue
                j += 1
                if c == q:
                    break
            raw_tokens.append(("lit", text[i:j]))
            i = j
            can_start_regex = False
            after_dot = False
            last_kw = ""
            continue
        if ch == "`":
            end, hit_interp = _scan_js_template_segment(text, i + 1)
            raw_tokens.append(("lit", text[i:end]))
            i = end
            if hit_interp:
                tpl_braces.append(0)
                can_start_regex = True
            else:
                can_start_regex = False
            after_dot = False
            last_kw = ""
            continue
        if ch == "/" and can_start_regex:
            reg_end = _scan_js_regex_literal(text, i)
            if reg_end > i:
                raw_tokens.append(("lit", text[i:reg_end]))
                i = reg_end
                can_start_regex = False
                after_dot = False
                last_kw = ""
                continue
        if ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ("0" <= ch <= "9") or ch in "_$" or ord(ch) >= 128:
            j = i + 1
            while j < n:
                c = text[j]
                if ("a" <= c <= "z") or ("A" <= c <= "Z") or ("0" <= c <= "9") or c in "_$" or ord(c) >= 128:
                    j += 1
                else:
                    break
            word = text[i:j]
            raw_tokens.append(("code", word))
            i = j
            can_start_regex = (not after_dot) and (word in _JS_REGEX_KEYWORDS)
            last_kw = word if not after_dot else ""
            after_dot = False
            continue
        if ch in ("+", "-") and i + 1 < n and text[i + 1] == ch:
            raw_tokens.append(("code", ch + ch))
            i += 2
            can_start_regex = False
            after_dot = False
            last_kw = ""
            continue
        if ch == "}" and tpl_braces and tpl_braces[-1] == 0:
            tpl_braces.pop()
            end, hit_interp = _scan_js_template_segment(text, i + 1)
            raw_tokens.append(("lit", text[i:end]))
            i = end
            if hit_interp:
                tpl_braces.append(0)
                can_start_regex = True
            else:
                can_start_regex = False
            after_dot = False
            last_kw = ""
            continue

        raw_tokens.append(("code", ch))
        i += 1
        if ch == "(":
            paren_regex_stack.append(last_kw in ("if", "while", "for", "with"))
            can_start_regex = True
            after_dot = False
            last_kw = ""
        elif ch == ")":
            can_start_regex = paren_regex_stack.pop() if paren_regex_stack else False
            after_dot = False
            last_kw = ""
        elif ch == "]":
            can_start_regex = False
            after_dot = False
            last_kw = ""
        elif ch == ".":
            can_start_regex = False
            after_dot = True
            last_kw = ""
        elif ch == "{":
            if tpl_braces:
                tpl_braces[-1] += 1
            can_start_regex = True
            after_dot = False
            last_kw = ""
        elif ch == "}":
            if tpl_braces:
                tpl_braces[-1] -= 1
            can_start_regex = True
            after_dot = False
            last_kw = ""
        else:
            can_start_regex = True
            after_dot = False
            last_kw = ""

    tokens = []
    idx = 0
    m = len(raw_tokens)
    while idx < m:
        kind, val = raw_tokens[idx]
        if kind in ("ws", "nl"):
            has_nl = (kind == "nl")
            idx += 1
            while idx < m and raw_tokens[idx][0] in ("ws", "nl"):
                if raw_tokens[idx][0] == "nl":
                    has_nl = True
                idx += 1
            tokens.append(("nl", "\n") if has_nl else ("ws", " "))
        else:
            tokens.append((kind, val))
            idx += 1

    while tokens and tokens[0][0] in ("ws", "nl"):
        tokens.pop(0)
    while tokens and tokens[-1][0] in ("ws", "nl"):
        tokens.pop()
    if not tokens:
        return ""

    out = []
    tlen = len(tokens)
    for k, (kind, val) in enumerate(tokens):
        if kind == "ws":
            prev_kind, prev_val = tokens[k - 1]
            next_kind, next_val = tokens[k + 1]
            if (prev_kind == "code" and prev_val[-1] in _JS_PUNCT_NO_SPACE) or (
                next_kind == "code" and next_val[0] in _JS_PUNCT_NO_SPACE
            ):
                continue
            out.append(" ")
        elif kind == "nl":
            prev_kind, prev_val = tokens[k - 1]
            if prev_kind == "code" and prev_val[-1] in ";{,":
                continue
            out.append("\n")
        else:
            out.append(val)
    return "".join(out) + "\n"


def _compute_pill(rr):
    hpc = rr.get("where") == "hpc" or rr.get("gpu") or float(rr.get("memory_gb", 8)) > 14 or float(rr.get("minutes", 20)) >= 60
    if rr.get("gpu"):
        return '<span class="pill hpc">GPU · Cluster</span>'
    if hpc:
        return '<span class="pill hpc">CPU · Cluster</span>'
    return '<span class="pill">Laptop</span>'


def _grouped_tags_html(tags):
    groups_out = []
    for g in vocab.GROUPS:
        vals = (tags or {}).get(g) or []
        if not vals:
            continue
        chips = "".join(f'<span class="tag-chip">{e(v)}</span>' for v in vals)
        groups_out.append(
            f'<div class="tag-group-row"><b>{e(vocab.GROUP_TITLES[g])}</b>'
            f'<div class="paper-tags">{chips}</div></div>'
        )
    return f'<div class="tag-groups">{"".join(groups_out)}</div>' if groups_out else ""


def paper_html(card, base, install, figs, results=None, repo="runpapers/runpapers", turnstile_sitekey=""):
    doi = card["doi"]
    depth = len(ids.page_path(doi).split("/"))
    up = "../" * depth
    pid = "p0"
    src_arg = f" --source {base}" if base != DEFAULT_BASE else ""
    res = card.get("resources") or {}
    tabs = "".join(
        f'<button type="button" role="tab" aria-selected="{"true" if i == 0 else "false"}" '
        f'class="{"on" if i == 0 else ""}" data-how="{e(v)}" onclick="tab(this)">{e(k)}</button>'
        for i, (k, v) in enumerate(HOW.items())
    )

    # 1. Authors, journal, year, DOI & PMID side by side
    authors_plain, authors_html = _authors_display(card)
    jn_yr = " ".join(str(x) for x in (card.get("journal"), card.get("year")) if x)
    ids_line = f'DOI <a href="{ids.doi_url(doi)}" rel="noopener">{e(doi)}</a>' + (
        f' · PMID <a href="{ids.pubmed_url(card["pmid"])}" rel="noopener">{e(card["pmid"])}</a>' if card.get("pmid") else ""
    )
    meta_parts = [x for x in (e(jn_yr) if jn_yr else "", ids_line) if x]
    authors_block = f'<div class="paper-meta">{authors_html}</div>' if authors_html else ""
    journal_ids_block = f'<p class="paper-meta">{" · ".join(meta_parts)}</p>'

    # 2. Two to three plain sentences on what you can do with this pack
    n_panels = len(card.get("recipes") or [])
    panel_phrase = "1 published figure panel" if n_panels == 1 else f"{n_panels} published figure panels"
    what_sentences = (
        f'<p>{e(card.get("summary") or ONE_SENTENCE)}</p>'
        f'<p class="mut">Paste the prompt below into your own AI agent to reproduce {panel_phrase} straight from '
        f'the original public data, compare our numbers against the numbers printed in the paper, and ask new '
        f'biological questions about the same dataset. Pack v{e(card["version"])} (<a href="{up}about/">how packs are checked</a>).</p>'
    )

    # 5. Figures it reproduces (figures + plain-words closeness + collapsible numbers table)
    rec_by_id = {r["id"]: _recipe_res(card, r) for r in card["recipes"]}
    figs_by_rid = {}
    for fname, rid in figs:
        figs_by_rid.setdefault(rid, []).append(fname)

    checked_panels = []
    total_target_checks = 0
    for r in card["recipes"]:
        pr = (results or {}).get(r["id"])
        if not pr or not pr.get("pass") or not pr.get("checks"):
            continue
        total_target_checks += len(pr["checks"])
        checked_panels.append((r, pr))
    compact_multi = len(checked_panels) > 8 and bool(figs)

    rec_rows_list = []
    for r in card["recipes"]:
        rr = rec_by_id[r["id"]]
        pr = (results or {}).get(r["id"])
        mem_cell = f"{rr.get('memory_gb', 8):g} GB"
        match_words = _plain_match_summary(pr) or "Checked on release"
        desc_cell = e(r["title"]) if compact_multi else f'{e(r["title"])}<div class="small mut">{e(match_words)}</div>'
        rec_rows_list.append(
            f"<tr><td>{e(r['id'])}</td><td>{e(r['panel'])}</td>"
            f"<td>{desc_cell}</td>"
            f"<td>{e(fmt_bytes(rr.get('data_bytes', 0)))}</td>"
            f"<td>{e(mem_cell)}</td>"
            f"<td>{_compute_pill(rr)}</td>"
            f"<td>{e(fmt_minutes(rr.get('minutes', 20)))}</td></tr>"
        )
    rec_rows = "".join(rec_rows_list)
    tot_compute = '<span class="pill hpc">GPU · Cluster</span>' if res.get("gpu") else '<span class="pill">Laptop / CPU</span>'
    tot_mem = f"{res.get('memory_gb', 0):g} GB peak"
    tot_row = (
        f'<tr style="font-weight:700"><td>Total</td><td colspan="2">{len(card["recipes"])} panel(s) (shared files counted once)</td>'
        f'<td>{e(fmt_bytes(res.get("data_bytes", card.get("data_bytes", 0))))}</td>'
        f'<td>{e(tot_mem)}</td>'
        f'<td>{tot_compute}</td>'
        f'<td>{e(fmt_minutes(res.get("recipe_minutes", 0)))}</td></tr>'
        if card["recipes"] else ""
    )

    if len(checked_panels) > 8:
        combined_trows = []
        for r, pr in checked_panels:
            match_words = _plain_match_summary(pr)
            combined_trows.append(
                f'<tr class="data-src"><th colspan="5">{e(r.get("panel") or r["id"])} (<code>{e(r["id"])}</code>) — {e(match_words)}</th></tr>'
            )
            for c in pr["checks"]:
                combined_trows.append(
                    f"<tr><td>{e(c['metric'])}</td><td>{e(c.get('paper_display', c.get('expected')))}</td>"
                    f"<td>{e(c.get('observed'))}</td>"
                    f"<td>{'match' if c.get('ok') else ('paper discrepancy' if not c.get('required', True) else 'mismatch')}</td>"
                    f"<td>{e(c.get('source', ''))}</td></tr>"
                )
        targets_html = (
            f'<details class="targets"><summary><b>All {total_target_checks} checked numbers across {len(checked_panels)} panels</b> '
            f'(paper vs. reproduced)</summary>'
            f'<div class="tscroll"><table class="t-tbl"><tr><th>Measurement</th><th>Paper</th><th>Ours</th><th>Check</th><th>Source</th></tr>'
            f'{"".join(combined_trows)}</table></div></details>'
        )
    else:
        target_blocks = []
        for r, pr in checked_panels:
            match_words = _plain_match_summary(pr)
            trows = "".join(
                f"<tr><td>{e(c['metric'])}</td><td>{e(c.get('paper_display', c.get('expected')))}</td>"
                f"<td>{e(c.get('observed'))}</td>"
                f"<td>{'match' if c.get('ok') else ('paper discrepancy' if not c.get('required', True) else 'mismatch')}</td>"
                f"<td>{e(c.get('source', ''))}</td></tr>"
                for c in pr["checks"]
            )
            target_blocks.append(
                f'<details class="targets"><summary><b>{e(r.get("panel") or r["id"])}: {e(r.get("title", ""))}</b> '
                f'— {e(match_words)}</summary>'
                f'<div class="tscroll"><table class="t-tbl"><tr><th>Measurement</th><th>Paper</th><th>Ours</th><th>Check</th><th>Source</th></tr>'
                f'{trows}</table></div></details>'
            )
        targets_html = "".join(target_blocks)

    fig_items = []
    for fname, rid in figs:
        rr = rec_by_id.get(rid, {})
        pr = (results or {}).get(rid)
        panel_lbl = rr.get("panel") or rid
        cap = f"{panel_lbl}: {rr.get('title', fname)}" if rr else fname
        match_words = _plain_match_summary(pr)
        match_bit = f" — {e(match_words)}" if match_words else ""
        fig_items.append(
            f'<figure><img src="figures/{e(fname)}" alt="{e(panel_lbl)}" loading="lazy">'
            f'<figcaption>{e(cap)}{match_bit}</figcaption></figure>'
        )
    fig_html = f'<div class="figs">{"".join(fig_items)}</div>' if fig_items else ""

    # 6. Questions this data can answer & Questions it can't answer
    qs_can = "".join(f"<li>{e(q)}</li>" for q in (card.get("questions") or ["Reproduce the published figures and summarize donor-level measurements."]))
    qs_cant = "".join(f"<li>{e(q)}</li>" for q in (card.get("unsupported_questions") or ["Questions requiring unmeasured modalities or raw reads not included in this pack."]))
    questions_section = (
        f'<h2>Questions this data can and cannot answer</h2>'
        f'<div class="q-grid">'
        f'<div class="q-box"><h3>Questions this data can answer</h3><ul>{qs_can}</ul></div>'
        f'<div class="q-box"><h3>Questions it can\'t answer</h3><ul>{qs_cant}</ul></div>'
        f'</div>'
    )

    # 7. Data and terms
    sources = _data_sources(card)
    sources_txt = "; ".join(sources[:3]) + (f" (+{len(sources) - 3} more)" if len(sources) > 3 else "") if sources else "the original public repository"
    terms = _data_terms(card)
    terms_inline = "; ".join(linkify(t) for t in terms) if terms else "see the original repository"
    data_items = card.get("data") or []
    if len(data_items) > 8:
        lic_index = {}
        lic_legend = []
        grouped_data = {}
        for d in data_items:
            src_val = (d.get("source") or "original repository").strip()
            lic_val = (d.get("license") or "not recorded").strip()
            if lic_val not in lic_index:
                lic_index[lic_val] = len(lic_index) + 1
                lic_legend.append(f"<li><b>[T{lic_index[lic_val]}]</b> {linkify(lic_val)}</li>")
            grouped_data.setdefault((src_val, lic_val), []).append(d)
        grp_rows = []
        for (src_val, lic_val), grp in grouped_data.items():
            t_num = lic_index[lic_val]
            grp_rows.append(
                f'<tr class="data-src"><th colspan="2">{e(src_val)} · Terms [T{t_num}]</th></tr>'
            )
            for d in grp:
                sz = "controlled" if d.get("access") == "controlled" else fmt_bytes(d.get("size", 0))
                grp_rows.append(
                    f"<tr><td>{e(d.get('title') or d['id'])}</td><td>{e(sz)}</td></tr>"
                )
        legend_html = f'<ul class="small" style="list-style:none;padding-left:0;margin:8px 0">{"".join(lic_legend)}</ul>'
        data_table_inner = (
            f'{legend_html}<div class="tscroll"><table><tr><th>File</th><th>Size</th></tr>'
            f'{"".join(grp_rows)}</table></div>'
        )
        data_files_block = (
            f'<details class="targets"><summary><b>All {len(data_items)} source data files</b> '
            f'(downloaded on demand by figure)</summary>{data_table_inner}</details>'
        )
    else:
        data_rows = "".join(
            f"<tr><td>{e(d.get('title') or d['id'])}</td>"
            f"<td>{e('controlled' if d.get('access') == 'controlled' else fmt_bytes(d.get('size', 0)))}</td>"
            f"<td>{e(d.get('source', ''))}</td><td>{linkify(d.get('license', 'not recorded'))}</td></tr>"
            for d in data_items
        )
        data_files_block = f'<div class="tscroll"><table><tr><th>File</th><th>Size</th><th>Source</th><th>Terms</th></tr>{data_rows}</table></div>'

    # 8. Cite (paper first, pack archive DOI second)
    cite_paper_prefix = ", ".join(x for x in (e(authors_plain) if authors_plain else "", e(jn_yr) if jn_yr else "") if x)
    cite_paper_line = (f"{cite_paper_prefix}. " if cite_paper_prefix else "") + f'"{e(card["title"])}." {ids_line}'

    # 9. Tags & usage counts (exact counts shown from day one, including 0)
    grouped_tags = _grouped_tags_html(card.get("tags"))
    u = _public_usage(card.get("usage"), is_new=_card_is_new(card))
    hover_txt = _downloads_hover_text(u)
    usage_section = (
        f'<p class="small mut"><span class="usage-counts" title="{e(hover_txt)}">'
        f'{u["people_views"]:,} views by people, '
        f'{u["agent_views"]:,} by AI agents, {u["downloads"]:,} downloads</span> · '
        f'<a href="{up}about/#how-we-count">How we count</a></p>'
    )
    tags_and_counts = (
        f'<h2>Tags</h2>{grouped_tags}{usage_section}'
        if grouped_tags else f'<h2>Usage</h2>{usage_section}'
    )

    comments = _sanitize_approved_comments(card.get("comments"))
    c_cards = []
    for cm in comments:
        who_html = f'<b>{e(cm["name"])}</b> · ' if cm.get("name") else ""
        id_attr = f' data-comment-id="{e(cm["id"])}"' if cm.get("id") else ""
        c_cards.append(
            f'<article class="comment-card"{id_attr}>'
            f'<div class="comment-meta">{who_html}<time datetime="{e(cm["date"])}">{e(cm["date"])}</time></div>'
            f'<p class="comment-body">{e(cm["body"])}</p>'
            f'</article>'
        )
    # "Did this pack work for you?" (the PI, 2026-11-30): live counts; a thumbs down opens the problem box.
    fb = card.get("feedback") or {}
    pack_feedback_html = (
        f'<section class="pack-feedback" data-feedback-doi="{e(doi)}"><span class="fb-q">Did this pack work for you?</span>'
        f'<button type="button" class="btn-fb" data-feedback-value="up" aria-label="Yes, it worked">👍 '
        f'<span class="fb-n" data-fb-count="up">{int(fb.get("up") or 0)}</span></button>'
        f'<button type="button" class="btn-fb" data-feedback-value="down" aria-label="No, something went wrong">👎 '
        f'<span class="fb-n" data-fb-count="down">{int(fb.get("down") or 0)}</span></button>'
        f'<span class="fb-status" role="status" aria-live="polite"></span>'
        f'<div class="turnstile-slot" data-turnstile-slot></div></section>'
    )
    # Always present (hidden while empty) so a new comment shows at once without a site build.
    comments_section = (
        f'<section id="comments" class="comments-section" data-comments-doi="{e(doi)}"{"" if c_cards else " hidden"}>'
        f'<h2>Comments</h2><div class="comment-list">{"".join(c_cards)}</div></section>'
    )

    # 10. Unified comment & Report a problem box (no account or email; falls back to GitHub without JS)
    problem_qs = urllib.parse.urlencode({"title": f"Pack problem: {doi}", "doi": doi})
    problem_url = f"https://github.com/{repo}/issues/new?template=pack-problem.yml&{problem_qs}"
    gh_new_issue = f"https://github.com/{repo}/issues/new"
    feedback_section = (
        f'<section id="report-problem" class="intake-box">'
        f'<h2>Leave a comment or report a problem</h2>'
        f'<p class="intake-lead">Share how this pack worked on your data, or tell us if a figure, command, or number looks wrong.</p>'
        f'<form class="rp-intake-form" data-rp-form="comment" data-doi="{e(doi)}" data-repo="{e(repo)}" '
        f'data-fallback-href="{e(problem_url)}" action="{e(gh_new_issue)}" method="get">'
        f'<input type="hidden" name="template" value="pack-problem.yml">'
        f'<input type="hidden" name="title" value="{e("Pack problem: " + doi)}">'
        f'<input type="hidden" name="doi" value="{e(doi)}">'
        f'<fieldset class="intake-kind-group">'
        f'<legend class="sr-only">Message type</legend>'
        f'<label class="kind-pill on"><input type="radio" name="kind" value="comment" checked><span>Comment on this pack</span></label>'
        f'<label class="kind-pill"><input type="radio" name="kind" value="problem"><span>Something is wrong</span></label>'
        f'</fieldset>'
        f'<div class="form-field">'
        f'<label for="comment-name">Name <span class="mut small">(optional)</span></label>'
        f'<input id="comment-name" name="name" type="text" maxlength="80" autocomplete="off" placeholder="Optional display name">'
        f'</div>'
        f'<div class="form-field">'
        f'<label for="comment-body">Message</label>'
        f'<textarea id="comment-body" name="body" rows="4" maxlength="2000" required '
        f'placeholder="What did you run or find, or which figure or command had a problem?"></textarea>'
        f'</div>'
        f'<p class="form-help">No account or email needed — please don\'t include email addresses.</p>'
        f'<div class="turnstile-slot" data-turnstile-slot></div>'
        f'<div class="form-actions">'
        f'<button type="submit" class="btn-primary form-submit">Post comment</button>'
        f'<a class="form-gh-fallback" href="{e(problem_url)}" rel="noopener">Open on GitHub instead</a>'
        f'</div>'
        f'<div class="form-status" role="status" aria-live="polite"></div>'
        f'</form>'
        f'</section>'
    )

    # Schema.org Dataset JSON-LD in <head>
    ld_str = (
        json.dumps(paper_jsonld(card, base), separators=(",", ":"))
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
    )
    ld_head = f'<script type="application/ld+json">{ld_str}</script>'

    body = f"""
<h1 class="paper-h1">{e(card['title'])}</h1>
{authors_block}
{journal_ids_block}
{_release_html(card)}
<h2>What you can do with this pack</h2>
{what_sentences}
<h2>Copy this into your AI agent</h2>
<div class="prompt-wrap">
<div class="prompt-bar">
<div class="tabs" role="tablist" aria-label="AI agent">{tabs}</div>
<button type="button" class="copy" data-label="Copy prompt" onclick="cp('{pid}',this)">Copy prompt</button>
</div>
<p class="prompt-how" id="how">{e(next(iter(HOW.values())))}</p>
<pre class="prompt" id="{pid}">{e(copy_prompt(card, base))}</pre>
</div>
<p class="small mut">Run it in an empty folder. {e(cost_text(res))} Your agent asks you once whether to run on your computer or on a computing cluster. Or from a terminal: <code>{e(install)} get {e(doi)}{e(src_arg)}</code></p>
<h2>Figures it reproduces</h2>
{_figures_pdf_html(card)}{fig_html}
<div class="tscroll"><table class="t-tbl"><tr><th>Recipe</th><th>Panel</th><th>What it shows and how close our numbers are</th><th>Data</th><th>Memory</th><th>Runs on</th><th>Time</th></tr>{rec_rows}{tot_row}</table></div>
{targets_html}
{questions_section}
<h2>Data and terms</h2>
<div class="note"><b>Where the data stay:</b> RunPapers never re-hosts raw data. Your agent downloads only the files a figure needs straight from {e(sources_txt)} and verifies every checksum locally.<br><b>Terms:</b> {terms_inline}. Check these terms before commercial use or publication.</div>
{data_files_block}
<h2>Cite</h2>
<ol class="small">
<li><b>Paper:</b> {cite_paper_line}</li>
<li><b>Pack:</b> {_pack_cite_html(card, base)}</li>
</ol>
{_versions_html(card)}
{tags_and_counts}
{pack_feedback_html}
{comments_section}
{feedback_section}
<p class="small mut">Something wrong? <a href="#report-problem" data-select-kind="problem">Report a problem</a> (<a href="{e(problem_url)}" rel="noopener">or on GitHub</a>) · For AI agents: <a href="index.md">index.md</a> · <a href="AGENT.md">AGENT.md</a> · <a href="pack.json">pack.json</a></p>
"""
    return page(
        f"{card['title']} · RunPapers",
        body,
        depth=depth,
        desc=card.get("summary", ""),
        md_twin="index.md",
        extra_scripts=(f"{up}forms.js",),
        active="papers",
        base=base,
        repo=repo,
        extra_head=ld_head,
        turnstile_sitekey=turnstile_sitekey,
    )


_CHANGELOG_H2_RX = re.compile(r"^##\s+\[?v?(\d+\.\d+\.\d+)\]?(?:\s*(?:\(([^)]+)\)|[—–-]\s*(.+)))?\s*$")
_CHANGELOG_TOP_HEADING_RX = re.compile(r"^#{1,2}\s+\S")
_CHANGELOG_LINK_DEF_RX = re.compile(r"^\[[^\]]+\]:\s+\S+")
_HTML_COMMENT_RX = re.compile(r"<!--.*?-->", re.S)


def _semver_key(ver):
    m = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", str(ver or "").strip().lstrip("v"))
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def parse_changelog_sections(text):
    """Parse `## [v]<version> (YYYY-MM-DD)` / Keep-a-Changelog sections from `CHANGELOG.md`."""
    cleaned = _HTML_COMMENT_RX.sub(" ", str(text or ""))
    sections = []
    cur = None
    in_fence = False
    for raw_line in cleaned.splitlines():
        s = raw_line.strip()
        if s.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = _CHANGELOG_H2_RX.match(s)
        if m:
            ver = m.group(1)
            raw_date = (m.group(2) or m.group(3) or "").strip() or None
            cur = {"version": ver, "date": raw_date, "notes": []}
            sections.append(cur)
            continue
        if _CHANGELOG_TOP_HEADING_RX.match(s):
            cur = None
            continue
        if cur is None or not s or s.startswith("#") or _CHANGELOG_LINK_DEF_RX.match(s):
            continue
        note = re.sub(r"^[-*+]\s+", "", s).strip()
        if note:
            cur["notes"].append(note)
    return [sec for sec in sections if sec.get("notes") or sec.get("date")]


def _versions_entries(card):
    cl_list = [c for c in (card.get("changelog") or []) if isinstance(c, dict) and c.get("version")]
    rel_list = [r for r in (card.get("releases") or []) if isinstance(r, dict) and r.get("version")]
    if not cl_list and len(rel_list) <= 1:
        return []
    pub_rel = card.get("release") if isinstance(card.get("release"), dict) else None
    max_key = _semver_key(pub_rel.get("version")) if (pub_rel and pub_rel.get("version")) else None

    rel_by_ver = {str(r["version"]): r for r in rel_list}
    cl_by_ver = {}
    for c in cl_list:
        v = str(c["version"])
        vk = _semver_key(v)
        if max_key is not None and vk is not None and vk > max_key:
            continue
        cl_by_ver.setdefault(v, c)

    ordered_vers = []
    seen = set()
    for c in cl_list:
        v = str(c["version"])
        if v in cl_by_ver and v not in seen:
            seen.add(v)
            ordered_vers.append(v)
    for r in reversed(rel_list):
        v = str(r["version"])
        vk = _semver_key(v)
        if max_key is not None and vk is not None and vk > max_key:
            continue
        if v not in seen:
            seen.add(v)
            ordered_vers.append(v)
    ordered_vers.sort(key=lambda v: (_semver_key(v) or (0, 0, 0)), reverse=True)

    out = []
    for ver in ordered_vers:
        r_info = rel_by_ver.get(ver) or (pub_rel if pub_rel and str(pub_rel.get("version")) == ver else {}) or {}
        c_info = cl_by_ver.get(ver) or {}
        pub_at = str(r_info.get("published_at") or "").strip()
        date_val = c_info.get("date") or (pub_at[:10] if re.match(r"^\d{4}-\d{2}-\d{2}", pub_at) else None)
        v_doi = str(r_info.get("doi") or "").strip() or None
        notes = list(c_info.get("notes") or [])
        if not notes and ver == "0.1.0":
            notes = ["Initial release."]
        out.append({
            "version": ver,
            "date": date_val,
            "doi": v_doi,
            "notes": notes,
        })
    return out


def _versions_html(card):
    entries = _versions_entries(card)
    if not entries:
        return ""
    rows = []
    for it in entries:
        date_bit = f" ({e(it['date'])})" if it.get("date") else ""
        doi_bit = (
            f' · <a href="https://doi.org/{e(it["doi"])}" rel="noopener">doi:{e(it["doi"])}</a>'
            if it.get("doi")
            else ""
        )
        notes_txt = "; ".join(it.get("notes") or [])
        note_bit = f" — {e(notes_txt)}" if notes_txt else ""
        rows.append(f"<li><b>v{e(it['version'])}</b>{date_bit}{doi_bit}{note_bit}</li>")
    return f'<section id="versions"><h2>Versions</h2><ul class="small">{"".join(rows)}</ul></section>'


def _versions_md(card):
    entries = _versions_entries(card)
    if not entries:
        return []
    lines = ["", "## Versions", ""]
    for it in entries:
        date_bit = f" ({_escape_md_comment(it['date'])})" if it.get("date") else ""
        doi_bit = f" · https://doi.org/{it['doi']}" if it.get("doi") else ""
        notes_txt = "; ".join(_escape_md_comment(n) for n in (it.get("notes") or []))
        note_bit = f" — {notes_txt}" if notes_txt else ""
        lines.append(f"- **v{_escape_md_comment(it['version'])}**{date_bit}{doi_bit}{note_bit}")
    return lines


def _pack_cite(card, base):
    r = card.get("release") or {}
    ver = r.get("version") or card["version"]
    v_doi = str(r.get("doi") or "").strip()
    c_doi = str(r.get("concept_doi") or "").strip()
    where = f"https://doi.org/{v_doi}" if v_doi else f"{base}/{ids.page_path(card['doi'])}/"
    cite = f"RunPapers pack for {card['doi']}, version {ver}, {where}"
    if c_doi and c_doi != v_doi:
        cite += f" (concept DOI for all versions, resolves to latest: https://doi.org/{c_doi})"
    return cite


def _pack_cite_html(card, base):
    return linkify(_pack_cite(card, base))


def _release_html(card):
    r = card.get("release")
    new_html = '<span class="flag-new">New</span>' if _card_is_new(card) else ""
    if not r:
        return f'<p class="small">{new_html}</p>' if new_html else ""
    links = [f'archived on Zenodo: <a href="https://doi.org/{e(r["doi"])}" rel="noopener">doi:{e(r["doi"])}</a>' if r.get("doi") else "",
             f'<a href="{e(r["huggingface"])}" rel="noopener">Hugging Face dataset</a>' if r.get("huggingface") else "",
             (f'<a href="{e(r["github"])}" rel="noopener">'
              f'{"GitHub release" if "/releases/" in str(r["github"]) else "Source on GitHub"}</a>') if r.get("github") else ""]
    prefix = f"{new_html} " if new_html else ""
    link_part = f": {' · '.join(x for x in links if x)}" if any(links) else ""
    rel_line = f'<p class="small">{prefix}Released v{e(r["version"])}{link_part}</p>'
    if r.get("update_in_progress"):
        rel_line += f'\n<p class="small mut">Version v{e(r["version"])} (an update is being checked).</p>'
    return rel_line


def _published_releases_manifest(pk, github_repo="runpapers/runpapers", hf_org="RunPapers"):
    from .release import figures_pdf_meta, zip_urls
    rel_rec = record(pk, "release") or {}
    if isinstance(rel_rec.get("hold"), dict) and rel_rec["hold"].get("active"):
        return []
    out = []
    for x in rel_rec.get("releases") or []:
        pub = (x.get("published") or {}) if isinstance(x, dict) else {}
        if not (set(pub) & PUBLIC_TARGETS):
            continue
        z, h, g = pub.get("zenodo") or {}, pub.get("huggingface") or {}, pub.get("github") or {}
        pub_times = sorted(
            info["at"]
            for tgt, info in pub.items()
            if tgt in PUBLIC_TARGETS and isinstance(info, dict) and info.get("at")
        )
        pub_at = pub_times[0] if pub_times else x.get("built")
        out.append({
            "version": x["version"],
            "pack_hash": x.get("pack_hash"),
            "zip": x.get("zip"),
            "zip_sha256": x.get("zip_sha256"),
            "zip_urls": zip_urls(x, slug=pk.slug, github_repo=github_repo),
            "figures_pdf": figures_pdf_meta(x, slug=pk.slug, github_repo=github_repo, hf_org=hf_org),
            "doi": z.get("doi"),
            "concept_doi": z.get("concept_doi"),
            "zenodo": z.get("url"),
            "github": g.get("url"),
            "github_tag": g.get("tag"),
            "huggingface": h.get("url"),
            "huggingface_tag": h.get("tag"),
            "published_at": pub_at,
        })
    return out


def _snapshot_resources(src_pk, pub_hash, l1_root, l1_rec, ut_rec):
    """Compute resource estimates + measured L1/usertest values for a materialized published snapshot."""
    out_dir = Path(l1_root) / src_pk.slug if l1_root else None
    l1_cur = (l1_rec or {}) if (l1_rec or {}).get("pack_hash") == pub_hash else {}
    l1_recs = l1_cur.get("recipes") or {}
    recs = {}
    rows = []
    for r in src_pk.recipes:
        rid = r["id"]
        decl = src_pk.recipe_needs(r)
        run_rec = None
        if out_dir and out_dir.is_dir():
            cand = read_json(out_dir / rid / "result.json")
            if cand and cand.get("pack_hash") in (None, pub_hash) and (cand.get("pass") or cand.get("status") == "ok"):
                run_rec = cand
        if run_rec is None:
            lr = l1_recs.get(rid)
            if isinstance(lr, dict) and lr.get("pack_hash", pub_hash) == pub_hash and (lr.get("pass") or lr.get("status") == "ok"):
                run_rec = lr
        rss_mb = run_rec.get("peak_rss_mb") if run_rec else None
        secs = run_rec.get("seconds") if run_rec else None
        mem_gb = _measured_mem_gb(rss_mb) if rss_mb is not None else decl["memory_gb"]
        mins = _measured_minutes(secs) if secs is not None else decl["minutes"]
        measured = rss_mb is not None or secs is not None
        rows.append({"id": rid, "data": decl["data"], "memory_gb": mem_gb, "gpu": decl["gpu"], "minutes": mins, "measured": measured})
        recs[rid] = {
            "data_bytes": decl["data_bytes"],
            "memory_gb": mem_gb,
            "gpu": decl["gpu"],
            "minutes": mins,
            "measured": measured,
            "seconds": secs,
            "peak_ram_mb": rss_mb,
            "where": (l1_recs.get(rid) or {}).get("where") or ((run_rec or {}).get("where")),
        }
    outputs_bytes = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file()) if (out_dir and out_dir.is_dir()) else None
    tot_min = round(sum(x["minutes"] for x in rows), 2)
    if isinstance(tot_min, float) and tot_min.is_integer():
        tot_min = int(tot_min)
    ut_runs = [
        r for r in ((ut_rec or {}).get("runs") or [])
        if r.get("pass") and r.get("seconds") and r.get("version") == src_pk.version
    ]
    agent_min = None
    if ut_runs:
        m = sorted(r["seconds"] for r in ut_runs)
        agent_min = [round(m[0] / 60), round(m[-1] / 60)]
    env_bytes = 300_000_000
    data_bytes = src_pk.data_bytes()
    max_mem = max((x["memory_gb"] for x in rows), default=0)
    return {
        "data_bytes": data_bytes,
        "env_bytes": env_bytes,
        "outputs_bytes": outputs_bytes,
        "disk_bytes": data_bytes + (outputs_bytes or 0) + env_bytes,
        "memory_gb": max_mem,
        "gpu": any(x["gpu"] for x in rows),
        "recipe_minutes": tot_min,
        "peak_ram_gb": max_mem if any(x["measured"] for x in rows) else None,
        "agent_minutes": agent_min,
        "measured_on": l1_cur.get("platform"),
        "hpc_recipes": [r["id"] for r in src_pk.recipes if not fits_ci(src_pk, r)],
        "recipes": recs,
    }


def robots_txt(base):
    """robots.txt welcoming search engines, user-triggered AI agents, and AI training crawlers."""
    b = base.rstrip("/")
    return (
        "# RunPapers robots.txt — search engines, user-triggered AI agents, and AI training crawlers are allowed.\n"
        "User-agent: *\n"
        "Allow: /\n"
        "Content-Signal: search=yes, ai-input=yes, ai-train=yes\n"
        "\n"
        f"Sitemap: {b}/sitemap.xml\n"
    )


def sitemap_xml(cards, base):
    """XML sitemap listing canonical public pages and available paper packs only."""
    b = base.rstrip("/")
    entries = [
        (f"{b}/", None),
        (f"{b}/papers/", None),
        (f"{b}/requests/", None),
        (f"{b}/guide/", None),
        (f"{b}/about/", None),
    ]
    for c in sorted(cards, key=lambda x: x["slug"]):
        pub = str(c.get("published_at") or "").strip()
        lastmod = pub[:10] if re.match(r"^\d{4}-\d{2}-\d{2}", pub) else None
        entries.append((f"{b}/{ids.page_path(c['doi'])}/", lastmod))
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
    ]
    for loc, lastmod in entries:
        lm = f"<lastmod>{e(lastmod)}</lastmod>" if lastmod else ""
        lines.append(f"  <url><loc>{e(loc)}</loc>{lm}</url>")
    lines.append("</urlset>\n")
    return "\n".join(lines)


def _home_sort_key(c):
    return (c.get("published_at") or "", c.get("year") or 0, c["title"])


def home_html(cards, new_req):
    sorted_cards = sorted(cards, key=_home_sort_key, reverse=True)[:10]
    if sorted_cards:
        rows = []
        for c in sorted_cards:
            entry = {
                "doi": c["doi"],
                "pmid": c.get("pmid"),
                "slug": c["slug"],
                "title": c["title"],
                "first_author": c.get("first_author"),
                "journal": c.get("journal"),
                "year": c.get("year"),
                "summary": c.get("summary"),
                "tags": c.get("tags"),
                "panels": [r.get("panel") for r in c.get("recipes", []) if r.get("panel")],
                "published_at": c.get("published_at"),
                "usage": c.get("usage"),
            }
            rows.append(papers_page._available_row_html(entry, href_prefix="papers/", about_prefix="about/"))
        papers_block = "".join(rows)
        if len(cards) > len(sorted_cards):
            papers_block += f'<p class="small"><a href="papers/">Browse all {len(cards)} available papers</a></p>'
    else:
        papers_block = (
            '<div class="empty-panel">'
            '<p><b>No packs are available yet.</b> The first packs are in final checks against their published figures.</p>'
            '<p class="small mut">See what is being built on <a href="papers/">Papers</a> or vote for what comes next on <a href="requests/">Requests</a>.</p>'
            '</div>'
        )
    return f"""<section class="hero">
<h1>Reproduce the paper. Then ask your own question.</h1>
<p class="hero-lead">Pick a paper, copy one prompt into your AI agent, and watch it reproduce a figure from the original data. Then ask it anything the data can answer.</p>
<form class="home-search" action="papers/" method="get">
<input type="search" name="q" placeholder="Search by title, DOI, PMID, gene, cell type or species" aria-label="Search papers">
<button type="submit" class="btn-primary">Search</button>
</form>
</section>
<ol class="steps">
<li><span class="step-num">1</span><span class="step-body">Find a paper.</span></li>
<li><span class="step-num">2</span><span class="step-body">Copy its prompt into your AI agent, in an empty folder.</span></li>
<li><span class="step-num">3</span><span class="step-body">See the figure and the paper's numbers next to your agent's. Then ask your own question.</span></li>
</ol>
<p class="small mut">New to AI agents? Read the <a href="guide/">step-by-step guide</a> or see <a href="about/">how every pack is checked</a>.</p>
<h2>Newest available papers</h2>
{papers_block}
<div class="callout">
<p><b>Can't find your paper?</b> Request it — no account needed. Papers with the most votes are built first.</p>
<div class="callout-actions">
<a class="btn-primary" href="requests/#request-paper">Request a paper</a>
<a class="btn-secondary" href="requests/">See requested papers</a>
</div>
</div>"""


def index_md(cards, base, install, repo="runpapers/runpapers"):
    lines = [
        "# RunPapers", "",
        "Reproduce the paper. Then ask your own question.", "",
        "Pick a paper, copy one prompt into your AI agent, and watch it reproduce a figure from the original data. "
        "Then ask it anything the data can answer.", "",
        "1. Find a paper.",
        "2. Copy its prompt into your AI agent, in an empty folder.",
        "3. See the figure and the paper's numbers next to your agent's. Then ask your own question.", "",
        f"Search and filter all papers: {base}/papers/index.md (`{base}/papers/search.json`).", "",
        "## Newest available papers", "",
    ]
    if cards:
        for c in sorted(cards, key=_home_sort_key, reverse=True):
            u = _public_usage(c.get("usage"), is_new=_card_is_new(c))
            new_txt = " · New" if u["is_new"] else ""
            pmid_txt = f" · PMID {c['pmid']}" if c.get("pmid") else ""
            usage_txt = f" · {u['people_views']:,} views by people, {u['agent_views']:,} by AI agents, {u['downloads']:,} downloads"
            lines.append(
                f"- [{c['title']}]({base}/{ids.page_path(c['doi'])}/index.md){new_txt} — "
                f"{c.get('first_author', '')} et al., {c.get('journal', '')} {c.get('year', '')} · "
                f"DOI {c['doi']}{pmid_txt}{usage_txt}"
            )
    else:
        lines.append("- No packs available yet.")
    lines += [
        "",
        "## Request a paper",
        "",
        f"Can't find your paper? Request it: {requests_issue_url(repo)} (or see {base}/requests/index.md; `{install} request <DOI or PMID>`). "
        "Papers with the most votes are built first.",
    ]
    return "\n".join(lines) + "\n"


def about_html(install, repo="runpapers/runpapers"):
    return f"""<h1>About RunPapers</h1>
<p>RunPapers makes published papers usable by any scientist, programmer or not. For each paper we build a pack: the
paper's numbers, the original data's location, and tested instructions for AI agents. You copy one prompt into your own
agent (Claude Code, Codex, Antigravity or another one that can run commands), and in a few minutes it reproduces a
figure from the original data and shows the paper's numbers next to its own. Then it is your analyst: ask it new
questions about the same data. We check every pack against the paper before it is listed. RunPapers is free, open source
and non-profit; we never see your questions and never run a model for you.</p>
<div class="cards-grid">
<div class="info-card"><b>Your own AI agent</b>You use the agent already on your computer. RunPapers runs no model, requires no account, and never sees your prompts or results.</div>
<div class="info-card"><b>Every figure open data support</b>Each pack covers all main-figure panels supported by open data. Copying a pack downloads no raw data up front; each figure downloads only the files it needs.</div>
<div class="info-card"><b>Biological guardrails</b>Every pack spells out the biological replicate unit (donors or animals, never individual cells), batch or dissection confounders, and questions the data cannot answer.</div>
</div>
<h2 id="verification">How we check every pack before listing</h2>
<p>Only checked and archived packs appear on RunPapers:</p>
<ul>
<li>Every figure script re-runs from the original public data and matches the numbers printed in the paper.</li>
<li>A second reviewer who did not build the pack compares every reproduced panel side by side with the published figure and audits the target numbers and guardrails.</li>
<li>Fresh AI agents from multiple providers, given only the copied prompt in an empty folder, reproduce a figure and answer held-out test questions before a permanent archive record is published.</li>
<li>When a published paper's text and table disagree slightly with each other, the pack states that openly rather than hiding it.</li>
</ul>
<h2 id="data-terms">Original data and terms</h2>
<p>RunPapers never re-hosts scientific data and never redistributes copyrighted figure images unless the paper's license permits it. Each pack points to the original public archive (such as the Allen Brain Cell Atlas, NCBI Gene Expression Omnibus, CELLxGENE, NeMO, Zenodo or Figshare) with exact byte sizes and checksums.</p>
<p>Every dataset keeps its original repository's terms of use rather than being assumed to be unrestricted. For example, datasets from the <b>Allen Brain Cell Atlas</b> are governed by the <a href="https://alleninstitute.org/terms-of-use/" rel="noopener">Allen Institute Terms of Use</a> (noncommercial research use, citing both the paper and the Atlas). Controlled-access human datasets are never downloaded automatically; packs explain how to apply for access instead.</p>
<h2 id="how-we-count">How we count</h2>
<p>Every available paper shows its real usage numbers from day one, including zero (<code>0 views by people, 0 by AI agents, 0 downloads</code>), updated nightly without cookies or personal data storage:</p>
<ul>
<li><b>Paper statuses and history:</b> Every known paper has one of four public statuses — <b>Requested</b> (an open community request, ordered by votes), <b>In progress</b> (while we build and check the pack against the published figures; internal build steps are never shown), <b>Available</b> (checked and archived, with a <b>New</b> label for 7 days after its first release), or <b>Not possible</b> (with the reason, such as closed data or restrictive terms). Every status change is appended permanently to an open history log on the repository's <code>stats</code> branch.</li>
<li><b>Views by people:</b> Browser page views of HTML pages, counted at most once per visitor per page per hour using a daily-salted hash of address and browser (one-way, and it changes every day); that hash is kept for at most 2 hours to recognise a repeat visit, then deleted. No cookies are set and no IP addresses or personal identifiers are kept anywhere.</li>
<li><b>Views by AI agents:</b> Fetches of a paper's <code>AGENT.md</code> setup instructions (which every copied prompt makes) or its plain-text <code>.md</code> twin by user-triggered AI agents and command-line clients, counted at most once per client per hour. Automated search-engine and AI-training crawlers are recorded separately for internal diagnostics and are never shown in public counts.</li>
<li><b>Downloads:</b> Completed pack fetches via <code>rp get</code> (<code>{e(install)} get</code>) plus unique downloads on Zenodo, dataset downloads on Hugging Face, and release archive downloads on GitHub, shown as one total with the four-source breakdown on hover.</li>
<li><b>Votes and reader comments:</b> Votes on requested papers are shown as one combined number equal to website votes on <code>runpapers.com</code> (counted at most once per browser and network per day without sign-in or cookies) plus thumbs-up reactions on the paper's GitHub request issue, with both sources kept separate internally and shown on hover (<code>N on runpapers.com, M on GitHub</code>). Reader comments require no account or email, appear as soon as they are posted, and show only the date, optional display name, and comment text; maintainers remove spam, abuse and personal details. Each paper page also asks “Did this pack work for you?”: a thumbs up or down counts once per browser and network per paper per day.</li>
<li><b>Self-tests and spike checks:</b> Automated end-to-end health checks (<code>st-*</code> self-test requests) and internal verification runs are never counted. Any day where a paper's traffic exceeds 10 times its usual daily baseline is held out of public totals for maintainer review.</li>
</ul>
<h2 id="cite">Open source and citing</h2>
<p>All code and packs live openly on <a href="https://github.com/{e(repo)}" rel="noopener">GitHub</a>, with permanent pack releases archived on <a href="https://zenodo.org/communities/runpapers" rel="noopener">Zenodo</a> and <a href="https://huggingface.co/RunPapers" rel="noopener">Hugging Face</a>. Ask for a paper on <a href="../requests/">Requests</a> or read the <a href="../guide/">Guide</a> to get started. When publishing work made with a pack, cite the original paper first, the data repository as its terms require, and the pack's archive DOI.</p>"""


def about_md(install, repo="runpapers/runpapers"):
    lines = [
        "# About RunPapers", "",
        "RunPapers makes published papers usable by any scientist, programmer or not. For each paper we build a pack: the "
        "paper's numbers, the original data's location, and tested instructions for AI agents. You copy one prompt into your "
        "own agent (Claude Code, Codex, Antigravity or another one that can run commands), and in a few minutes it reproduces "
        "a figure from the original data and shows the paper's numbers next to its own. Then it is your analyst: ask it new "
        "questions about the same data. We check every pack against the paper before it is listed. RunPapers is free, open "
        "source and non-profit; we never see your questions and never run a model for you.", "",
        "## How we check every pack before listing", "",
        "- Every figure script re-runs from the original public data and matches the numbers printed in the paper.",
        "- A second reviewer who did not build the pack compares every reproduced panel side by side with the published figure.",
        "- Fresh AI agents from multiple providers reproduce a figure and answer held-out test questions from the copied prompt alone before release.",
        "- Discrepancies inside a published paper are documented openly rather than hidden.", "",
        "## Original data and terms", "",
        "RunPapers never re-hosts raw data. Your agent downloads files straight from their original public repositories with size "
        "and checksum verification, and each dataset keeps its source terms (for example, the Allen Brain Cell Atlas is under the "
        "Allen Institute Terms of Use: noncommercial research use with citation required, https://alleninstitute.org/terms-of-use/). "
        "Controlled-access datasets are never downloaded automatically.", "",
        "## How we count", "",
        "Every available paper shows its real usage numbers from day one, including zero (`0 views by people, 0 by AI agents, "
        "0 downloads`), updated nightly without cookies or personal data storage:", "",
        "- **Paper statuses and history:** Every known paper has one of four public statuses — **Requested** (an open community "
        "request, ordered by votes), **In progress** (while we build and check the pack against the published figures; internal "
        "build steps are never shown), **Available** (checked and archived, with a **New** label for 7 days after its first "
        "release), or **Not possible** (with the reason, such as closed data or restrictive terms). Every status change is "
        "appended permanently to an open history log on the repository's `stats` branch.",
        "- **Views by people:** Browser page views of HTML pages, counted at most once per visitor per page per hour using a "
        "daily-salted hash of address and browser (one-way, and it changes every day); that hash is kept for at most 2 hours to "
        "recognise a repeat visit, then deleted. No cookies are set and no IP addresses or personal identifiers are kept "
        "anywhere.",
        "- **Views by AI agents:** Fetches of a paper's `AGENT.md` setup instructions (which every copied prompt makes) or its "
        "plain-text `.md` twin by user-triggered AI agents and command-line clients, counted at most once per client per hour. "
        "Automated search-engine and AI-training crawlers are recorded separately for internal diagnostics and are never shown in "
        "public counts.",
        f"- **Downloads:** Completed pack fetches via `rp get` (`{install} get`) plus unique downloads on Zenodo, dataset "
        "downloads on Hugging Face, and release archive downloads on GitHub, shown as one total with the four-source breakdown on hover.",
        "- **Votes and reader comments:** Votes on requested papers are shown as one combined number equal to website votes on "
        "`runpapers.com` (counted at most once per browser and network per day without sign-in or cookies) plus thumbs-up "
        "reactions on the paper's GitHub request issue, with both sources kept separate internally and shown on hover "
        "(`N on runpapers.com, M on GitHub`). Reader comments require no account or email, appear as soon as they are "
        "posted, and show only the date, optional display name, and comment text; maintainers remove spam, abuse and "
        "personal details. Each paper page also asks \"Did this pack work for you?\": a thumbs up or down counts once per "
        "browser and network per paper per day.",
        "- **Self-tests and spike checks:** Automated end-to-end health checks (`st-*` self-test requests) and internal "
        "verification runs are never counted. Any day where a paper's traffic exceeds 10 times its usual daily baseline is held "
        "out of public totals for maintainer review.", "",
        "## Open source and citing", "",
        f"Code and packs: https://github.com/{repo} · Zenodo: https://zenodo.org/communities/runpapers · Hugging Face: https://huggingface.co/RunPapers. "
        f"Request or vote for a paper on the Requests page or with `{install} request <DOI or PMID>`. "
        "Cite the original paper first, the data repository per its terms, and the pack's archive DOI.",
    ]
    return "\n".join(lines) + "\n"


def _human_request_status(status_key, reason=None):
    norm_key = normalize_public_status_key(status_key)
    label = REQUEST_STATUS_LABELS[norm_key]
    if norm_key == "not_possible" and reason:
        return f"{label}: {reason}"
    return label


def _request_details(r, planned_entry=None):
    """One request row's paper details: the collection entry where there is one, else what `rp requests --sync`
    looked up (requests/meta.json via requests_log.summary). Same fields for every row on /requests/."""
    p = {k: r.get(k) for k in requests_log.META_KEYS if r.get(k)}
    p.update({k: v for k, v in (planned_entry or {}).items() if v})
    if r.get("title") and r.get("title") != r.get("doi"):
        p.setdefault("title", r["title"])
    return p


def _byline(p):
    """`First author et al., Journal Year`, from whatever of the three is known."""
    who = (p.get("first_author") or "").strip()
    where = " ".join(str(x) for x in (p.get("journal"), p.get("year")) if x)
    return ", ".join(x for x in ((who + " et al.") if who else "", where) if x)


def requests_html(reqs, planned, install, repo="runpapers/runpapers"):
    new_req = requests_issue_url(repo)
    items = []
    seen = set()
    for r in reqs:
        d = r["doi"]
        seen.add(d)
        p = _request_details(r, planned.get(d))
        wv, gv, tot_v = _vote_pair(r)
        items.append({
            "doi": d,
            "pmid": p.get("pmid"),
            "title": p.get("title") or d,
            "first_author": p.get("first_author"),
            "journal": p.get("journal"),
            "year": p.get("year"),
            "website_votes": wv,
            "github_votes": gv,
            "votes": tot_v,
            "status": r.get("status") or "requested",
            "status_reason": r.get("status_reason") or p.get("status_reason"),
            "issue_url": r.get("issue") or requests_issue_url(repo, d),
            "tags": p.get("tags"),
        })
    for d, p in planned.items():
        if d in seen:
            continue
        wv, gv, tot_v = _vote_pair(p)
        items.append({
            "doi": d,
            "pmid": p.get("pmid"),
            "title": p.get("title") or d,
            "first_author": p.get("first_author"),
            "journal": p.get("journal"),
            "year": p.get("year"),
            "website_votes": wv,
            "github_votes": gv,
            "votes": tot_v,
            "status": p.get("status") or "requested",
            "status_reason": p.get("status_reason"),
            "issue_url": requests_issue_url(repo, d),
            "tags": p.get("tags"),
        })
    items.sort(key=lambda x: (-x["votes"], -(int(x["year"] or 0)), str(x["title"]).lower(), x["doi"]))

    if items:
        cards_out = []
        for item in items:
            st = normalize_public_status_key(item["status"])
            wv = item["website_votes"]
            gv = item["github_votes"]
            votes = item["votes"]
            vote_hover = _votes_hover_text(wv, gv)
            vote_word = "1 vote" if votes == 1 else f"{votes:,} votes"
            status_lbl = _human_request_status(st, item.get("status_reason"))
            pill_txt = f"{status_lbl}, {vote_word}" if st not in ("available", "not_possible") and votes > 0 else (
                f"Requested, {vote_word}" if st == "requested" else status_lbl
            )
            action_txt = "Details on GitHub" if st == "not_possible" else (
                "View pack" if st == "available" else "Vote on GitHub"
            )
            action_href = f"../{ids.page_path(item['doi'])}/" if st == "available" else item["issue_url"]
            action_rel = "" if st == "available" else ' rel="noopener"'
            vote_btn_html = (
                f'<button type="button" class="btn-vote" data-vote-doi="{e(item["doi"])}" '
                f'data-website-votes="{wv}" data-github-votes="{gv}" '
                f'data-fallback-href="{e(action_href)}" aria-label="Vote for {e(item["title"])}">Vote</button>'
                if st not in ("available", "not_possible")
                else ""
            )
            feedback_html = '<span class="vote-feedback" role="status" aria-live="polite"></span>' if st not in ("available", "not_possible") else ""
            status_data_attrs = (
                f' data-vote-status-doi="{e(item["doi"])}" data-status-kind="{e(st)}" '
                f'data-status-label="{e(status_lbl)}" data-website-votes="{wv}" data-github-votes="{gv}"'
            )
            hold_note_html = (
                f'<p class="paper-summary">{e(item["status_reason"])}</p>'
                if st == "in_progress" and item.get("status_reason")
                else ""
            )
            cards_out.append(
                f'<article class="paper-row paper-row-requested" data-doi="{e(item["doi"])}" data-status="{e(st)}">'
                f'<div class="paper-title-line"><span class="paper-title">{e(item["title"])}</span></div>'
                f'{papers_page._citation_html(item)}'
                f'{hold_note_html}'
                f'<div class="paper-req-line"><span class="req-status"{status_data_attrs} title="{e(vote_hover)}">{e(pill_txt)}</span>'
                f'{vote_btn_html}'
                f'<a class="vote-link" href="{e(action_href)}"{action_rel}>{e(action_txt)}</a>'
                f'{feedback_html}</div>'
                f'{papers_page._tags_html(item.get("tags"))}'
                f'</article>'
            )
        list_html = f'<div class="req-list">{"".join(cards_out)}</div>'
    else:
        list_html = '<div class="empty-panel"><p>No paper requests yet. Use the form above to suggest the first one.</p></div>'

    gh_new_issue = f"https://github.com/{repo}/issues/new"
    request_box = (
        f'<section id="request-paper" class="intake-box">'
        f'<h2>Request a paper</h2>'
        f'<p class="intake-lead">Enter a DOI, PMID, or paper title — if it is already requested, we add your vote instead of creating a duplicate.</p>'
        f'<form class="rp-intake-form" data-rp-form="request" data-repo="{e(repo)}" '
        f'data-fallback-href="{e(new_req)}" action="{e(gh_new_issue)}" method="get">'
        f'<input type="hidden" name="template" value="request-paper.yml">'
        f'<input type="hidden" name="labels" value="request">'
        f'<input type="hidden" name="title" value="Paper request:">'
        f'<div class="form-field">'
        f'<label for="req-query">DOI, PMID, or paper title</label>'
        f'<input id="req-query" name="doi" type="text" maxlength="300" required autocomplete="off" '
        f'placeholder="10.1038/... or PMID or paper title">'
        f'</div>'
        f'<div class="form-field">'
        f'<label for="req-why">Why this paper? <span class="mut small">(optional)</span></label>'
        f'<textarea id="req-why" name="why" rows="2" maxlength="500" '
        f'placeholder="Which figure or biological question do you want to explore?"></textarea>'
        f'</div>'
        f'<p class="form-help">No account or email needed — please don\'t include email addresses.</p>'
        f'<div class="turnstile-slot" data-turnstile-slot></div>'
        f'<div class="form-actions">'
        f'<button type="submit" class="btn-primary form-submit">Request paper</button>'
        f'<a class="btn-secondary" data-gh-request href="{e(new_req)}" rel="noopener">Or request on GitHub</a>'
        f'</div>'
        f'<div class="form-status" role="status" aria-live="polite"></div>'
        f'</form>'
        f'</section>'
    )

    return f"""<h1>Requested papers</h1>
<p class="mut">Ask for a paper you want to use with your agent, or vote on an existing request — no account needed.
Website votes and GitHub thumbs-up count together, and papers with the most votes are built first. We check every request
for open data and data terms before building.</p>
{request_box}
<ul class="status-legend" aria-label="Request statuses">
<li>Requested</li><li>In progress</li><li>Available</li><li>Not possible</li>
</ul>
<p class="small mut">You can also filter requested papers by species, tissue or cell, data type and disease on <a href="../papers/">Papers</a>, or print a request link from your agent with <code>{e(install)} request &lt;DOI or PMID&gt;</code>.</p>
{list_html}"""


def requests_md(reqs, planned, install, repo="runpapers/runpapers"):
    lines = [
        "# Requested papers", "",
        "Ask for a paper you want to use with your agent. Each thumbs-up on GitHub is a vote, and papers with the "
        "most votes are built first. We check every request for open data and data terms before building.", "",
        f"Request a paper: {requests_issue_url(repo)} (or `{install} request <DOI or PMID>`).", "",
    ]
    seen = set()
    rows = []
    for r in reqs:
        seen.add(r["doi"])
        p = _request_details(r, planned.get(r["doi"]))
        _, _, tot_v = _vote_pair(r)
        st_key = normalize_public_status_key(r.get("status"))
        reason_val = r.get("status_reason") or p.get("status_reason")
        rows.append((tot_v, _human_request_status(st_key, reason_val), st_key, reason_val,
                     r["doi"], p.get("title") or r["doi"], r.get("issue") or requests_issue_url(repo, r["doi"]), p))
    for d, p in planned.items():
        if d not in seen:
            _, _, tot_v = _vote_pair(p)
            st_key = normalize_public_status_key(p.get("status"))
            reason_val = p.get("status_reason")
            rows.append((tot_v, _human_request_status(st_key, reason_val), st_key, reason_val,
                         d, p.get("title") or d, requests_issue_url(repo, d), p))
    rows.sort(key=lambda x: (-x[0], x[5].lower(), x[4]))
    if not rows:
        lines.append("No paper requests yet.")
    else:
        for votes, st_lbl, st_key, reason_val, doi, title, issue, p in rows:
            vote_word = "1 vote" if votes == 1 else f"{votes:,} votes"
            note_bit = f" — {_escape_md_comment(reason_val)}" if (st_key == "in_progress" and reason_val) else ""
            by = _byline(p)
            ids_txt = f"DOI {doi}" + (f" · PMID {p['pmid']}" if p.get("pmid") else "")
            lines.append(f"- **{title}** — {by + ' · ' if by else ''}{ids_txt} · {st_lbl} ({vote_word}){note_bit} · Vote: {issue}")
    return "\n".join(lines) + "\n"


def _public_request_rows(raw_reqs, avail_dois, in_progress_dois, planned_map):
    out = []
    for r in raw_reqs:
        d = r["doi"]
        p_entry = planned_map.get(d) or {}
        p_st = normalize_public_status_key(p_entry.get("status"))
        if d in avail_dois:
            pub_st = "available"
        elif p_st == "not_possible":
            pub_st = "not_possible"
        elif d in in_progress_dois or p_st == "in_progress":
            pub_st = "in_progress"
        else:
            pub_st = "requested"
        row = {**r, "status": pub_st}
        if pub_st in ("not_possible", "in_progress") and not row.get("status_reason") and p_entry.get("status_reason"):
            row["status_reason"] = p_entry["status_reason"]
        out.append(row)
    return out


def build(
    reg,
    out=None,
    base_url=None,
    install_cmd=None,
    l1_dir=None,
    include_unreleased=False,
    stats_path=None,
    as_of=None,
    intake_path=None,
):
    cfg = reg.config.get("site", {})
    base = (base_url or cfg.get("base_url") or DEFAULT_BASE).rstrip("/")
    install = install_cmd or cfg.get("install_cmd") or "uvx runpapers"
    repo = reg.config.get("publish", {}).get("github_repo", "runpapers/runpapers")
    hf_org = reg.config.get("publish", {}).get("hf_org", "RunPapers")
    from .catalog import _planned_entry, _published_at, parse_skill_frontmatter
    from .release import active_hold, current, figures_pdf_meta, latest_published, materialize_published
    voc = vocab.load(root=reg.root)
    if intake_path is not None:
        inp = Path(intake_path)
    else:
        env_inp = os.environ.get("RUNPAPERS_INTAKE", "").strip()
        inp = Path(env_inp) if env_inp else (reg.root / "build" / "intake.json")
    intake_data = read_json(inp) if inp.is_file() else None
    web_votes_map = {}
    approved_comments_map = {}
    feedback_map = {}
    turnstile_sitekey = ""
    if isinstance(intake_data, dict):
        turnstile_sitekey = str(intake_data.get("turnstile_sitekey") or "").strip()
        for raw_d, counts in (intake_data.get("feedback") or {}).items():
            if str(raw_d).startswith("st-") or not isinstance(counts, dict):
                continue
            try:
                nd = reg.resolve(raw_d) or ids.normalize_doi(raw_d)
            except ids.IdError:
                continue
            feedback_map[nd] = {k: max(0, int(counts.get(k) or 0)) for k in ("up", "down")}
        web_votes_map = normalize_votes_map(intake_data.get("votes"), reg=reg)
        for raw_d, items in (intake_data.get("approved_comments") or {}).items():
            if str(raw_d).startswith("st-") or not isinstance(items, list):
                continue
            try:
                nd = reg.resolve(raw_d) or ids.normalize_doi(raw_d)
            except ids.IdError:
                continue
            cleaned = _sanitize_approved_comments(items)
            if cleaned:
                merged_cm = [*approved_comments_map.get(nd, ()), *cleaned]
                merged_cm.sort(key=lambda c: str(c.get("date") or ""))
                approved_comments_map[nd] = merged_cm

    if stats_path is not None:
        sp = Path(stats_path)
    else:
        env_sp = os.environ.get("RUNPAPERS_STATS", "").strip()
        sp = Path(env_sp) if env_sp else (reg.root / "build" / "stats.json")
    stats_data = read_json(sp) if sp.is_file() else None
    raw_stats_papers = (stats_data.get("papers") or {}) if isinstance(stats_data, dict) else {}
    alias_to_canon, _ = stats.doi_alias_map(reg)
    stats_papers = {}
    for raw_k, s_obj in raw_stats_papers.items():
        if not isinstance(s_obj, dict):
            continue
        ck = alias_to_canon.get(raw_k, raw_k)
        if ck not in stats_papers:
            stats_papers[ck] = json.loads(json.dumps(s_obj))
        else:
            prev_s = stats_papers[ck]
            prev_bd = prev_s.get("downloads_breakdown") or {}
            cur_bd = s_obj.get("downloads_breakdown") or {}
            pv = int(prev_s.get("people_views", prev_s.get("human_views", 0)) or 0) + int(s_obj.get("people_views", s_obj.get("human_views", 0)) or 0)
            av = int(prev_s.get("agent_views", 0) or 0) + int(s_obj.get("agent_views", 0) or 0)
            rg = int(prev_bd.get("rp_get", 0) or 0) + int(cur_bd.get("rp_get", 0) or 0)
            zen = max(int(prev_bd.get("zenodo", 0) or 0), int(cur_bd.get("zenodo", 0) or 0))
            hf = int(prev_bd.get("huggingface", 0) or 0) + int(cur_bd.get("huggingface", 0) or 0)
            gh = int(prev_bd.get("github", 0) or 0) + int(cur_bd.get("github", 0) or 0)
            frs = [str(x)[:10] for x in (prev_s.get("first_released"), s_obj.get("first_released")) if x and stats.DATE_RE.fullmatch(str(x)[:10])]
            prev_s.update({
                "people_views": pv,
                "human_views": pv,
                "agent_views": av,
                "downloads": rg + zen + hf + gh,
                "downloads_breakdown": {"rp_get": rg, "zenodo": zen, "huggingface": hf, "github": gh},
                "used_30d": int(prev_s.get("used_30d", 0) or 0) + int(s_obj.get("used_30d", 0) or 0),
                "website_votes": int(prev_s.get("website_votes", 0) or 0) + int(s_obj.get("website_votes", 0) or 0),
                "github_votes": int(prev_s.get("github_votes", 0) or 0) + int(s_obj.get("github_votes", 0) or 0),
                "first_released": min(frs) if frs else prev_s.get("first_released"),
            })
            prev_s["votes"] = prev_s["website_votes"] + prev_s["github_votes"]
    if intake_data is None:
        web_votes_map = normalize_votes_map(
            {
                raw_d: s_obj.get("website_votes")
                for raw_d, s_obj in stats_papers.items()
                if isinstance(s_obj, dict) and int(s_obj.get("website_votes") or 0) > 0
            },
            reg=reg,
        )
    use_as_of = str(as_of)[:10] if as_of else _today_utc()

    closed_np = closed_not_planned_issues(reg)
    gh_in_progress = in_progress_github_issues(reg)
    raw_reqs = requests_summary(reg, website_votes=web_votes_map)
    req_web_votes = {r["doi"]: int(r.get("website_votes") or 0) for r in raw_reqs}
    req_gh_votes = {r["doi"]: int(r.get("github_votes") or 0) for r in raw_reqs}
    req_issues = {r["doi"]: r.get("issue") for r in raw_reqs if r.get("issue")}
    for d, r_ip in gh_in_progress.items():
        if r_ip.get("url"):
            req_issues.setdefault(d, r_ip["url"])
    for d, cinfo in closed_np.items():
        if cinfo.get("url"):
            req_issues.setdefault(d, cinfo["url"])

    def _split_votes_for(doi):
        s_obj = stats_papers.get(doi) if isinstance(stats_papers, dict) else None
        wv = web_votes_map.get(doi, req_web_votes.get(doi, int((s_obj or {}).get("website_votes") or 0)))
        closed_gv = int((closed_np.get(doi) or {}).get("votes") or 0)
        if doi in req_gh_votes or closed_gv > 0:
            gv = req_gh_votes.get(doi, 0) + closed_gv
        else:
            gv = int((s_obj or {}).get("github_votes") or 0)
        return wv, gv, wv + gv

    out = Path(out or reg.root / "build" / "site")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "papers").mkdir(parents=True, exist_ok=True)
    tokens_css = _copy_brand_assets(out, reg.root)
    (out / "style.css").write_text(minify_css(tokens_css + FONT_FACES_CSS + CSS + FORMS_CSS + papers_page.PAPERS_SHARED_CSS))
    (out / "site.js").write_text(minify_js(SITE_JS))
    (out / "search.js").write_text(minify_js(papers_page.SEARCH_JS))
    (out / "forms.js").write_text(minify_js(FORMS_JS))
    l1_dir = Path(l1_dir or reg.root / "build" / "l1")

    planned_all = reg.planned()
    cards = []
    unreleased_packs = {}
    for pk in reg.packs():
        latest_rel = latest_published(pk)
        if latest_rel is None and not include_unreleased:
            unreleased_packs[pk.doi] = pk
            continue

        if not include_unreleased and latest_rel is not None:
            mat = materialize_published(reg, pk, version=latest_rel["version"], l1_dir=l1_dir)
            src_pk = mat["pack"]
            pub_hash = mat["pack_hash"]
            use_l1_dir = mat["l1_root"]
            l1_rec = mat["l1_record"] or {}
            ut_rec = mat["usertest_record"] or {}
            runs_ok = bool(l1_rec.get("pass")) or (use_l1_dir / pk.slug).is_dir()
            pub_questions = (
                mat["questions"]
                if mat.get("questions") is not None
                else [q.get("ask") for q in pk.evals if q.get("public", True)][:8]
            )
            card_rel = latest_rel
            pack_res = (
                resources(pk, l1_dir)
                if (src_pk is pk and use_l1_dir == l1_dir)
                else _snapshot_resources(src_pk, pub_hash, use_l1_dir, l1_rec, ut_rec)
            )
        else:
            src_pk = pk
            pub_hash = pk.content_hash()
            use_l1_dir = l1_dir
            st = status(pk)
            l1_rec = record(pk, "l1") or {}
            runs_ok = st["badges"]["runs"] == "pass"
            pub_questions = pk.card()["questions"]
            card_rel = latest_rel if (latest_rel and latest_rel.get("is_current")) else None
            pack_res = resources(pk, l1_dir)

        pub_at = (card_rel or {}).get("published_at") or _published_at(src_pk)
        raw_u = stats_papers.get(pk.doi) if isinstance(stats_papers, dict) else None
        first_rel = (
            (raw_u.get("first_released") if isinstance(raw_u, dict) else None)
            or stats.first_released_date(pk.doi, pk, ())
            or (str(pub_at)[:10] if pub_at else None)
        )
        pack_is_new = stats.is_new_on(first_rel, use_as_of) if first_rel else False
        card_usage = _public_usage(raw_u, is_new=pack_is_new, first_released=first_rel, as_of=use_as_of)
        pack_wv, pack_gv, pack_votes = _split_votes_for(pk.doi)
        cl_path = src_pk.dir / "CHANGELOG.md"
        cl_sections = (
            parse_changelog_sections(cl_path.read_text(encoding="utf-8", errors="replace"))
            if cl_path.is_file()
            else []
        )
        card_fpdf = figures_pdf_meta(
            card_rel or (current(pk) if include_unreleased else None),
            slug=src_pk.slug,
            github_repo=repo,
            hf_org=hf_org,
        )
        card = {
            **src_pk.card(),
            "tags": pk.tags,
            "questions": pub_questions,
            "authors": src_pk.paper.get("authors"),
            "paper_license": src_pk.paper.get("license"),
            "pack_license": src_pk.meta.get("pack", {}).get("license", "CC-BY-4.0"),
            "unsupported_questions": _extract_unsupported_questions(src_pk),
            "status": "available",
            "website_votes": pack_wv,
            "github_votes": pack_gv,
            "votes": pack_votes,
            "issue_url": req_issues.get(pk.doi),
            "published_at": pub_at,
            "is_new": pack_is_new,
            "usage": card_usage,
            "comments": approved_comments_map.get(pk.doi, []),
            "feedback": feedback_map.get(pk.doi) or {"up": 0, "down": 0},
            "changelog": cl_sections,
            "data": src_pk.data,
            "figures_pdf": card_fpdf,
            "release": card_rel,
            "releases": _published_releases_manifest(pk, github_repo=repo, hf_org=hf_org),
            "resources": pack_res,
        }
        cards.append(card)
        pdir = out / ids.page_path(src_pk.doi)
        (pdir / "pack").mkdir(parents=True)
        files = []
        for rel_file in src_pk.files():
            if not shipped(rel_file):
                continue
            (pdir / "pack" / rel_file).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_pk.dir / rel_file, pdir / "pack" / rel_file)
            files.append({"path": rel_file, "sha256": sha256_file(src_pk.dir / rel_file), "size": (src_pk.dir / rel_file).stat().st_size})
        (pdir / "pack.json").write_text(json.dumps({
            "doi": src_pk.doi,
            "version": src_pk.version,
            "pack_hash": pub_hash,
            "figures_pdf": card_fpdf,
            "files": files,
        }, indent=1))
        figs, panel_results = [], {}
        src = use_l1_dir / src_pk.slug
        if runs_ok:
            l1_recs = (l1_rec.get("recipes") or {}) if l1_rec.get("pack_hash") == pub_hash else {}
            for r in src_pk.recipes:
                rid = r["id"]
                res = (read_json(src / rid / "result.json") if src.is_dir() else None) or l1_recs.get(rid)
                if res and res.get("checks"):
                    targets = src_pk.targets_for(rid)
                    panel_results[rid] = {
                        "pass": bool(res.get("pass")),
                        "checks": [
                            {**c, "paper_display": format_expected(c.get("expected"), check_tolerance(c, targets))}
                            for c in res["checks"]
                        ],
                    }
            if src.is_dir():
                known_rids = {r["id"]: i for i, r in enumerate(src_pk.recipes)}
                pngs = []
                for f in sorted(src.glob("*/*.png")):
                    rid = f.parent.name
                    if rid not in known_rids:
                        continue
                    res = read_json(f.parent / "result.json") or l1_recs.get(rid)
                    if res is not None and not res.get("pass", False):
                        continue
                    pngs.append((known_rids[rid], rid, f))
                pngs.sort(key=lambda x: (x[0], x[1], x[2].name))
                if pngs:
                    (pdir / "figures").mkdir()
                    for _, rid, f in pngs:
                        name = f"{rid}-{f.name}"
                        shutil.copy2(f, pdir / "figures" / name)
                        figs.append((name, rid))
        (pdir / "index.html").write_text(
            paper_html(card, base, install, figs, panel_results, repo=repo, turnstile_sitekey=turnstile_sitekey)
        )
        (pdir / "index.md").write_text(paper_md(card, base, install, panel_results, repo=repo))
        (pdir / "AGENT.md").write_text(agent_md(card, base, install))
        canon_page_url = f"{base}/{ids.page_path(src_pk.doi)}/"
        _redirect(out / "doi" / ids.doi_relpath(src_pk.doi), canon_page_url, card["title"])
        for alias_doi in dict.fromkeys([*src_pk.alias_dois(), *pk.alias_dois()]):
            if alias_doi == src_pk.doi:
                continue
            alias_page_rel = ids.page_path(alias_doi)
            if alias_page_rel != ids.page_path(src_pk.doi) and not (out / alias_page_rel / "pack.json").exists():
                _redirect(out / alias_page_rel, canon_page_url, card["title"])
            _redirect(out / "doi" / ids.doi_relpath(alias_doi), canon_page_url, card["title"])

    card_dois = {c["doi"] for c in cards}
    in_progress_dois = set(unreleased_packs) | set(gh_in_progress)
    planned = {}
    for d, p in planned_all.items():
        if d in card_dois or d in alias_to_canon:
            continue
        if d in unreleased_packs:
            upk = unreleased_packs[d]
            h_info = active_hold(upk)
            h_reason = str(h_info.get("reason") or "").strip() if h_info else None
            merged_tags = upk.tags if any(upk.tags.values()) else p.get("tags")
            planned[d] = {
                **p,
                "tags": vocab.normalize_tags(merged_tags),
                "status": "in_progress",
                **({"status_reason": h_reason} if h_reason else {}),
            }
        elif d in gh_in_progress:
            planned[d] = {**p, "status": "in_progress"}
        else:
            planned[d] = {**p, "status": normalize_public_status_key(p.get("status"))}
    for d, upk in unreleased_packs.items():
        if d not in card_dois and d not in planned:
            h_info = active_hold(upk)
            h_reason = str(h_info.get("reason") or "").strip() if h_info else None
            planned[d] = {
                "doi": d,
                "pmid": upk.paper.get("pmid"),
                "pmcid": upk.paper.get("pmcid"),
                "preprint_doi": upk.preprint_doi,
                "other_dois": upk.other_dois,
                "title": upk.title,
                "first_author": upk.paper.get("first_author"),
                "senior_author": upk.paper.get("senior_author"),
                "journal": upk.paper.get("journal"),
                "year": upk.paper.get("year"),
                "collections": upk.paper.get("collections", []),
                "tags": upk.tags,
                "status": "in_progress",
                **({"status_reason": h_reason} if h_reason else {}),
            }

    for d, cinfo in closed_np.items():
        if d in card_dois or d in in_progress_dois:
            continue
        reason = str(cinfo.get("reason") or cinfo.get("note") or "request closed as not planned").strip()
        if d in planned:
            planned[d]["status"] = "not_possible"
            planned[d].setdefault("status_reason", reason)

    reqs = _public_request_rows(raw_reqs, card_dois, in_progress_dois, planned)
    seen_req_dois = {r["doi"] for r in reqs}
    for d, cinfo in closed_np.items():
        if d in card_dois or d in in_progress_dois or d in seen_req_dois or d in planned:
            continue
        if d in web_votes_map or cinfo.get("reason"):
            wv, gv, tot_v = _split_votes_for(d)
            reason = str(cinfo.get("reason") or cinfo.get("note") or "request closed as not planned").strip()
            np_meta = requests_log.request_meta(reg).get(d, {})
            reqs.append({
                **{k: v for k, v in np_meta.items() if k != "title"},
                "doi": d,
                "title": np_meta.get("title") or d,
                "website_votes": wv,
                "github_votes": gv,
                "votes": tot_v,
                "first": cinfo.get("opened") or now(),
                "status": "not_possible",
                "status_reason": reason,
                "notes": [],
                "issue": cinfo.get("url"),
            })
    reqs.sort(key=lambda r: (-int(r.get("votes") or 0), str(r.get("first") or "")))
    new_req = requests_issue_url(repo)

    search_sources = list(cards)
    seen_search = set(card_dois)
    for d, p in planned.items():
        seen_search.add(d)
        wv, gv, tot_v = _split_votes_for(d)
        pe = _planned_entry(d, p, votes=tot_v, repo=repo, issue_url=req_issues.get(d))
        pe["website_votes"] = wv
        pe["github_votes"] = gv
        pe["votes"] = tot_v
        search_sources.append(pe)
    for r in reqs:
        d = r["doi"]
        if d not in seen_search:
            seen_search.add(d)
            wv, gv, tot_v = _vote_pair(r)
            pe = _planned_entry(
                d,
                {**_request_details(r), "status": r.get("status"), "status_reason": r.get("status_reason")},
                votes=tot_v,
                repo=repo,
                issue_url=r.get("issue"),
            )
            pe["website_votes"] = wv
            pe["github_votes"] = gv
            pe["votes"] = tot_v
            search_sources.append(pe)

    search_index = search.build_search_index(search_sources, voc=voc, repo=repo)
    votes_by_doi = {s["doi"]: _vote_pair(s) for s in search_sources}
    for se in search_index["entries"]:
        wv, gv, tot_v = votes_by_doi.get(se["doi"], (0, int(se.get("votes") or 0), int(se.get("votes") or 0)))
        se["website_votes"] = wv
        se["github_votes"] = gv
        se["votes"] = tot_v
    (out / "papers" / "search.json").write_text(json.dumps(search_index, indent=1))
    (out / "papers" / "index.html").write_text(
        page(
            "Papers · RunPapers",
            papers_page.papers_body_html(search_index, repo=repo),
            depth=1,
            desc=ONE_SENTENCE,
            md_twin="index.md",
            extra_scripts=("../search.js", "../forms.js"),
            active="papers",
            base=base,
            repo=repo,
            extra_head=f"<style>{minify_css(papers_page.PAPERS_FILTER_CSS).strip()}</style>",
            turnstile_sitekey=turnstile_sitekey,
        )
    )
    (out / "papers" / "index.md").write_text(papers_page.papers_md(search_index, base, install=install, repo=repo))

    # Home (/)
    (out / "index.html").write_text(
        page(
            "RunPapers · Reproduce the paper. Then ask your own question.",
            home_html(cards, new_req),
            depth=0,
            desc=ONE_SENTENCE,
            md_twin="index.md",
            base=base,
            repo=repo,
        )
    )
    (out / "index.md").write_text(index_md(cards, base, install, repo))

    # /requests/
    (out / "requests").mkdir(parents=True, exist_ok=True)
    (out / "requests" / "index.html").write_text(
        page(
            "Requested papers · RunPapers",
            requests_html(reqs, planned, install, repo=repo),
            depth=1,
            desc="Ask for a paper you want to use with your AI agent or vote on requested papers.",
            md_twin="index.md",
            extra_scripts=("../forms.js",),
            active="requests",
            base=base,
            repo=repo,
            turnstile_sitekey=turnstile_sitekey,
        )
    )
    (out / "requests" / "index.md").write_text(requests_md(reqs, planned, install, repo))

    # /guide/
    (out / "guide").mkdir(parents=True, exist_ok=True)
    (out / "guide" / "index.html").write_text(
        page(
            "Guide · RunPapers",
            md_html(guide_text(install, repo)),
            depth=1,
            desc="How to reproduce a paper's figures and ask your own questions with your AI agent.",
            md_twin="index.md",
            active="guide",
            base=base,
            repo=repo,
        )
    )
    (out / "guide" / "index.md").write_text(guide_md(install, repo))

    # /about/
    (out / "about").mkdir(parents=True, exist_ok=True)
    (out / "about" / "index.html").write_text(
        page(
            "About RunPapers",
            about_html(install, repo=repo),
            depth=1,
            desc=ONE_SENTENCE,
            md_twin="index.md",
            active="about",
            base=base,
            repo=repo,
        )
    )
    (out / "about" / "index.md").write_text(about_md(install, repo=repo))

    # Legacy top-level HTML redirects -> canonical directory routes
    _redirect_file(out / "guide.html", f"{base}/guide/", "Guide · RunPapers")
    _redirect_file(out / "requests.html", f"{base}/requests/", "Requested papers · RunPapers")
    _redirect_file(out / "about.html", f"{base}/about/", "About RunPapers")

    # Search-engine and crawler discovery files
    (out / "robots.txt").write_text(robots_txt(base))
    (out / "sitemap.xml").write_text(sitemap_xml(cards, base))

    # Machine-readable index.json (available packs only; zero internal stage or badges keys)
    index = {
        "generated": now(),
        "rp_version": __version__,
        "base_url": base,
        "install": install,
        "github_repo": repo,
        "turnstile_sitekey": turnstile_sitekey,
        "vocab": voc.to_dict(),
        "papers": [
            {k: c[k] for k in (
                "doi", "pmid", "pmcid", "preprint_doi", "other_dois", "title", "first_author", "senior_author", "journal",
                "year", "slug", "collections", "version", "summary", "tags", "profile", "recipes", "data_bytes",
                "resources", "questions", "status", "website_votes", "github_votes", "votes", "published_at",
            )}
            | {
                "is_new": bool(c.get("is_new")),
                "usage": c.get("usage"),
                "feedback": c.get("feedback") or {"up": 0, "down": 0},
                "data_terms": _data_terms(c),
                "figures_pdf": c.get("figures_pdf"),
                "release": (
                    {k: c["release"].get(k) for k in ("version", "doi", "concept_doi", "zenodo", "huggingface", "github")}
                    | {"figures_pdf": c.get("figures_pdf")}
                    if isinstance(c.get("release"), dict)
                    else None
                ),
                "releases": c.get("releases", []),
                "url": f"{base}/{ids.page_path(c['doi'])}/",
                "agent": f"{base}/{ids.page_path(c['doi'])}/AGENT.md",
            }
            for c in cards
        ],
        "planned": [
            {
                "doi": d,
                **{k: p.get(k) for k in ("title", "pmid", "first_author", "senior_author", "journal", "year",
                                         "collection", "tags", "status", "status_reason")},
                "website_votes": _split_votes_for(d)[0],
                "github_votes": _split_votes_for(d)[1],
                "votes": _split_votes_for(d)[2],
                "issue_url": req_issues.get(d) or requests_issue_url(repo, d),
            }
            for d, p in planned.items()
        ],
        "requests": reqs,
    }
    (out / "index.json").write_text(json.dumps(index, indent=1))
    (out / "requests.json").write_text(json.dumps(reqs, indent=1))
    (out / "llms.txt").write_text("\n".join([
        "# RunPapers", "",
        "> Published papers your own AI agent can run: original data, figure-reproducing recipes, paper target numbers and agent guardrails.",
        "",
        f"To use a paper: fetch `{base}/papers/<DOI as a name>/AGENT.md` (exact `agent` URL in `{base}/index.json`) and follow it.",
        f"CLI: `{install}` · Local MCP server (stdio, zero extra deps): `{install} mcp` · Multi-paper workspace: `{install} meeting \"<topic>\"`.",
        f"Search & browse: {base}/papers/index.md (`{base}/papers/search.json`) · Catalog: {base}/index.json · Sitemap: {base}/sitemap.xml · Guide: {base}/guide/index.md · About: {base}/about/index.md · Requests: {base}/requests/index.md",
        "", "## Available papers", "",
    ] + ([
        f"- [{c['title']}]({base}/{ids.page_path(c['doi'])}/index.md) (`{base}/{ids.page_path(c['doi'])}/AGENT.md`): DOI {c['doi']}"
        + (f", PMID {c['pmid']}" if c.get("pmid") else "")
        for c in cards
    ] or ["- No packs available yet."])) + "\n")
    (out / "AGENT.md").write_text(
        f"# RunPapers for AI agents\n\n"
        f"1. Search `{base}/index.json` or `{base}/papers/search.json` (or run `{install} search \"<query>\" --json` / connect `{install} mcp`) by DOI, PMID, PMCID, title, author, species, tissue, data type, disease, cell type or gene.\n"
        f"2. Fetch the paper's `agent` URL (`{base}/papers/<DOI as a name>/AGENT.md`) and follow its steps in order (or compare several papers with `{install} meeting \"<topic>\"`).\n"
        f"3. Respect every guardrail in the pack's `SKILL.md` (replicate unit, confounders, unsupported questions) and inform the user of the source's `data_terms` before commercial use or publication.\n"
        f"4. Request or vote for a missing paper: `{install} request <DOI|PMID>` prints the GitHub link that files the request or adds the user's vote.\n"
    )

    # Top-level skill copy + optional unadvertised /.well-known/agent-skills/index.json (available packs only)
    agent_skills = []
    top_skill_src = _default_skill_md_path(reg.root)
    if top_skill_src is not None:
        top_skill_dst = out / "skills" / "runpapers" / "SKILL.md"
        top_skill_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(top_skill_src, top_skill_dst)
        top_fm = parse_skill_frontmatter(top_skill_dst.read_text(encoding="utf-8"))
        top_sha = sha256_file(top_skill_dst)
        agent_skills.append({
            "name": top_fm.get("name") or "runpapers",
            "type": "skill-md",
            "description": top_fm.get("description") or ONE_SENTENCE,
            "url": f"{base}/skills/runpapers/SKILL.md",
            "sha256": top_sha,
            "digest": f"sha256:{top_sha}",
        })
    for c in cards:
        if not (c.get("release") or c.get("releases")):
            continue
        pack_skill_dst = out / ids.page_path(c["doi"]) / "pack" / "SKILL.md"
        if not pack_skill_dst.is_file():
            continue
        pack_fm = parse_skill_frontmatter(pack_skill_dst.read_text(encoding="utf-8"))
        pack_sha = sha256_file(pack_skill_dst)
        pub_ver = str((c.get("release") or {}).get("version") or c["version"])
        agent_skills.append({
            "name": f"runpapers-{c['slug']}",
            "type": "skill-md",
            "description": pack_fm.get("description") or c.get("summary") or c["title"],
            "doi": c["doi"],
            "version": pub_ver,
            "url": f"{base}/{ids.page_path(c['doi'])}/pack/SKILL.md",
            "sha256": pack_sha,
            "digest": f"sha256:{pack_sha}",
        })
    wk_index = out / ".well-known" / "agent-skills" / "index.json"
    wk_index.parent.mkdir(parents=True, exist_ok=True)
    wk_index.write_text(json.dumps({
        "$schema": "https://schemas.agentskills.io/discovery/0.2.0/schema.json",
        "skills": agent_skills,
    }, indent=1))
    version_assets(out)
    return out, len(cards)


VERSIONED_ASSETS = ("style.css", "site.js", "search.js", "forms.js")


def version_assets(out):
    """Point every page at `<asset>?v=<content hash>` (the PI, 2026-11-30). Cloudflare tells browsers to keep scripts for
    4 hours, so a visitor kept an old forms.js that could not show new requests and comments; a page now always loads
    the scripts it was built with, and the Worker caches versioned files for a year and revalidates pages each visit."""
    out = Path(out)
    tags = {}
    for name in VERSIONED_ASSETS:
        f = out / name
        if f.is_file():
            tags[name] = hashlib.sha256(f.read_bytes()).hexdigest()[:10]
    if not tags:
        return {}
    rx = re.compile(r'((?:src|href)="(?:\.\./)*)(' + "|".join(re.escape(n) for n in tags) + r')"')
    for html_file in out.rglob("*.html"):
        text = html_file.read_text()
        new = rx.sub(lambda m: f'{m.group(1)}{m.group(2)}?v={tags[m.group(2)]}"', text)
        if new != text:
            html_file.write_text(new)
    return tags


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def guess_type(self, path):
        if str(path).endswith((".md", "llms.txt")):
            return "text/markdown; charset=utf-8"
        return super().guess_type(path)


def serve(directory, host="127.0.0.1", port=8765, quiet=False):
    handler = partial(_Quiet if quiet else http.server.SimpleHTTPRequestHandler, directory=str(directory))
    httpd = http.server.ThreadingHTTPServer((host, port), handler)
    return httpd
