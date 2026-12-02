"""Unit tests for the request-to-pack loop: `requests/triage/<DOI as a name>.toml` schema & linter,
pre-build triage gate in `newpack.scaffold` / `ops.board`, privacy scan coverage on tracked triage files,
PMID/PMCID/preprint-DOI alias deduplication, and clean GitHub request issue template wording."""
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _tmp  # noqa: E402
_tmp.ensure_roomy_tmpdir()

from runpapers import cli, ids, intake, newpack, ops, outbox, registry, release, requests_log, stats, triage  # noqa: E402


VALID_FEASIBLE_TOML = textwrap.dedent("""\
    doi = "10.1016/j.cell.2026.10.026"
    pmid = "43020022"
    pmcid = "PMC12345678"
    preprint_doi = "10.1101/2025.09.10.612345"
    title = "Common variation of cell abundances and gene expression in the human striatum"
    checked_at = "2026-11-26"
    feasible = true
    not_possible_reason = ""
    collection = "bican-2026"
    needs_cluster = true
    needs_gpu = false
    estimated_open_bytes = 18400000000

    [[sources]]
    name = "NCBI GEO GSE275000"
    url = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE275000"
    access = "open"
    terms = "Open GEO series; cite Burger et al., Cell 2026"
    terms_url = "https://www.ncbi.nlm.nih.gov/home/about/policies/"
    retrieved_at = "2026-11-26"

    [[panels]]
    figure = "Figure 1B-D"
    reproducible = true
    access = "open"
    needs = "laptop"
    note = "Donor-level cell-type abundance tables openly downloadable"
""")

VALID_NOT_POSSIBLE_TOML = textwrap.dedent("""\
    doi = "10.1016/j.cell.2026.10.034"
    pmid = "43020015"
    preprint_doi = ""
    title = "From the human genome to the human brain cell atlas"
    checked_at = "2026-11-26"
    feasible = false
    not_possible_reason = "This perspective article presents conceptual synthesis and contains no primary sequencing datasets or quantitative figure panels."
    collection = "bican-2026"
    needs_cluster = false
    needs_gpu = false
    estimated_open_bytes = 0
""")


class RequestLoopTests(unittest.TestCase):
    def setUp(self):
        self._saved_home = os.environ.get("RUNPAPERS_HOME")
        self.addCleanup(self._restore_env)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.root = self.tmp / "reg"
        (self.root / "papers").mkdir(parents=True)
        (self.root / "collections").mkdir()
        (self.root / "requests" / "triage").mkdir(parents=True)
        shutil.copytree(REPO_ROOT / "vocab", self.root / "vocab")
        (self.root / "runpapers.toml").write_text(
            'name = "test-reg"\n[publish]\ngithub_repo = "runpapers/runpapers"\n[site]\nbase_url = "https://runpapers.com"\n'
        )
        (self.root / "collections" / "bican-2026.toml").write_text(textwrap.dedent("""\
            title = "BICAN basal ganglia package (2026)"
            [[paper]]
            doi = "10.1016/j.cell.2026.10.026"
            short = "striatum-common-variation"
            pmid = "43020022"
            title = "Common variation of cell abundances and gene expression in the human striatum"
            [[paper]]
            doi = "10.1016/j.cell.2026.10.034"
            short = "human-genome-perspective"
            pmid = "43020015"
            title = "From the human genome to the human brain cell atlas"
        """))
        os.environ["RUNPAPERS_HOME"] = str(self.root)
        self.reg = registry.Registry(self.root)

    def _restore_env(self):
        if self._saved_home is None:
            os.environ.pop("RUNPAPERS_HOME", None)
        else:
            os.environ["RUNPAPERS_HOME"] = self._saved_home

    def tearDown(self):
        self._restore_env()
        self._tmp.cleanup()

    def test_requested_papers_show_title_authors_journal_year_and_pmid_like_collection_papers(self):
        # The PI (2026-11-30): a request made on the website or on GitHub showed only its DOI on /requests/, while the
        # collection papers showed title, authors, journal, year and PMID. Every row now has the same details.
        from runpapers import site
        doi = "10.1038/s41586-025-09997-7"
        looked_up = []

        def lookup(d):
            looked_up.append(d)
            return {"title": "Dissecting gene regulatory networks governing human cortical cell fate",
                    "first_author": "Jingwen W. Ding", "senior_author": "Alex A. Pollen", "journal": "Nature",
                    "year": 2026, "pmid": 41565813, "pmcid": "PMC12999477", "license": "ignored"}

        cache = self.tmp / "cache" / "request-meta.json"
        m = requests_log.resolve_meta([doi], lookup=lookup, cache_path=cache)
        self.assertEqual(m[doi]["pmid"], "41565813")              # one type for ids
        self.assertNotIn("license", m[doi])                       # only the row's fields
        requests_log.resolve_meta([doi], lookup=lookup, cache_path=cache)
        self.assertEqual(looked_up, [doi])                        # looked up once, then cached
        self.assertEqual(requests_log.resolve_meta(["10.1/offline"], lookup=lambda d: {}, cache_path=cache), {})
        self.assertNotIn("10.1/offline", json.loads(cache.read_text()))   # a failed lookup is tried again next time

        gh_issues = [{"number": 1, "html_url": "https://github.com/runpapers/runpapers/issues/1", "title": "Paper request: ",
                      "body": f"### DOI or PMID\n\n{doi}\n", "state": "open", "created_at": "2026-11-30T22:32:25Z",
                      "reactions": {"+1": 0}, "labels": [{"name": "request"}]}]
        requests_log.sync_github(self.reg, fetch=lambda u, tok: gh_issues if "page=1" in u else [], resolve_online=False)
        (self.root / "requests" / requests_log.META_FILE).write_text(json.dumps(m))
        row = next(r for r in requests_log.summary(self.reg, website_votes={doi: 1}) if r["doi"] == doi)
        self.assertEqual((row["title"], row["first_author"], row["journal"], row["year"], row["pmid"], row["votes"]),
                         ("Dissecting gene regulatory networks governing human cortical cell fate", "Jingwen W. Ding",
                          "Nature", 2026, "41565813", 2))

        out, _ = site.build(self.reg, out=self.tmp / "site", base_url="https://runpapers.com", include_unreleased=True,
                            intake_path=self.tmp / "none.json")
        html = (out / "requests" / "index.html").read_text()
        seg = html[html.index(f'data-doi="{doi}"'):][:2500]
        for want in ("Dissecting gene regulatory networks governing human cortical cell fate", "Jingwen W. Ding et al.",
                     "Nature 2026", "41565813"):
            self.assertIn(want, seg)
        md = (out / "requests" / "index.md").read_text()
        self.assertIn("**Dissecting gene regulatory networks governing human cortical cell fate** — Jingwen W. Ding et al., "
                      f"Nature 2026 · DOI {doi} · PMID 41565813", md)
        # the collection papers use the same line format
        self.assertIn("**Common variation of cell abundances and gene expression in the human striatum** — DOI "
                      "10.1016/j.cell.2026.10.026 · PMID 43020022", md)
        entry = next(e for e in json.loads((out / "papers" / "search.json").read_text())["entries"] if e["doi"] == doi)
        self.assertEqual((entry["first_author"], entry["journal"], entry["pmid"]), ("Jingwen W. Ding", "Nature", "41565813"))
        rj = next(r for r in json.loads((out / "requests.json").read_text()) if r["doi"] == doi)
        self.assertEqual(rj["senior_author"], "Alex A. Pollen")

    def _write_triage(self, doi, content, filename=None):
        fname = filename or f"{ids.doi_slug(doi)}.toml"
        p = self.root / "requests" / "triage" / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return p

    def test_triage_lint_valid_and_missing_fields(self):
        # 1. Valid feasible=true and valid feasible=false triage files pass both lint_file and CLI `triage lint --all`
        p_ok = self._write_triage("10.1016/j.cell.2026.10.026", VALID_FEASIBLE_TOML)
        p_np = self._write_triage("10.1016/j.cell.2026.10.034", VALID_NOT_POSSIBLE_TOML)
        self.assertTrue(triage.lint_file(p_ok)["ok"])
        self.assertTrue(triage.lint_file(p_np)["ok"])

        buf = io.StringIO()
        rc = triage.main(["lint", "--all", "--root", str(self.root), "--json"], out=buf)
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["count"], 2)

        # 2. Wrong filename, uppercase DOI, invalid checked_at, negative bytes, or non-bool flags fail
        bad_name = self._write_triage("10.1016/j.cell.2026.10.026", VALID_FEASIBLE_TOML, filename="wrong-slug.toml")
        self.assertFalse(triage.lint_file(bad_name)["ok"])
        bad_name.unlink()

        for bad_edit in (
            ('doi = "10.1016/j.cell.2026.10.026"', 'doi = "10.1016/J.CELL.2026.10.026"'),
            ('checked_at = "2026-11-26"', 'checked_at = "2026-13-40"'),
            ('estimated_open_bytes = 18400000000', 'estimated_open_bytes = -5'),
            ('needs_cluster = true', 'needs_cluster = "yes"'),
            ('terms = "Open GEO series; cite Burger et al., Cell 2026"', 'terms = ""'),
            ('terms_url = "https://www.ncbi.nlm.nih.gov/home/about/policies/"', 'terms_url = "http://insecure.example/"'),
            ('url = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE275000"', 'url = ""'),
            ('retrieved_at = "2026-11-26"', 'retrieved_at = "not-a-date"'),
            ('access = "open"\nneeds = "laptop"', 'access = "controlled"\nneeds = "laptop"'),
            ('reproducible = true', 'reproducible = false'),
        ):
            mutated = VALID_FEASIBLE_TOML.replace(*bad_edit)
            p_mut = self._write_triage("10.1016/j.cell.2026.10.026", mutated)
            res = triage.lint_file(p_mut)
            self.assertFalse(res["ok"], f"expected failure on mutation {bad_edit[1]!r}")

        # 3. feasible=false requires 10..240 char plain sentence without banned tier/stage/badge or internal tokens
        for bad_reason in (
            "",
            "Too short",
            "x" * 245,
            "Cannot build the lite pack right now.",
            "Blocked at internal verification stage two.",
            "Assigned to " + "librarian" + "-runpapers under " + "T-" + "0412.",
        ):
            mutated_np = VALID_NOT_POSSIBLE_TOML.replace(
                "This perspective article presents conceptual synthesis and contains no primary sequencing datasets or quantitative figure panels.",
                bad_reason,
            )
            p_np_bad = self._write_triage("10.1016/j.cell.2026.10.034", mutated_np)
            self.assertFalse(triage.lint_file(p_np_bad)["ok"], f"expected bad reason {bad_reason!r} to fail")

    def test_rp_new_refuses_without_passing_triage_toml(self):
        doi = "10.1016/j.cell.2026.10.026"

        # 1. Missing triage file -> both newpack.scaffold/create and ops.board readiness refuse
        b_missing = ops.board(self.reg)
        row_missing = next(r for r in b_missing["papers"] if r["doi"] == doi)
        self.assertEqual(row_missing["triage"], "missing")
        self.assertFalse(row_missing["triage_ready"])
        self.assertNotIn("rp new", row_missing["next"].split("before")[0])

        with self.assertRaises(SystemExit):
            newpack.scaffold(self.reg, doi)
        with self.assertRaises(SystemExit):
            newpack.create(self.reg, doi)

        # 2. Invalid triage file -> still refused
        self._write_triage(doi, VALID_FEASIBLE_TOML.replace('terms = "Open GEO series; cite Burger et al., Cell 2026"', 'terms = ""'))
        self.assertFalse(ops.board(self.reg)["papers"][0]["triage_ready"])
        with self.assertRaises(SystemExit):
            newpack.scaffold(self.reg, doi)

        # 3. Valid feasible=false triage file -> still refused
        self._write_triage("10.1016/j.cell.2026.10.034", VALID_NOT_POSSIBLE_TOML)
        b_np = ops.board(self.reg)
        row_np = next(r for r in b_np["papers"] if r["doi"] == "10.1016/j.cell.2026.10.034")
        self.assertEqual(row_np["triage"], "not_possible")
        self.assertFalse(row_np["triage_ready"])
        with self.assertRaises(SystemExit):
            newpack.scaffold(self.reg, "10.1016/j.cell.2026.10.034")

        # 4. Valid feasible=true triage file -> ops.board marks ready and newpack.scaffold succeeds (also resolving preprint/PMID aliases!)
        self._write_triage(doi, VALID_FEASIBLE_TOML)
        b_ready = ops.board(self.reg)
        row_ready = next(r for r in b_ready["papers"] if r["doi"] == doi)
        self.assertEqual(row_ready["triage"], "ready")
        self.assertTrue(row_ready["triage_ready"])
        self.assertIn(f"rp new {doi}", row_ready["next"])

        pack_dir = newpack.create(self.reg, "10.1101/2025.09.10.612345")
        self.assertTrue((pack_dir / "pack.toml").is_file())
        self.assertIn(f'doi = "{doi}"', (pack_dir / "pack.toml").read_text())

    def test_prepublish_catches_lab_markers_in_triage_toml(self):
        # Initialize a temporary git repo to exercise release.prepublish_scan + triage.lint_triage on tracked requests/triage/*.toml
        subprocess.run(["git", "-C", str(self.root), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(self.root), "config", "user.name", "RunPapers"], check=True)
        subprocess.run(["git", "-C", str(self.root), "config", "user.email", "1+runpapers@users.noreply.github.com"], check=True)

        p_clean = self._write_triage("10.1016/j.cell.2026.10.026", VALID_FEASIBLE_TOML)
        subprocess.run(["git", "-C", str(self.root), "add", "."], check=True)
        subprocess.run(["git", "-C", str(self.root), "commit", "-q", "-m", "clean triage"], check=True)
        self.assertEqual(release.prepublish_scan(self.reg), [])
        self.assertTrue(triage.lint_triage(self.reg)["ok"])

        # Inject private markers dynamically so this test file itself stays 100% clean under repo prepublish_scan
        home_path = os.path.expanduser("~") + "/secret_notes.txt"
        lab_env_marker = "@" + "lab.local"
        priv_email = "investigator" + "@" + "university.edu"
        task_marker = "T-" + "0364"
        agent_marker = "librarian" + "-runpapers"

        leaking_toml = VALID_FEASIBLE_TOML.replace(
            "Donor-level cell-type abundance tables openly downloadable",
            f"Checked {task_marker} by {agent_marker} ({lab_env_marker}, {priv_email}) at {home_path}",
        )
        p_clean.write_text(leaking_toml, encoding="utf-8")

        # 1. triage.lint_triage catches task IDs, agent names, local paths, internal env domains, and e-mail addresses directly
        lint_res = triage.lint_triage(self.reg)
        self.assertFalse(lint_res["ok"])
        joined_errs = "\n".join(lint_res["errors"])
        self.assertIn(task_marker, joined_errs)
        self.assertIn(agent_marker, joined_errs)
        self.assertIn(priv_email, joined_errs)

        # 2. release.prepublish_scan (without editing release.py) scans tracked requests/triage/*.toml and flags private leaks
        scan_default = release.prepublish_scan(self.reg)
        triage_hits = [item for item in scan_default if "requests/triage/" in item[1]]
        self.assertGreaterEqual(len(triage_hits), 2, f"expected prepublish_scan hits on triage file, got {scan_default}")

        # Also catches task/agent tokens via extra_words when only task/agent markers are present
        p_clean.write_text(
            VALID_FEASIBLE_TOML.replace(
                "Donor-level cell-type abundance tables openly downloadable",
                f"Tracked under {task_marker} by {agent_marker}",
            ),
            encoding="utf-8",
        )
        scan_extra = release.prepublish_scan(self.reg, extra_words=(task_marker, agent_marker))
        self.assertTrue(any("requests/triage/" in w and sev == "error" for sev, w, _ in scan_extra))

    def test_pmid_and_preprint_alias_requests_merge_into_canonical_doi(self):
        # Write triage record outside collections/ linking canonical DOI <-> PMID, PMCID, and bioRxiv preprint DOI
        canon_doi = "10.1038/s41586-026-09999-1"
        alias_pmid = "41999991"
        alias_pmcid = "PMC11999991"
        alias_preprint = "10.1101/2025.08.15.609999"
        ext_triage = (
            VALID_FEASIBLE_TOML
            .replace('doi = "10.1016/j.cell.2026.10.026"', f'doi = "{canon_doi}"')
            .replace('pmid = "43020022"', f'pmid = "{alias_pmid}"')
            .replace('pmcid = "PMC12345678"', f'pmcid = "{alias_pmcid}"')
            .replace('preprint_doi = "10.1101/2025.09.10.612345"', f'preprint_doi = "{alias_preprint}"')
        )
        self._write_triage(canon_doi, ext_triage)
        self.assertTrue(triage.lint_triage(self.reg, doi=canon_doi)["ok"])

        # 1. GitHub `sync_github`: open canonical issue #10 + alias issues #11 (PMID), #12 (preprint DOI), #13 (PMCID)
        gh_issues = [
            {
                "number": 10,
                "html_url": "https://github.com/runpapers/runpapers/issues/10",
                "title": f"Paper request: {canon_doi}",
                "body": f"### DOI or PMID\n\n{canon_doi}\n",
                "state": "open",
                "created_at": "2026-11-20T10:00:00Z",
                "reactions": {"+1": 3},  # 4 votes
            },
            {
                "number": 11,
                "html_url": "https://github.com/runpapers/runpapers/issues/11",
                "title": f"Paper request: {alias_pmid}",
                "body": f"### DOI or PMID\n\n{alias_pmid}\n",
                "state": "open",
                "created_at": "2026-11-21T10:00:00Z",
                "reactions": {"+1": 1},  # 2 votes
            },
            {
                "number": 12,
                "html_url": "https://github.com/runpapers/runpapers/issues/12",
                "title": f"Paper request: {alias_preprint}",
                "body": f"### DOI or PMID\n\nhttps://doi.org/{alias_preprint}\n",
                "state": "open",
                "created_at": "2026-11-22T10:00:00Z",
                "reactions": {"+1": 0},  # 1 vote
            },
            {
                "number": 13,
                "html_url": "https://github.com/runpapers/runpapers/issues/13",
                "title": f"Paper request: {alias_pmcid}",
                "body": f"### DOI or PMID\n\n{alias_pmcid}\n",
                "state": "open",
                "created_at": "2026-11-23T10:00:00Z",
                "reactions": {"+1": 0},  # 1 vote
            },
        ]
        synced = requests_log.sync_github(self.reg, fetch=lambda u, tok: gh_issues if "page=1" in u else [], resolve_online=False)
        by_num = {r["number"]: r for r in synced}
        self.assertIsNone(by_num[10].get("duplicate_of"))
        for dup_n in (11, 12, 13):
            self.assertEqual(by_num[dup_n]["doi"], canon_doi)
            self.assertEqual(by_num[dup_n]["duplicate_of"], "https://github.com/runpapers/runpapers/issues/10")
            self.assertEqual(by_num[dup_n]["duplicate_of_number"], 10)

        # 2. Local `requests_log.request` with preprint DOI or PMID merges as a duplicate vote on canon_doi
        r_pre = requests_log.request(self.reg, alias_preprint, by="alice")
        self.assertEqual(r_pre["doi"], canon_doi)
        self.assertTrue(r_pre["duplicate"])
        self.assertEqual(r_pre["duplicate_of"], "https://github.com/runpapers/runpapers/issues/10")

        r_pmid = requests_log.request(self.reg, alias_pmid, by="bob")
        self.assertEqual(r_pmid["doi"], canon_doi)
        self.assertTrue(r_pmid["duplicate"])

        # `summary()` emits ONE canonical queue entry with combined votes (8 GitHub + 2 local + 3 website preprint votes = 13)
        q = requests_log.summary(self.reg, website_votes={alias_preprint: 3})
        matching = [item for item in q if item["doi"] in (canon_doi, alias_preprint)]
        self.assertEqual(len(matching), 1)
        self.assertEqual(matching[0]["doi"], canon_doi)
        self.assertEqual(matching[0]["issue"], "https://github.com/runpapers/runpapers/issues/10")
        self.assertEqual(matching[0]["votes"], 13)

        # 3. Desktop `intake.pull_intake`: website submission using preprint DOI or PMID marks Worker row `duplicate` of issue #10
        ob_dir = self.tmp / "ext_outbox"
        env = {
            "RUNPAPERS_HOME": str(self.root),
            "RUNPAPERS_OUTBOX_DIR": str(ob_dir),
            "RP_INTAKE_SECRET": "desk-secret",
        }
        moderated = []

        def fake_http(method, url, body_bytes, headers):
            if "/_rp/api/admin/queue" in url:
                return 200, json.dumps({
                    "pending_requests": [{
                        "doi": alias_preprint,
                        "pmid": "",
                        "title": "Preprint alias submission",
                        "year": 2025,
                    }],
                    "pending_comments": [],
                    "screened_comments": [],
                })
            if "api.github.com/repos/" in url:
                return 200, json.dumps([gh_issues[0]])
            if "/_rp/api/admin/moderate" in url:
                moderated.append(json.loads(body_bytes.decode("utf-8")))
                return 200, json.dumps({"ok": True})
            raise AssertionError(f"unexpected {method} {url}")

        pulled = intake.pull_intake(repo="runpapers/runpapers", env=env, requester=fake_http)
        self.assertEqual(pulled["staged_requests"], [])
        self.assertEqual(len(pulled["duplicates"]), 1)
        self.assertEqual(pulled["duplicates"][0]["doi"], canon_doi)
        self.assertEqual(moderated[0]["verdict"], "duplicate")
        self.assertEqual(moderated[0]["github_issue_url"], "https://github.com/runpapers/runpapers/issues/10")

    def test_website_request_for_a_planned_paper_is_a_vote_not_a_new_issue_draft(self):
        # Live check 2026-11-30: two website requests for planned BICAN papers were staged as new-issue drafts.
        planned = "10.1016/j.cell.2026.10.026"
        ob_dir = self.tmp / "outbox_planned"
        stale = ob_dir / "queue" / "req-10-1016-j-cell-2026-10-026.json"
        stale.parent.mkdir(parents=True)
        stale.write_text(json.dumps({"id": "req-10-1016-j-cell-2026-10-026", "status": "pending", "approved_by": None}))
        sent = ob_dir / "queue" / "req-10-1016-j-cell-2026-10-034.json"
        sent.write_text(json.dumps({"id": "req-10-1016-j-cell-2026-10-034", "status": "sent", "approved_by": "pi"}))
        env = {"RUNPAPERS_HOME": str(self.root), "RUNPAPERS_OUTBOX_DIR": str(ob_dir), "RP_INTAKE_SECRET": "desk-secret"}
        moderated = []

        def fake_http(method, url, body_bytes, headers):
            if "/_rp/api/admin/queue" in url:
                return 200, json.dumps({
                    "pending_requests": [
                        {"doi": planned, "pmid": "43020022", "title": "Common variation", "year": 2026},
                        {"doi": "10.1016/j.cell.2026.10.034", "pmid": "", "title": "From the human genome", "year": 2026},
                    ],
                    "pending_comments": [],
                    "screened_comments": [],
                })
            if "api.github.com/repos/" in url:
                return 200, json.dumps([])
            if "/_rp/api/admin/moderate" in url:
                moderated.append(json.loads(body_bytes.decode("utf-8")))
                return 200, json.dumps({"ok": True})
            raise AssertionError(f"unexpected {method} {url}")

        pulled = intake.pull_intake(repo="runpapers/runpapers", env=env, requester=fake_http)
        self.assertEqual(pulled["staged_requests"], [])
        self.assertEqual([k["doi"] for k in pulled["known"]], [planned, "10.1016/j.cell.2026.10.034"])
        self.assertEqual({m["doi"]: m["verdict"] for m in moderated}, {planned: "duplicate", "10.1016/j.cell.2026.10.034": "duplicate"})
        self.assertTrue(all(not m.get("github_issue_url") for m in moderated))
        # The intake's own pending draft is withdrawn (kept with the reason); a sent one is never touched.
        self.assertFalse(stale.exists())
        gone = json.loads((ob_dir / "withdrawn" / stale.name).read_text())
        self.assertEqual(gone["status"], "withdrawn")
        self.assertIn("planned paper", gone["withdrawn_reason"])
        self.assertTrue(sent.exists())
        self.assertEqual([k["draft_withdrawn"] for k in pulled["known"]], [True, False])

    def test_website_request_issue_opens_by_itself_once_graduated_but_only_as_the_exact_template(self):
        # The PI (2026-11-30): website requests open their GitHub issue automatically, no AI and no approval step.
        from runpapers import outbox
        title, body, slots = intake.format_request_issue({
            "doi": "10.1038/s41586-025-09997-7", "pmid": "41565813",
            "title": "Dissecting gene regulatory networks governing human cortical cell fate",
            "first_author": "Jingwen W. Ding", "journal": "Nature", "year": 2026,
            "why": "Figure 2 networks, see https://spam.example/buy and www.spam.example",
        })
        self.assertEqual(title, "Paper request: 10.1038/s41586-025-09997-7 — Dissecting gene regulatory networks governing "
                                "human cortical cell fate (Jingwen W. Ding et al., Nature 2026)")
        self.assertIn("Figure 2 networks, see [link removed] and [link removed]", body)
        self.assertNotIn("spam.example", body)
        draft = {
            "id": "req-10-1038-s41586-025-09997-7", "repo": "runpapers/runpapers", "action": "create_issue",
            "category": "website-request-issue", "template_id": "website-request-issue", "labels": ["request"],
            "title": title, "slots": slots, "rendered_body": body, "status": "pending", "edited": False,
            "intake_source": {"target": "request", "doi": "10.1038/s41586-025-09997-7"}, "draft_mode": "drafts",
        }
        drafts_only = {"paused": False, "categories": {}}
        graduated = {"paused": False, "categories": {"website-request-issue": {"mode": "template_auto", "pi_graduated": True}}}
        self.assertFalse(outbox._is_auto_eligible(draft, drafts_only))
        self.assertTrue(outbox._is_auto_eligible(draft, graduated))
        self.assertTrue(outbox.validate(draft)["ok"], outbox.validate(draft))
        # Anything but the exact template (an edited or tampered body or title) waits for the PI.
        self.assertFalse(outbox._is_auto_eligible({**draft, "rendered_body": body.replace("Figure 2", "Visit")}, graduated))
        self.assertFalse(outbox._is_auto_eligible({**draft, "title": title + "!"}, graduated))
        self.assertFalse(outbox._is_auto_eligible({**draft, "edited": True}, graduated))
        self.assertFalse(outbox._is_auto_eligible({**draft, "category": "website-problem-issue",
                                                   "template_id": "website-problem-issue"}, graduated))
        self.assertFalse(outbox._is_auto_eligible(draft, {**graduated, "paused": True}))

    def test_request_issue_template_has_no_legacy_tier_or_laptop_wording(self):
        tpl = REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "request-paper.yml"
        self.assertTrue(tpl.is_file())
        raw = tpl.read_text(encoding="utf-8")
        banned = re.compile(r"\b(laptop[- ]size|lite|full[- ]tier|tiers?|badges?|stages?)\b", re.IGNORECASE)
        hit = banned.search(raw)
        self.assertIsNone(hit, f"request-paper.yml contains banned legacy term: {hit.group(0) if hit else None!r}")
        self.assertIn("label: DOI or PMID", raw)
        self.assertIn("https://runpapers.com/requests/", raw)

    def test_free_text_comparison_papers_do_not_poison_request_aliases_or_intake(self):
        # Issue #1 requests a brand-new external paper while citing both a planned BICAN paper and a mouse atlas in `why`
        new_req_doi = "10.1038/s41586-026-99999-9"
        new_req_pmid = "39998888"
        planned_bican_doi = "10.1016/j.cell.2026.10.026"
        related_mouse_doi = "10.1038/s41586-023-06812-z"
        related_mouse_pmid = "38092916"
        related_mouse_pmcid = "PMC10800000"

        issue_1_body = (
            "Requested on the website.\n\n"
            f"### DOI or PMID\n\n{new_req_doi}\n\n"
            f"### Paper\n\n**Human striatal circuit atlas (see {related_mouse_doi})**\n"
            "Lin et al., *Nature*, 2026\n"
            f"DOI: https://doi.org/{new_req_doi} · PubMed: https://pubmed.ncbi.nlm.nih.gov/{new_req_pmid}/ (PMID {new_req_pmid})\n\n"
            "### What would you like to do with its data?\n\n"
            f"Compare human cells in {new_req_doi} against {planned_bican_doi} and mouse atlas "
            f"{related_mouse_doi} (PMID: {related_mouse_pmid}, {related_mouse_pmcid}).\n"
        )
        issue_2_body = (
            f"### DOI or PMID\n\n{related_mouse_doi}\n\n"
            "### What would you like to do with its data?\n\n"
            "Cross-species integration.\n"
        )
        gh_issues = [
            {
                "number": 1,
                "html_url": "https://github.com/runpapers/runpapers/issues/1",
                "title": f"Paper request: {new_req_doi}",
                "body": issue_1_body,
                "state": "open",
                "created_at": "2026-11-20T10:00:00Z",
                "reactions": {"+1": 2},
            },
            {
                "number": 2,
                "html_url": "https://github.com/runpapers/runpapers/issues/2",
                "title": f"Paper request: {related_mouse_doi}",
                "body": issue_2_body,
                "state": "open",
                "created_at": "2026-11-21T10:00:00Z",
                "reactions": {"+1": 1},
            },
        ]
        synced = requests_log.sync_github(self.reg, fetch=lambda u, tok: gh_issues if "page=1" in u else [], resolve_online=False)
        by_num = {r["number"]: r for r in synced}
        self.assertEqual(by_num[1]["doi"], new_req_doi)
        self.assertEqual(by_num[1]["pmid"], new_req_pmid)
        self.assertIsNone(by_num[1].get("duplicate_of"))
        self.assertEqual(by_num[2]["doi"], related_mouse_doi)
        self.assertIsNone(by_num[2].get("duplicate_of"))

        # Structured `PMID` from `### Paper` was persisted to github.json so offline `request` by PMID resolves even before triage/*.toml
        r_by_pmid = requests_log.request(self.reg, new_req_pmid, by="researcher1")
        self.assertEqual(r_by_pmid["doi"], new_req_doi)
        self.assertTrue(r_by_pmid["duplicate"])

        # Website intake for another paper cited only in Issue #1's free-text `why` (say a third comparison paper) is NOT marked duplicate
        third_cited_doi = "10.1126/science.adz1234"
        gh_issue_with_third = [{
            **gh_issues[0],
            "body": issue_1_body + f"\nAlso compare with {third_cited_doi} (PMID: 37776666).\n",
        }]
        ob_dir = self.tmp / "outbox_clean"
        env = {
            "RUNPAPERS_HOME": str(self.root),
            "RUNPAPERS_OUTBOX_DIR": str(ob_dir),
            "RP_INTAKE_SECRET": "desk-secret",
        }

        def fake_http(method, url, body_bytes, headers):
            if "/_rp/api/admin/queue" in url:
                return 200, json.dumps({
                    "pending_requests": [{
                        "doi": third_cited_doi,
                        "pmid": "37776666",
                        "title": "Independent cortical comparison study",
                        "year": 2026,
                    }],
                    "pending_comments": [],
                    "screened_comments": [],
                })
            if "api.github.com/repos/" in url:
                return 200, json.dumps(gh_issue_with_third)
            raise AssertionError(f"unexpected {method} {url}")

        pulled = intake.pull_intake(repo="runpapers/runpapers", env=env, requester=fake_http)
        self.assertEqual(pulled["duplicates"], [])
        self.assertEqual(len(pulled["staged_requests"]), 1)
        self.assertEqual(pulled["staged_requests"][0]["doi"], third_cited_doi)

    def test_closed_duplicate_issues_keep_merged_votes_and_preserve_open_canonical_url(self):
        canon_doi = "10.1038/s41586-026-09999-1"
        alias_pmid = "41999991"
        alias_preprint = "10.1101/2025.08.15.609999"
        ext_triage = (
            VALID_FEASIBLE_TOML
            .replace('doi = "10.1016/j.cell.2026.10.026"', f'doi = "{canon_doi}"')
            .replace('pmid = "43020022"', f'pmid = "{alias_pmid}"')
            .replace('preprint_doi = "10.1101/2025.09.10.612345"', f'preprint_doi = "{alias_preprint}"')
        )
        self._write_triage(canon_doi, ext_triage)

        # Issue #9 is an earlier CLOSED duplicate (preprint DOI, 2 votes), Issue #10 is the OPEN canonical issue (4 votes),
        # and Issue #11 is a later duplicate closed by `outbox` `close_duplicate` with `state_reason="not_planned"` (3 votes).
        gh_issues = [
            {
                "number": 9,
                "html_url": "https://github.com/runpapers/runpapers/issues/9",
                "title": f"Paper request: {alias_preprint}",
                "body": f"### DOI or PMID\n\n{alias_preprint}\n",
                "state": "closed",
                "state_reason": "duplicate",
                "created_at": "2026-11-19T10:00:00Z",
                "reactions": {"+1": 1},  # 2 votes
            },
            {
                "number": 10,
                "html_url": "https://github.com/runpapers/runpapers/issues/10",
                "title": f"Paper request: {canon_doi}",
                "body": f"### DOI or PMID\n\n{canon_doi}\n",
                "state": "open",
                "created_at": "2026-11-20T10:00:00Z",
                "reactions": {"+1": 3},  # 4 votes
            },
            {
                "number": 11,
                "html_url": "https://github.com/runpapers/runpapers/issues/11",
                "title": f"Paper request: {alias_pmid}",
                "body": f"### DOI or PMID\n\n{alias_pmid}\n",
                "state": "closed",
                "state_reason": "not_planned",
                "created_at": "2026-11-21T10:00:00Z",
                "reactions": {"+1": 2},  # 3 votes
            },
        ]
        synced = requests_log.sync_github(self.reg, fetch=lambda u, tok: gh_issues if "page=1" in u else [], resolve_online=False)
        by_num = {r["number"]: r for r in synced}
        self.assertIsNone(by_num[10].get("duplicate_of"))
        self.assertEqual(by_num[9]["duplicate_of"], "https://github.com/runpapers/runpapers/issues/10")
        self.assertEqual(by_num[11]["duplicate_of"], "https://github.com/runpapers/runpapers/issues/10")

        self.assertNotIn(canon_doi, requests_log.closed_not_planned_issues(self.reg))
        q = requests_log.summary(self.reg)
        row = next(r for r in q if r["doi"] == canon_doi)
        self.assertEqual(row["issue"], "https://github.com/runpapers/runpapers/issues/10")
        self.assertEqual(row["github_votes"], 9)
        self.assertEqual(row["votes"], 9)

        # Intake deduplication points website submissions (including preprint/PMID) at open #10, never closed #9 or #11
        moderated = []
        env = {
            "RUNPAPERS_HOME": str(self.root),
            "RUNPAPERS_OUTBOX_DIR": str(self.tmp / "ob_dup"),
            "RP_INTAKE_SECRET": "desk-secret",
        }

        def fake_http(method, url, body_bytes, headers):
            if "/_rp/api/admin/queue" in url:
                return 200, json.dumps({
                    "pending_requests": [{"doi": alias_preprint, "pmid": alias_pmid, "title": "Preprint req", "year": 2025}],
                    "pending_comments": [],
                    "screened_comments": [],
                })
            if "api.github.com/repos/" in url:
                return 200, json.dumps(gh_issues)
            if "/_rp/api/admin/moderate" in url:
                moderated.append(json.loads(body_bytes.decode("utf-8")))
                return 200, json.dumps({"ok": True})
            raise AssertionError(f"unexpected {method} {url}")

        intake.pull_intake(repo="runpapers/runpapers", env=env, requester=fake_http)
        self.assertEqual(moderated[0]["github_issue_url"], "https://github.com/runpapers/runpapers/issues/10")

        # Once #10 is closed as `completed` upon pack release, #11 (`not_planned` duplicate) still does NOT mark canon_doi `Not possible`
        gh_issues[1] = {**gh_issues[1], "state": "closed", "state_reason": "completed"}
        requests_log.sync_github(self.reg, fetch=lambda u, tok: gh_issues if "page=1" in u else [], resolve_online=False)
        self.assertNotIn(canon_doi, requests_log.closed_not_planned_issues(self.reg))
        q_done = requests_log.summary(self.reg)
        row_done = next(r for r in q_done if r["doi"] == canon_doi)
        self.assertEqual(row_done["issue"], "https://github.com/runpapers/runpapers/issues/10")
        self.assertEqual(row_done["votes"], 9)

    def test_malformed_triage_types_contradictory_reason_and_cross_file_alias_collisions(self):
        # 1. `feasible = true` with non-empty `not_possible_reason` fails lint
        contradictory = VALID_FEASIBLE_TOML.replace(
            'not_possible_reason = ""',
            'not_possible_reason = "Raw sequencing files are under controlled access."',
        )
        p_contra = self._write_triage("10.1016/j.cell.2026.10.026", contradictory)
        res_contra = triage.lint_file(p_contra)
        self.assertFalse(res_contra["ok"])
        self.assertTrue(any("not_possible_reason" in e for e in res_contra["errors"]))

        # 2. Malformed WIP TOML files (`doi = 123`, `other_dois = 99`, `pmid = true`) never crash `load_all_triage`, `alias_map`, `ops.board`, or `summary`
        self._write_triage("10.1016/j.cell.2026.10.026", VALID_FEASIBLE_TOML)
        bad_wip = self._write_triage(
            "10.1016/j.cell.2026.10.099",
            'doi = 123\npmid = true\nother_dois = 99\n',
            filename="wip-broken.toml",
        )
        bad_types2 = self._write_triage(
            "10.1016/j.cell.2026.10.098",
            'doi = "10.1016/j.cell.2026.10.098"\npmid = true\npmcid = 42\nother_dois = "not-a-list"\n',
        )
        loaded = triage.load_all_triage(self.root)
        self.assertIn("10.1016/j.cell.2026.10.026", loaded)
        amap = triage.alias_map(self.root)
        self.assertEqual(amap[("pmid", "43020022")], "10.1016/j.cell.2026.10.026")
        self.assertIsInstance(ops.board(self.reg), dict)
        self.assertIsInstance(requests_log.summary(self.reg), list)
        bad_wip.unlink()
        bad_types2.unlink()

        # 3. Cross-file alias collision (`pmid` or `preprint_doi` claimed by two triage files) fails `lint_triage`
        colliding_second = (
            VALID_FEASIBLE_TOML
            .replace('doi = "10.1016/j.cell.2026.10.026"', 'doi = "10.1038/s41586-026-07777-2"')
            # Deliberately leaves `pmid = "43020022"` and `preprint_doi = "10.1101/2025.09.10.612345"` colliding!
        )
        self._write_triage("10.1038/s41586-026-07777-2", colliding_second)
        all_lint = triage.lint_triage(self.reg)
        self.assertFalse(all_lint["ok"])
        self.assertTrue(any("duplicate pmid alias" in e for e in all_lint["errors"]))
        self.assertTrue(any("duplicate doi alias" in e for e in all_lint["errors"]))
        single_lint = triage.lint_triage(self.reg, doi="10.1038/s41586-026-07777-2")
        self.assertFalse(single_lint["ok"])

    def _make_feasible_triage(
        self,
        doi,
        *,
        title,
        collection="",
        needs_cluster=False,
        needs_gpu=False,
        panels=(("Figure 1B", True, "open", "laptop"),),
    ):
        panel_blocks = []
        for fig, repro, acc, nd in panels:
            panel_blocks.append(
                f'[[panels]]\nfigure = "{fig}"\nreproducible = {"true" if repro else "false"}\n'
                f'access = "{acc}"\nneeds = "{nd}"\nnote = "Checked primary dataset"\n'
            )
        content = (
            f'doi = "{doi}"\n'
            f'pmid = ""\n'
            f'preprint_doi = ""\n'
            f'title = "{title}"\n'
            f'checked_at = "2026-11-26"\n'
            f'feasible = true\n'
            f'not_possible_reason = ""\n'
            f'collection = "{collection}"\n'
            f'needs_cluster = {"true" if needs_cluster else "false"}\n'
            f'needs_gpu = {"true" if needs_gpu else "false"}\n'
            f'estimated_open_bytes = 50000000\n\n'
            f'[[sources]]\n'
            f'name = "NCBI GEO"\n'
            f'url = "https://www.ncbi.nlm.nih.gov/geo/"\n'
            f'access = "open"\n'
            f'terms = "Open GEO series; cite authors"\n'
            f'terms_url = "https://www.ncbi.nlm.nih.gov/home/about/policies/"\n'
            f'retrieved_at = "2026-11-26"\n\n'
            + "\n".join(panel_blocks)
        )
        return self._write_triage(doi, content)

    def _create_stub_pack(self, doi, *, published=False):
        d = self.reg.pack_dir(doi)
        (d / "recipes").mkdir(parents=True, exist_ok=True)
        (d / "evals").mkdir(exist_ok=True)
        (d / "pack.toml").write_text(
            f'spec = "runpapers/0.2"\n'
            f'[paper]\ndoi = "{doi}"\ntitle = "Stub pack {doi}"\nyear = 2026\n'
            f'[pack]\nversion = "0.1.0"\nsummary = "Stub summary."\n'
            f'[[data]]\nid = "d1"\npath = "d1.csv"\nurl = "https://example.org/d1.csv"\n'
            f'access = "open"\nsize = 10\nlicense = "CC-BY-4.0"\n'
            f'[[recipes]]\nid = "fig1"\ntitle = "Fig 1"\npanel = "Figure 1A"\n'
            f'script = "recipes/fig1.py"\ndata = ["d1"]\nneeds = {{ memory_gb = 2, gpu = false, minutes = 1 }}\n'
        )
        (d / "targets.toml").write_text('[[target]]\nrecipe = "fig1"\nmetric = "m"\nexpected = 1\ntolerance = { exact = true }\n')
        (d / "SKILL.md").write_text(f"---\nname: {ids.skill_name(doi)}\ndescription: Stub skill\n---\n# Stub\n")
        (d / "evals" / "questions.toml").write_text('[[question]]\nid = "q1"\nask = "Q?"\n')
        (d / "recipes" / "fig1.py").write_text("print('ok')\n")
        if published:
            registry.write_json(d / "verify" / "release.json", {
                "releases": [{
                    "version": "0.1.0",
                    "pack_hash": self.reg.pack(doi).content_hash(),
                    "published": {
                        "github": {"at": "2026-11-25T12:00:00Z", "url": "https://github.com/runpapers/runpapers/releases/tag/v0.1.0"},
                        "zenodo": {"at": "2026-11-25T12:01:00Z", "doi": "10.5281/zenodo.111111"},
                        "huggingface": {"at": "2026-11-25T12:02:00Z", "url": "https://huggingface.co/datasets/RunPapers/stub"},
                    },
                }]
            })

    def test_requests_rank_deterministic_order_and_exclusions(self):
        import contextlib

        # 1. Excluded items: Available pack, In-progress unreleased pack, In-progress GitHub label, and Not possible closed issue
        doi_avail = "10.1016/j.cell.2026.10.001"
        doi_inprog_pack = "10.1016/j.cell.2026.10.002"
        doi_inprog_gh = "10.1016/j.cell.2026.10.003"
        doi_closed_np = "10.1016/j.cell.2026.10.034"
        self._create_stub_pack(doi_avail, published=True)
        self._create_stub_pack(doi_inprog_pack, published=False)
        self._make_feasible_triage(doi_inprog_gh, title="Already assigned in-progress request", collection="bican-2026")
        self._write_triage(doi_closed_np, VALID_NOT_POSSIBLE_TOML)

        # 2. Needs-triage items: missing triage, invalid triage, and feasible=false awaiting Not possible confirmation
        doi_untriaged = "10.1038/s41586-026-00090-1"
        doi_invalid_triage = "10.1038/s41586-026-00091-2"
        doi_awaiting_np = "10.1038/s41586-026-00092-3"
        self._write_triage(
            doi_invalid_triage,
            VALID_FEASIBLE_TOML
            .replace('doi = "10.1016/j.cell.2026.10.026"', f'doi = "{doi_invalid_triage}"')
            .replace('pmid = "43020022"', 'pmid = ""')
            .replace('pmcid = "PMC12345678"', 'pmcid = ""')
            .replace('preprint_doi = "10.1101/2025.09.10.612345"', 'preprint_doi = ""')
            .replace('terms_url = "https://www.ncbi.nlm.nih.gov/home/about/policies/"', 'terms_url = ""'),
        )
        self._write_triage(
            doi_awaiting_np,
            VALID_NOT_POSSIBLE_TOML
            .replace('doi = "10.1016/j.cell.2026.10.034"', f'doi = "{doi_awaiting_np}"')
            .replace('pmid = "43020015"', 'pmid = ""')
            .replace(
                "This perspective article presents conceptual synthesis and contains no primary sequencing datasets or quantitative figure panels.",
                "All donor sequencing matrices are restricted under controlled clinical access.",
            ),
        )

        # 3. Seven ready candidates exercising every tie-breaker in exact order:
        # #1: Highest combined votes (8 web + 7 gh = 15), non-BICAN
        doi_top_votes = "10.1038/s41586-026-00010-1"
        self._make_feasible_triage(doi_top_votes, title="High-vote external cortical atlas", collection="")

        # #2..#6: All tied at 10 combined votes, all in bican-2026 (collection_priority = 1):
        #   #2: open_panel_ratio 1.0 (2/2 data-backed; 1 schematic not_reproducible ignored), laptop (2), older (2026-11-18)
        doi_bican_lap_old = "10.1016/j.cell.2026.10.021"
        self._make_feasible_triage(
            doi_bican_lap_old,
            title="BICAN laptop older request",
            collection="bican-2026",
            panels=(
                ("Figure 1A", True, "open", "laptop"),
                ("Figure 1B", True, "open", "laptop"),
                ("Figure 1C", False, "missing", "not_reproducible"),
            ),
        )
        #   #3: open_panel_ratio 1.0, laptop (2), newer (2026-11-22)
        doi_bican_lap_new = "10.1016/j.cell.2026.10.022"
        self._make_feasible_triage(
            doi_bican_lap_new,
            title="BICAN laptop newer request",
            collection="bican-2026",
            panels=(("Figure 2A", True, "open", "laptop"),),
        )
        #   #4: open_panel_ratio 1.0, CPU cluster only (1)
        doi_bican_cluster = "10.1016/j.cell.2026.10.023"
        self._make_feasible_triage(
            doi_bican_cluster,
            title="BICAN CPU cluster request",
            collection="bican-2026",
            needs_cluster=True,
            needs_gpu=False,
            panels=(("Figure 3A", True, "open", "cluster"),),
        )
        #   #5: open_panel_ratio 1.0, GPU required (0)
        doi_bican_gpu = "10.1016/j.cell.2026.10.024"
        self._make_feasible_triage(
            doi_bican_gpu,
            title="BICAN GPU request",
            collection="bican-2026",
            needs_cluster=True,
            needs_gpu=True,
            panels=(("Figure 4A", True, "open", "gpu"),),
        )
        #   #6: open_panel_ratio 0.5 (1 open reproducible out of 2 data-backed panels), laptop (2)
        doi_bican_half_open = "10.1016/j.cell.2026.10.025"
        self._make_feasible_triage(
            doi_bican_half_open,
            title="BICAN partial controlled panels",
            collection="bican-2026",
            panels=(
                ("Figure 5A", True, "open", "laptop"),
                ("Figure 5B", False, "controlled", "cluster"),
            ),
        )
        # #7: Tied at 10 combined votes, non-BICAN (collection_priority = 0), open_panel_ratio 1.0, laptop (2)
        doi_nonbican_10 = "10.1126/science.nonbican10"
        self._make_feasible_triage(
            doi_nonbican_10,
            title="Non-BICAN 10-vote laptop study",
            collection="",
            panels=(("Figure 1B", True, "open", "laptop"),),
        )

        gh_issues = [
            {"number": 1, "html_url": "https://github.com/runpapers/runpapers/issues/1", "title": f"Paper request: {doi_avail}", "body": "", "state": "open", "created_at": "2026-11-10T00:00:00Z", "reactions": {"+1": 49}},
            {"number": 2, "html_url": "https://github.com/runpapers/runpapers/issues/2", "title": f"Paper request: {doi_inprog_pack}", "body": "", "state": "open", "created_at": "2026-11-11T00:00:00Z", "reactions": {"+1": 39}},
            {"number": 3, "html_url": "https://github.com/runpapers/runpapers/issues/3", "title": f"Paper request: {doi_inprog_gh}", "body": "", "state": "open", "labels": [{"name": "request"}, {"name": "in-progress"}], "created_at": "2026-11-12T00:00:00Z", "reactions": {"+1": 34}},
            {"number": 4, "html_url": "https://github.com/runpapers/runpapers/issues/4", "title": f"Paper request: {doi_closed_np}", "body": "", "state": "closed", "state_reason": "not_planned", "created_at": "2026-11-13T00:00:00Z", "reactions": {"+1": 29}},
            {"number": 5, "html_url": "https://github.com/runpapers/runpapers/issues/5", "title": f"Paper request: {doi_untriaged}", "body": "", "state": "open", "created_at": "2026-11-20T00:00:00Z", "reactions": {"+1": 8}},
            {"number": 6, "html_url": "https://github.com/runpapers/runpapers/issues/6", "title": f"Paper request: {doi_invalid_triage}", "body": "", "state": "open", "created_at": "2026-11-20T01:00:00Z", "reactions": {"+1": 3}},
            {"number": 7, "html_url": "https://github.com/runpapers/runpapers/issues/7", "title": f"Paper request: {doi_awaiting_np}", "body": "", "state": "open", "created_at": "2026-11-20T02:00:00Z", "reactions": {"+1": 5}},
            {"number": 10, "html_url": "https://github.com/runpapers/runpapers/issues/10", "title": f"Paper request: {doi_top_votes}", "body": "", "state": "open", "created_at": "2026-11-23T00:00:00Z", "reactions": {"+1": 6}},  # 7 gh + 8 web = 15
            {"number": 11, "html_url": "https://github.com/runpapers/runpapers/issues/11", "title": f"Paper request: {doi_bican_lap_old}", "body": "", "state": "open", "created_at": "2026-11-18T10:00:00Z", "reactions": {"+1": 5}},  # 6 gh + 4 web = 10
            {"number": 12, "html_url": "https://github.com/runpapers/runpapers/issues/12", "title": f"Paper request: {doi_bican_lap_new}", "body": "", "state": "open", "created_at": "2026-11-22T10:00:00Z", "reactions": {"+1": 5}},  # 6 gh + 4 web = 10
            {"number": 13, "html_url": "https://github.com/runpapers/runpapers/issues/13", "title": f"Paper request: {doi_bican_cluster}", "body": "", "state": "open", "created_at": "2026-11-17T10:00:00Z", "reactions": {"+1": 6}},  # 7 gh + 3 web = 10
            {"number": 14, "html_url": "https://github.com/runpapers/runpapers/issues/14", "title": f"Paper request: {doi_bican_gpu}", "body": "", "state": "open", "created_at": "2026-11-16T10:00:00Z", "reactions": {"+1": 6}},  # 7 gh + 3 web = 10
            {"number": 15, "html_url": "https://github.com/runpapers/runpapers/issues/15", "title": f"Paper request: {doi_bican_half_open}", "body": "", "state": "open", "created_at": "2026-11-15T10:00:00Z", "reactions": {"+1": 7}},  # 8 gh + 2 web = 10
            {"number": 16, "html_url": "https://github.com/runpapers/runpapers/issues/16", "title": f"Paper request: {doi_nonbican_10}", "body": "", "state": "open", "created_at": "2026-11-14T10:00:00Z", "reactions": {"+1": 4}},  # 5 gh + 5 web = 10
        ]
        requests_log.sync_github(self.reg, fetch=lambda u, tok: gh_issues if "page=1" in u else [], resolve_online=False)

        intake_path = self.root / "build" / "intake.json"
        registry.write_json(intake_path, {
            "votes": {
                doi_top_votes: 8,
                doi_bican_lap_old: 4,
                doi_bican_lap_new: 4,
                doi_bican_cluster: 3,
                doi_bican_gpu: 3,
                doi_bican_half_open: 2,
                doi_nonbican_10: 5,
            },
            "approved_comments": {},
        })

        # Verify `rp triage lint <doi> --json` and `rp triage lint --all` CLI wiring
        buf_tr_ok = io.StringIO()
        with contextlib.redirect_stdout(buf_tr_ok):
            cli.main(["triage", "lint", doi_bican_lap_old, "--json"])
        self.assertTrue(json.loads(buf_tr_ok.getvalue())["ok"])

        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as cm_bad:
                cli.main(["triage", "lint", doi_invalid_triage, "--json"])
        self.assertEqual(cm_bad.exception.code, 1)

        # Verify `rp requests rank --json` default limit = 2
        buf_rank = io.StringIO()
        with contextlib.redirect_stdout(buf_rank):
            cli.main(["requests", "rank", "--intake", str(intake_path), "--json"])
        ranked = json.loads(buf_rank.getvalue())

        self.assertEqual(ranked["limit"], 2)
        self.assertEqual(ranked["excluded_counts"], {"available": 1, "in_progress": 2, "not_possible": 1})

        excluded_dois = {doi_avail, doi_inprog_pack, doi_inprog_gh, doi_closed_np}
        all_surfaced = {x["doi"] for x in ranked["needs_triage"]} | {x["doi"] for x in ranked["ready"]}
        self.assertTrue(excluded_dois.isdisjoint(all_surfaced))

        nt_by_doi = {x["doi"]: x for x in ranked["needs_triage"]}
        self.assertEqual(set(nt_by_doi), {doi_untriaged, doi_invalid_triage, doi_awaiting_np})
        self.assertEqual(nt_by_doi[doi_untriaged]["triage_state"], "missing")
        self.assertFalse(nt_by_doi[doi_untriaged]["needs_not_possible_confirmation"])
        self.assertEqual(nt_by_doi[doi_invalid_triage]["triage_state"], "invalid")
        self.assertFalse(nt_by_doi[doi_invalid_triage]["needs_not_possible_confirmation"])
        self.assertEqual(nt_by_doi[doi_awaiting_np]["triage_state"], "awaiting_not_possible_confirmation")
        self.assertTrue(nt_by_doi[doi_awaiting_np]["needs_not_possible_confirmation"])
        self.assertIn("controlled clinical access", nt_by_doi[doi_awaiting_np]["not_possible_reason"])
        self.assertEqual([x["doi"] for x in ranked["needs_not_possible_confirmation"]], [doi_awaiting_np])

        expected_ready_order = [
            doi_top_votes,
            doi_bican_lap_old,
            doi_bican_lap_new,
            doi_bican_cluster,
            doi_bican_gpu,
            doi_bican_half_open,
            doi_nonbican_10,
        ]
        self.assertEqual([r["doi"] for r in ranked["ready"]], expected_ready_order)
        self.assertEqual([r["rank"] for r in ranked["ready"]], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual([r["doi"] for r in ranked["recommended"]], [doi_top_votes, doi_bican_lap_old])

        ready_by_doi = {r["doi"]: r for r in ranked["ready"]}
        self.assertEqual(ready_by_doi[doi_top_votes]["votes"], 15)
        self.assertEqual(ready_by_doi[doi_top_votes]["website_votes"], 8)
        self.assertEqual(ready_by_doi[doi_top_votes]["github_votes"], 7)
        self.assertEqual(ready_by_doi[doi_top_votes]["collection_priority"], 0)
        self.assertEqual(ready_by_doi[doi_bican_lap_old]["collection_priority"], 1)
        self.assertEqual(ready_by_doi[doi_bican_lap_old]["open_panel_ratio"], 1.0)
        self.assertEqual(ready_by_doi[doi_bican_lap_old]["open_reproducible_panels"], 2)
        self.assertEqual(ready_by_doi[doi_bican_lap_old]["data_backed_panels"], 2)
        self.assertEqual(ready_by_doi[doi_bican_lap_old]["compute_simplicity"], 2)
        self.assertEqual(ready_by_doi[doi_bican_cluster]["compute_simplicity"], 1)
        self.assertEqual(ready_by_doi[doi_bican_gpu]["compute_simplicity"], 0)
        self.assertEqual(ready_by_doi[doi_bican_half_open]["open_panel_ratio"], 0.5)
        self.assertEqual(ready_by_doi[doi_nonbican_10]["collection_priority"], 0)

        # Custom --limit 3 recommends top 3
        buf_rank3 = io.StringIO()
        with contextlib.redirect_stdout(buf_rank3):
            cli.main(["requests", "rank", "--limit", "3", "--intake", str(intake_path), "--json"])
        ranked3 = json.loads(buf_rank3.getvalue())
        self.assertEqual([r["doi"] for r in ranked3["recommended"]], expected_ready_order[:3])

    def test_status_transitions_append_dated_events_with_only_four_public_statuses(self):
        doi_build = "10.1016/j.cell.2026.10.026"
        doi_np = "10.1016/j.cell.2026.10.034"
        self._write_triage(doi_build, VALID_FEASIBLE_TOML)
        self._write_triage(doi_np, VALID_NOT_POSSIBLE_TOML)

        gh_day1 = [
            {"number": 10, "html_url": "https://github.com/runpapers/runpapers/issues/10", "title": f"Paper request: {doi_build}", "body": "", "state": "open", "created_at": "2026-11-25T00:00:00Z", "reactions": {"+1": 4}},
            {"number": 11, "html_url": "https://github.com/runpapers/runpapers/issues/11", "title": f"Paper request: {doi_np}", "body": "", "state": "open", "created_at": "2026-11-25T01:00:00Z", "reactions": {"+1": 2}},
        ]
        requests_log.sync_github(self.reg, fetch=lambda u, tok: gh_day1 if "page=1" in u else [], resolve_online=False)

        stats_dir = self.tmp / "stats-loop"
        stats_out = self.root / "build" / "stats.json"
        noop_http = lambda url, **kw: (200, "[]" if "releases" in url else "{}")

        # Day 1: both open requests start as `Requested` (even though doi_np has feasible=false triage awaiting confirmation)
        stats.pull(self.reg, date_str="2026-11-26", stats_dir=stats_dir, out_path=stats_out, env={}, http_fn=noop_http)
        ev1 = stats.read_events(stats_dir / "events.jsonl")
        by_doi_1 = {e["doi"]: e for e in ev1}
        self.assertEqual(by_doi_1[doi_build]["to"], "Requested")
        self.assertEqual(by_doi_1[doi_np]["to"], "Requested")

        # Day 2: doi_build issue gets label `in-progress`; doi_np issue is closed `not_planned`
        gh_day2 = [
            {**gh_day1[0], "labels": [{"name": "request"}, {"name": "in-progress"}]},
            {**gh_day1[1], "state": "closed", "state_reason": "not_planned"},
        ]
        requests_log.sync_github(self.reg, fetch=lambda u, tok: gh_day2 if "page=1" in u else [], resolve_online=False)
        stats.pull(self.reg, date_str="2026-11-27", stats_dir=stats_dir, out_path=stats_out, env={}, http_fn=noop_http)
        ev2 = [e for e in stats.read_events(stats_dir / "events.jsonl") if e["date"] == "2026-11-27"]
        tr2 = {e["doi"]: (e["from"], e["to"], e["reason"]) for e in ev2}
        self.assertEqual(tr2[doi_build][:2], ("Requested", "In progress"))
        self.assertEqual(tr2[doi_np][:2], ("Requested", "Not possible"))
        self.assertIn("conceptual synthesis", tr2[doi_np][2])

        # Day 3: doi_build pack is published -> `In progress -> Available`
        self._create_stub_pack(doi_build, published=True)
        stats.pull(self.reg, date_str="2026-11-28", stats_dir=stats_dir, out_path=stats_out, env={}, http_fn=noop_http)
        ev3 = [e for e in stats.read_events(stats_dir / "events.jsonl") if e["date"] == "2026-11-28"]
        self.assertEqual(len(ev3), 1)
        self.assertEqual((ev3[0]["doi"], ev3[0]["from"], ev3[0]["to"]), (doi_build, "In progress", "Available"))

        # Every recorded status in events.jsonl and stats.json belongs strictly to the 4 public statuses
        for ev in stats.read_events(stats_dir / "events.jsonl"):
            self.assertIn(ev["to"], stats.PUBLIC_STATUSES)
            if ev["from"] is not None:
                self.assertIn(ev["from"], stats.PUBLIC_STATUSES)
        pub_stats = json.loads(stats_out.read_text(encoding="utf-8"))
        for p_info in pub_stats["papers"].values():
            self.assertIn(p_info["status"], stats.PUBLIC_STATUSES)

    def test_publish_queues_single_completion_notice_with_page_and_zenodo_doi(self):
        from unittest import mock

        canon_doi = "10.1016/j.cell.2026.10.026"
        alias_preprint = "10.1101/2025.09.10.612345"
        self._write_triage(canon_doi, VALID_FEASIBLE_TOML)

        # Open GitHub request issue #18 submitted under the bioRxiv preprint alias by user `scientist-lee`
        gh_issues = [{
            "number": 18,
            "html_url": "https://github.com/runpapers/runpapers/issues/18",
            "title": f"Paper request: {alias_preprint}",
            "body": f"### DOI or PMID\n\n{alias_preprint}\n",
            "state": "open",
            "user": {"login": "scientist-lee", "type": "User"},
            "created_at": "2026-11-20T10:00:00Z",
            "reactions": {"+1": 6},
        }]
        requests_log.sync_github(self.reg, fetch=lambda u, tok: gh_issues if "page=1" in u else [], resolve_online=False)

        # Build a release for canon_doi (with preprint_doi alias in pack.toml)
        self._create_stub_pack(canon_doi, published=False)
        pk_toml = self.reg.pack_dir(canon_doi) / "pack.toml"
        pk_toml.write_text(
            pk_toml.read_text(encoding="utf-8").replace(
                f'doi = "{canon_doi}"\n',
                f'doi = "{canon_doi}"\npreprint_doi = "{alias_preprint}"\npmid = "43020022"\n',
            ),
            encoding="utf-8",
        )
        pk = self.reg.pack(canon_doi)
        stub_l1 = self.root / "build" / "l1" / pk.slug / "fig1"
        stub_l1.mkdir(parents=True, exist_ok=True)
        (stub_l1 / "figure.png").write_bytes(b"\x89PNG fake")
        registry.write_json(pk.dir / "verify" / "l1.json", {
            "level": "L1",
            "pack_hash": pk.content_hash(),
            "version": "0.1.0",
            "at": "2026-11-25T10:00:00Z",
            "pass": True,
            "recipes": {"fig1": {"pass": True, "pack_hash": pk.content_hash(), "figures": ["figure.png"], "checks": []}},
        })
        release.build(self.reg, pk, force=True)

        ob_dir = self.tmp / "pub_outbox"
        ob_env = {**os.environ, "RUNPAPERS_OUTBOX_DIR": str(ob_dir), "RUNPAPERS_ZENODO_TOKEN": "z-tok", "RUNPAPERS_ZENODO_SANDBOX_TOKEN": "zs-tok"}

        with mock.patch.dict(os.environ, ob_env, clear=True):
            # 1. Publishing to GitHub first (before Zenodo archive DOI exists) does NOT queue a premature notice
            release._mark(pk, "0.1.0", "github", {"tag": f"pack/{pk.slug}/v0.1.0", "url": "https://github.com/runpapers/runpapers/releases/tag/v0.1.0"})
            pre_z = release.queue_completion_notice(self.reg, pk)
            self.assertFalse(pre_z["queued"])
            self.assertEqual(pre_z["reason"], "awaiting_zenodo_doi")
            self.assertEqual(outbox.list_drafts(outbox=ob_dir), [])

            # 2. Zenodo private draft (`publish=False`) and Zenodo sandbox (`sandbox=True`) do NOT queue a public notice
            def fake_zenodo_http(method, url, tok, data=None, ctype="application/json", raw=None):
                if method == "POST" and url.endswith("/api/deposit/depositions"):
                    return {
                        "id": 9001,
                        "links": {"bucket": "https://zenodo.example/bucket/9001", "html": "https://zenodo.org/deposit/9001"},
                        "metadata": {"prereserve_doi": {"doi": "10.5281/zenodo.9001"}},
                    }
                if method == "PUT" and "/bucket/" in url:
                    return {}
                if method == "PUT" and "/depositions/" in url:
                    return {
                        "id": 9001,
                        "links": {"bucket": "https://zenodo.example/bucket/9001", "html": "https://zenodo.org/deposit/9001"},
                        "metadata": {"prereserve_doi": {"doi": "10.5281/zenodo.9001"}},
                    }
                if method == "GET" and "/depositions/" in url:
                    return {
                        "id": 9001,
                        "submitted": False,
                        "files": [],
                        "links": {"bucket": "https://zenodo.example/bucket/9001", "html": "https://zenodo.org/deposit/9001"},
                    }
                if method == "GET" and "/api/records/" in url and url.endswith("/draft"):
                    return {"id": "9001", "metadata": {}}
                if method == "PUT" and "/api/records/" in url and url.endswith("/draft"):
                    return {"id": "9001", "files": (data or {}).get("files")}
                if method == "POST" and url.endswith("/actions/publish"):
                    return {
                        "id": 9001,
                        "doi": "10.5281/zenodo.7654321",
                        "conceptdoi": "10.5281/zenodo.7654320",
                        "links": {"record_html": "https://zenodo.org/records/7654321"},
                    }
                raise AssertionError(f"unexpected Zenodo call {method} {url}")

            with mock.patch("runpapers.release._http", side_effect=fake_zenodo_http):
                release.publish_zenodo(self.reg, pk, sandbox=True, publish=True)
                self.assertEqual(outbox.list_drafts(outbox=ob_dir), [])

                release.publish_zenodo(self.reg, pk, sandbox=False, publish=False)
                self.assertEqual(outbox.list_drafts(outbox=ob_dir), [])

                # 3. Publishing the live Zenodo record queues EXACTLY ONE `pack-available` (`close_completed`) notice!
                z_res = release.publish_zenodo(self.reg, pk, sandbox=False, publish=True)

            self.assertIn("completion_notice", z_res)
            self.assertTrue(z_res["completion_notice"]["queued"])
            self.assertTrue(z_res["completion_notice"]["ready_to_close"])

            queued = outbox.list_drafts(outbox=ob_dir)
            self.assertEqual(len(queued), 1)
            notice_draft = queued[0]
            self.assertEqual(notice_draft["action"], "close_completed")
            self.assertEqual(notice_draft["category"], "pack-available")
            self.assertEqual(notice_draft["template_id"], "pack-available")
            self.assertEqual(notice_draft["number"], 18)
            self.assertEqual(notice_draft["opener_login"], "scientist-lee")
            self.assertEqual(notice_draft["status"], "pending")
            self.assertIn(f"https://runpapers.com/{ids.page_path(canon_doi)}/", notice_draft["rendered_body"])
            self.assertIn(f"https://runpapers.com/{ids.page_path(canon_doi)}/AGENT.md", notice_draft["rendered_body"])
            self.assertIn("10.5281/zenodo.7654321", notice_draft["rendered_body"])
            self.assertIn("@scientist-lee", notice_draft["rendered_body"])
            self.assertTrue(outbox.validate(notice_draft)["ok"])

            # Verify release.json records completion_notice with ready_to_close=True
            rel_rec = json.loads((pk.dir / "verify" / "release.json").read_text(encoding="utf-8"))
            cn_meta = rel_rec["releases"][-1]["completion_notice"]
            self.assertTrue(cn_meta["ready_to_close"])
            self.assertEqual(cn_meta["issue_number"], 18)
            self.assertEqual(cn_meta["zenodo_doi"], "10.5281/zenodo.7654321")

            # 4. Subsequent Hugging Face publication and repeated `queue_completion_notice` calls are strictly idempotent (still 1 draft)
            release._mark(pk, "0.1.0", "huggingface", {"repo": f"RunPapers/{pk.slug}", "url": f"https://huggingface.co/datasets/RunPapers/{pk.slug}"})
            dup_check = release.queue_completion_notice(self.reg, pk)
            self.assertFalse(dup_check["queued"])
            self.assertTrue(dup_check["already_queued"])
            self.assertEqual(dup_check["draft_id"], notice_draft["id"])
            self.assertEqual(len(outbox.list_drafts(outbox=ob_dir)), 1)

            # 5. Once approved and sent, `close_completed` posts the notice and closes issue #18 with state_reason="completed"
            if shutil.which("openssl"):
                app_dir = self.tmp / "app_creds"
                app_dir.mkdir()
                pem_p = app_dir / "github_app.pem"
                cfg_p = app_dir / "github_app.json"
                subprocess.run(["openssl", "genrsa", "-out", str(pem_p), "2048"], check=True, capture_output=True)
                os.chmod(pem_p, 0o600)
                cfg_p.write_text(json.dumps({"app_id": "112233", "installation_id": "445566"}))
                os.chmod(cfg_p, 0o600)
                send_env = {**ob_env, "RUNPAPERS_GITHUB_APP_CONFIG": str(cfg_p), "RUNPAPERS_GITHUB_APP_PEM": str(pem_p)}
                gh_actions = []

                def fake_close_gh(method, url, body_bytes, headers):
                    payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else None
                    gh_actions.append((method, url, payload))
                    if url.endswith("/access_tokens"):
                        return 201, json.dumps({"token": "ghs_avail_tok"})
                    if method == "POST" and url.endswith("/repos/runpapers/runpapers/issues/18/comments"):
                        return 201, json.dumps({"html_url": "https://github.com/runpapers/runpapers/issues/18#issuecomment-77"})
                    if method == "PATCH" and url.endswith("/repos/runpapers/runpapers/issues/18"):
                        return 200, json.dumps({"number": 18, "state": "closed", "state_reason": "completed"})
                    raise AssertionError(f"unexpected {method} {url}")

                sent_res = outbox.approve_and_send(notice_draft["id"], env=send_env, requester=fake_close_gh)
                self.assertTrue(sent_res["sent"])
                self.assertEqual(sent_res["status"], "sent")
                self.assertEqual(gh_actions[-1][0], "PATCH")
                self.assertEqual(gh_actions[-1][2], {"state": "closed", "state_reason": "completed"})

            # 6. Even if the local outbox directory is reset/fresh on another machine, verify/release.json prevents duplicate queueing for #18
            fresh_ob = self.tmp / "fresh_outbox"
            fresh_dup = release.queue_completion_notice(self.reg, pk, outbox_path=fresh_ob)
            self.assertFalse(fresh_dup["queued"])
            self.assertTrue(fresh_dup["already_queued"])
            self.assertEqual(fresh_dup["issue_number"], 18)
            self.assertEqual(outbox.list_drafts(outbox=fresh_ob), [])

            # 7. Once canonical #18 is closed (`completed`) and an open duplicate #19 (`duplicate_of` #18) remains open,
            # `queue_completion_notice` skips the duplicate rather than closing it as completed.
            gh_closed_with_dup = [
                {
                    "number": 18,
                    "html_url": "https://github.com/runpapers/runpapers/issues/18",
                    "title": f"Paper request: {alias_preprint}",
                    "body": f"### DOI or PMID\n\n{alias_preprint}\n",
                    "state": "closed",
                    "state_reason": "completed",
                    "user": {"login": "scientist-lee"},
                    "created_at": "2026-11-22T09:00:00Z",
                    "reactions": {"+1": 6},
                },
                {
                    "number": 19,
                    "html_url": "https://github.com/runpapers/runpapers/issues/19",
                    "title": f"Paper request: {canon_doi}",
                    "body": f"### DOI or PMID\n\n{canon_doi}\n",
                    "state": "open",
                    "user": {"login": "reader-two"},
                    "created_at": "2026-11-23T09:00:00Z",
                    "reactions": {"+1": 1},
                },
            ]
            # Write synced state where #18 was canonical and #19 was marked duplicate_of #18 before #18 closed
            requests_log.sync_github(self.reg, fetch=lambda u, tok: [
                {**gh_closed_with_dup[0], "state": "open", "state_reason": None},
                gh_closed_with_dup[1],
            ] if "page=1" in u else [], resolve_online=False)
            gh_path = self.root / "requests" / "github.json"
            gh_doc = json.loads(gh_path.read_text(encoding="utf-8"))
            for row in gh_doc["issues"]:
                if row["number"] == 18:
                    row["state"] = "closed"
                    row["state_reason"] = "completed"
            gh_path.write_text(json.dumps(gh_doc, indent=2), encoding="utf-8")
            self.assertIsNone(requests_log.open_request_issue(self.reg, canon_doi))
            self.assertEqual(release.queue_completion_notice(self.reg, pk)["reason"], "no_open_request_issue")

            # 8. If a brand-new canonical request issue #99 opens later (not a duplicate), historical `sent` #18 does NOT suppress #99
            requests_log.sync_github(self.reg, fetch=lambda u, tok: [
                gh_closed_with_dup[0],
                {
                    "number": 99,
                    "html_url": "https://github.com/runpapers/runpapers/issues/99",
                    "title": f"Paper request: {canon_doi}",
                    "body": f"### DOI or PMID\n\n{canon_doi}\n",
                    "state": "open",
                    "user": {"login": "new-requester"},
                    "created_at": "2026-11-25T09:00:00Z",
                    "reactions": {"+1": 2},
                },
            ] if "page=1" in u else [], resolve_online=False)
            reopened_notice = release.queue_completion_notice(self.reg, pk)
            self.assertTrue(reopened_notice["queued"])
            self.assertEqual(reopened_notice["issue_number"], 99)

            # 9. Post-release outbox errors (e.g. outbox path inside repo checkout) warn and return cleanly without crashing publish_zenodo
            bad_ob_env = {"RUNPAPERS_OUTBOX_DIR": str(self.root / "inside_repo_outbox")}
            err_buf = io.StringIO()
            with mock.patch.dict(os.environ, bad_ob_env, clear=False), mock.patch("sys.stderr", err_buf):
                safe_notice = release.queue_completion_notice(self.reg, pk, outbox_path=self.root / "inside_repo_outbox")
            self.assertFalse(safe_notice["queued"])
            self.assertEqual(safe_notice["reason"], "outbox_error")
            self.assertIn("warning: completion notice not queued", err_buf.getvalue())

    def test_one_click_shortlist_and_not_possible_inbox_payloads(self):
        import contextlib

        doi_a = "10.1016/j.cell.2026.10.021"
        doi_b = "10.1016/j.cell.2026.10.022"
        doi_c = "10.1016/j.cell.2026.10.023"
        doi_np = "10.1016/j.cell.2026.10.034"

        self._make_feasible_triage(doi_a, title="Human putamen cell-type abundance atlas", collection="bican-2026")
        self._make_feasible_triage(doi_b, title="Marmoset striatal patch-seq developmental map", collection="bican-2026")
        self._make_feasible_triage(doi_c, title="Cross-species basal ganglia interneuron taxonomy", collection="bican-2026")
        self._write_triage(doi_np, VALID_NOT_POSSIBLE_TOML)

        gh_issues = [
            {"number": 31, "html_url": "https://github.com/runpapers/runpapers/issues/31", "title": f"Paper request: {doi_a}", "body": "", "state": "open", "created_at": "2026-11-20T00:00:00Z", "reactions": {"+1": 11}},
            {"number": 32, "html_url": "https://github.com/runpapers/runpapers/issues/32", "title": f"Paper request: {doi_b}", "body": "", "state": "open", "created_at": "2026-11-21T00:00:00Z", "reactions": {"+1": 8}},
            {"number": 33, "html_url": "https://github.com/runpapers/runpapers/issues/33", "title": f"Paper request: {doi_c}", "body": "", "state": "open", "created_at": "2026-11-22T00:00:00Z", "reactions": {"+1": 5}},
            {"number": 34, "html_url": "https://github.com/runpapers/runpapers/issues/34", "title": f"Paper request: {doi_np}", "body": "", "state": "open", "created_at": "2026-11-23T00:00:00Z", "reactions": {"+1": 3}},
        ]
        requests_log.sync_github(self.reg, fetch=lambda u, tok: gh_issues if "page=1" in u else [], resolve_online=False)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.main(["requests", "inbox-prompts", "--json"])
        prompts = json.loads(buf.getvalue())

        shortlist = prompts["shortlist"]
        self.assertIsNotNone(shortlist)
        self.assertEqual(shortlist["recommended_dois"], [doi_a, doi_b])
        self.assertEqual(shortlist["alternate_dois"], [doi_a, doi_c])
        self.assertEqual(len(shortlist["options"]), 3)
        self.assertEqual(shortlist["rec"], shortlist["options"][0])
        self.assertIn("Hold new pack starts this week", shortlist["options"])

        np_list = prompts["not_possible"]
        self.assertEqual(len(np_list), 1)
        np_prompt = np_list[0]
        self.assertEqual(np_prompt["doi"], doi_np)
        self.assertIn("conceptual synthesis", np_prompt["context"])
        self.assertEqual(
            np_prompt["options"],
            ["Confirm Not possible and queue explanation", "Keep open in Requested and re-check sources"],
        )

        # Every prose payload obeys < 1,200 chars, whole sentences, zero backticks, zero underscores, and zero CLI commands
        for payload in (shortlist, np_prompt):
            fields = [payload["question"], payload["context"], payload["options_str"], payload["rec"], payload["why"], payload["meanwhile"]]
            joined = " ".join(fields)
            self.assertLess(len(joined), 1200)
            self.assertNotIn("`", joined)
            self.assertNotIn("_", joined)
            self.assertNotIn("rp ", joined.lower())
            self.assertTrue(payload["question"].endswith("?"))
            self.assertTrue(payload["context"].endswith("."))
            self.assertTrue(payload["why"].endswith("."))

        # Adversarial numeric-heavy & biology-term ("definitive endoderm", "proof of concept") titles and reasons pass Lab prose/tone rules
        import re

        adv_ranked = {
            "recommended": [
                {"doi": doi_a, "title": "Definitive endoderm cell atlas of 32 regions across 12 donors at stage 3 (2026)", "votes": 12},
                {"doi": doi_b, "title": "Proof of concept 10x and 3' spatial map across 24 cortical areas in 8 macaques", "votes": 9},
            ],
            "ready": [
                {"doi": doi_a, "title": "Definitive endoderm cell atlas of 32 regions across 12 donors at stage 3 (2026)", "votes": 12},
                {"doi": doi_b, "title": "Proof of concept 10x and 3' spatial map across 24 cortical areas in 8 macaques", "votes": 9},
                {"doi": doi_c, "title": "Groundbreaking stage-2 lineage map across 16 organoids", "votes": 6},
            ],
            "needs_not_possible_confirmation": [
                {
                    "doi": doi_np,
                    "issue": "https://github.com/runpapers/runpapers/issues/34",
                    "title": "Definitive endoderm atlas of 32 regions across 12 donors at stage 3",
                    "votes": 4,
                    "not_possible_reason": "Figures 1, 2, 3, and 4 depend on controlled-access dbGaP phs002345.v1.p1 genotypes from 1,250 donors at p < 1e-8.",
                }
            ],
        }
        adv_short = requests_log.build_shortlist_inbox_prompt(adv_ranked)
        adv_np = requests_log.build_not_possible_inbox_prompts(adv_ranked)[0]
        hype_rx = re.compile(
            r"\b(prove[sd]?|proof of|definitive(ly)?|groundbreaking|revolutionary|game[- ]changing|paradigm[- ]shifting|unprecedented|undeniabl[ey]|irrefutabl[ey]|conclusively)\b",
            re.IGNORECASE,
        )
        num_rx = re.compile(r"(?<![A-Za-z0-9])[-+±~≈<>=]*\d[\d.,:/]*(?:e-?\d+)?%?")
        for adv_p in (adv_short, adv_np):
            comb = " ".join([adv_p["context"], adv_p["question"], adv_p["why"]])
            words = re.findall(r"[A-Za-z][A-Za-z'-]*", comb)
            nums = num_rx.findall(comb)
            self.assertLessEqual(len(adv_p["question"]) + len(adv_p["context"]), 1200)
            self.assertLessEqual(len(nums), max(4, len(words) // 18), f"too many numbers {nums} in {comb!r}")
            self.assertIsNone(hype_rx.search(comb), f"hype matched in {comb!r}")
            self.assertIsNone(hype_rx.search(adv_p["options_str"]), f"hype matched in options {adv_p['options_str']!r}")
            self.assertNotIn("`", comb + adv_p["options_str"])
            self.assertNotIn("_", comb + adv_p["options_str"])


if __name__ == "__main__":
    unittest.main()
