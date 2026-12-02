"""Offline unit tests for `src/runpapers/intake.py` (desktop Worker pull, open/closed GitHub `request`
deduplication, local outbox draft staging outside the repository, comment moderation/rejection, public export
privacy, and unauthenticated `selftest.py` intake checks)."""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
import urllib.parse
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _tmp  # noqa: E402
_tmp.ensure_roomy_tmpdir()

from runpapers import cli, intake, requests_log  # noqa: E402


def _load_selftest():
    path = REPO_ROOT / "deploy" / "cloudflare" / "selftest.py"
    spec = importlib.util.spec_from_file_location("rp_cf_selftest", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeHTTPResponse(io.BytesIO):
    def __init__(self, body=b"", status=200, headers=None):
        super().__init__(body)
        self.status = status
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _FakeIntakeBackend:
    """Stateful in-memory mock of the Cloudflare Worker admin endpoints + read-only GitHub Issues API."""

    def __init__(self, *, requests=None, comments=None, votes=None, gh_pages=None, sitekey="0x4AAA_sitekey"):
        self.requests = {r["doi"]: dict(r) for r in (requests or [])}
        self.comments = {c["id"]: dict(c) for c in (comments or [])}
        self.votes = dict(votes or {})
        self.gh_pages = list(gh_pages or [[]])
        self.worker_calls = []
        self.gh_calls = []
        self.sitekey = sitekey

    def __call__(self, method, url, body_bytes=None, headers=None):
        headers = dict(headers or {})
        payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else None

        if url.startswith("https://runpapers.com/_rp/api/"):
            self.worker_calls.append((method, url, payload, headers))
            if "/_rp/api/admin/" in url and headers.get("Authorization") != "Bearer test-intake-secret":
                return 401, json.dumps({"ok": False, "error": "Unauthorized."})

            if method == "GET" and url.startswith("https://runpapers.com/_rp/api/admin/queue"):
                ta = "st-" if "test_action=st-" in url else ""
                reqs = [
                    r for r in self.requests.values()
                    if r.get("status") == "pending_issue"
                    and (r.get("test_action", "").startswith("st-") if ta else not r.get("test_action", "").startswith("st-"))
                ]
                pend = [
                    c for c in self.comments.values()
                    if c.get("status") == "pending"
                    and (c.get("test_action", "").startswith("st-") if ta else not c.get("test_action", "").startswith("st-"))
                ]
                scr = [
                    c for c in self.comments.values()
                    if c.get("status") == "screened"
                    and (c.get("test_action", "").startswith("st-") if ta else not c.get("test_action", "").startswith("st-"))
                ]
                return 200, json.dumps({"ok": True, "pending_requests": reqs, "pending_comments": pend, "screened_comments": scr})

            if method == "POST" and url == "https://runpapers.com/_rp/api/admin/moderate":
                verdict = payload.get("verdict")
                if payload.get("target") == "request" or (payload.get("doi") and not payload.get("id")):
                    doi = payload["doi"]
                    if verdict == "reject":
                        existed = self.requests.pop(doi, None) is not None
                        return 200, json.dumps({"ok": True, "doi": doi, "deleted": existed})
                    if doi not in self.requests:
                        return 404, json.dumps({"ok": False, "error": "Request not found."})
                    self.requests[doi]["status"] = verdict
                    if payload.get("github_issue_url"):
                        self.requests[doi]["github_issue_url"] = payload["github_issue_url"]
                    return 200, json.dumps({"ok": True, "doi": doi, "status": verdict})

                cid = payload["id"]
                if verdict == "reject":
                    existed = self.comments.pop(cid, None) is not None
                    return 200, json.dumps({"ok": True, "id": cid, "deleted": existed})
                if cid not in self.comments:
                    return 404, json.dumps({"ok": False, "error": "Comment not found."})
                next_st = {"screen": "screened", "screened": "screened", "approve": "approved", "approved": "approved", "issue_opened": "issue_opened"}[verdict]
                self.comments[cid]["status"] = next_st
                if payload.get("screen_note") is not None:
                    self.comments[cid]["screen_note"] = payload["screen_note"]
                if payload.get("github_issue_url"):
                    self.comments[cid]["github_issue_url"] = payload["github_issue_url"]
                return 200, json.dumps({"ok": True, "id": cid, "status": next_st})

            if method == "GET" and url in (
                "https://runpapers.com/_rp/api/public-counts",
                "https://runpapers.com/_rp/api/admin/public-snapshot",
            ):
                pub_votes = {d: n for d, n in self.votes.items() if not d.startswith("st-") and n > 0}
                pub_comments = {}
                for c in self.comments.values():
                    if c.get("status") == "approved" and c.get("kind", "comment") == "comment" and not c.get("test_action"):
                        pub_comments.setdefault(c["doi"], []).append({
                            "id": c["id"],
                            "name": c.get("author_name"),
                            "created_date": c["created_date"],
                            "body": c["body"],
                        })
                return 200, json.dumps({"turnstile_sitekey": self.sitekey, "votes": pub_votes, "approved_comments": pub_comments})

        if url.startswith("https://api.github.com/repos/runpapers/runpapers/issues"):
            self.gh_calls.append((method, url, payload))
            if method != "GET":
                raise AssertionError(f"intake.py must never perform unapproved GitHub HTTP writes (got {method} {url})")
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
            page = int((qs.get("page") or ["1"])[0])
            items = self.gh_pages[page - 1] if 1 <= page <= len(self.gh_pages) else []
            return 200, json.dumps(items)

        raise AssertionError(f"Unexpected HTTP call: {method} {url}")


class IntakePullOutboxAndModerationTests(unittest.TestCase):
    def test_pull_stages_single_outbox_draft_deduplicates_open_and_closed_and_skips_selftest(self):
        open_doi = "10.1016/j.neuron.2025.04.001"
        closed_doi = "10.1126/science.abc9999"
        closed_pmid = "38881111"
        new_doi = "10.1038/s41586-026-09999-1"

        # Page 1 has 100 entries (99 filler PRs + 1 open request issue) so pagination advances to Page 2 (closed request issue).
        page1 = [{"number": i, "pull_request": {}, "state": "open"} for i in range(1, 100)] + [
            {
                "number": 100,
                "html_url": "https://github.com/runpapers/runpapers/issues/100",
                "title": f"Paper request: {open_doi}",
                "body": f"### DOI or PMID\n\n{open_doi}\n",
                "state": "open",
            }
        ]
        page2 = [
            {
                "number": 42,
                "html_url": "https://github.com/runpapers/runpapers/issues/42",
                "title": "Paper request: PMID 38881111",
                "body": f"### DOI or PMID\n\n{closed_pmid}\n",
                "state": "closed",
                "state_reason": "not_planned",
            }
        ]

        backend = _FakeIntakeBackend(
            requests=[
                {
                    "doi": open_doi,
                    "pmid": None,
                    "title": "Already open on GitHub",
                    "status": "pending_issue",
                    "test_action": "",
                },
                {
                    "doi": closed_doi,
                    "pmid": closed_pmid,
                    "title": "Closed earlier on GitHub (matched by PMID)",
                    "status": "pending_issue",
                    "test_action": "",
                },
                {
                    "doi": new_doi,
                    "pmid": "39990001",
                    "title": "Conserved interneuron programs across primate striatum",
                    "first_author": "Mei Lin",
                    "journal": "Nature",
                    "year": 2026,
                    "why": "Compare Figures 2B & 3A <script>alert(1)</script> cc @someone and alice@example.org",
                    "status": "pending_issue",
                    "test_action": "",
                },
                {
                    "doi": "st-deadbeef:10.1038/s41586-026-00001-0",
                    "pmid": None,
                    "title": "Self-test request must never stage a draft",
                    "status": "pending_issue",
                    "test_action": "st-deadbeef",
                },
            ],
            gh_pages=[page1, page2],
        )

        # Refuses outbox path inside the repository even when cwd is outside the repository, and rejects traversal IDs
        with tempfile.TemporaryDirectory() as cwd_tmp:
            prev_cwd = os.getcwd()
            try:
                os.chdir(cwd_tmp)
                with self.assertRaises(intake.IntakeError):
                    intake.outbox_dir(path=REPO_ROOT / "bad-outbox")
            finally:
                os.chdir(prev_cwd)
        for bad_id in ("../escape", "sub/file", "..", ".hidden", ""):
            with self.assertRaises(intake.IntakeError):
                intake.record_sent_issue("https://github.com/runpapers/runpapers/issues/1", draft_id=bad_id)

        with tempfile.TemporaryDirectory() as td:
            ob = Path(td) / "outbox"
            env = {
                "RP_INTAKE_SECRET": "test-intake-secret",
                "RUNPAPERS_OUTBOX_DIR": str(ob),
                "GITHUB_REPOSITORY": "runpapers/runpapers",
            }
            res = intake.pull_intake(env=env, requester=backend)

            # Zero GitHub POSTs; 1 draft staged in outbox; open & closed existing issues marked duplicate; st-* ignored
            self.assertTrue(all(m == "GET" for m, _, _ in backend.gh_calls))
            self.assertEqual(len(res["staged_requests"]), 1)
            self.assertEqual(res["staged_requests"][0]["doi"], new_doi)
            self.assertEqual(len(res["duplicates"]), 2)
            self.assertEqual(backend.requests[open_doi]["status"], "duplicate")
            self.assertEqual(backend.requests[closed_doi]["status"], "duplicate")
            self.assertEqual(backend.requests["st-deadbeef:10.1038/s41586-026-00001-0"]["status"], "pending_issue")

            draft_files = list((ob / "queue").glob("*.json"))
            self.assertEqual(len(draft_files), 1)
            draft = json.loads(draft_files[0].read_text())
            self.assertEqual(draft["action"], "create_issue")
            self.assertEqual(draft["category"], "website-request-issue")
            self.assertEqual(draft["template_id"], "website-request-issue")
            self.assertEqual(draft["intake_source"], {"target": "request", "doi": new_doi, "pmid": "39990001"})
            self.assertEqual(draft["labels"], ["request"])
            self.assertEqual(draft["status"], "pending")
            self.assertEqual(draft["draft_mode"], "drafts")
            self.assertIn("Requested on the website.", draft["rendered_body"])
            self.assertIn("Automated update from RunPapers", draft["rendered_body"])
            self.assertEqual(
                requests_log._issue_ident({"title": draft["title"], "body": draft["rendered_body"]}),
                new_doi,
            )
            self.assertNotIn("<script>", draft["rendered_body"])
            self.assertNotIn("alice@example.org", draft["rendered_body"])
            self.assertNotIn("@someone", draft["rendered_body"])

            # Every Worker admin call carried X-RunPapers-Internal: 1
            for _, _, _, hdrs in backend.worker_calls:
                self.assertEqual(hdrs.get("X-RunPapers-Internal"), "1")

            # Re-running pull while draft is still pending in outbox is idempotent (creates zero extra files)
            res2 = intake.pull_intake(env=env, requester=backend)
            self.assertEqual(res2["staged_requests"], [])
            self.assertEqual(len(res2["already_staged"]), 1)
            self.assertEqual(len(list((ob / "queue").glob("*.json"))), 1)

            # Once the outbox draft is approved and sent, record_sent_issue marks the Worker row `issue_opened`
            sent = intake.record_sent_issue(
                "https://github.com/runpapers/runpapers/issues/501",
                draft_id=draft["id"],
                env=env,
                requester=backend,
            )
            self.assertEqual(sent["status"], "issue_opened")
            self.assertEqual(backend.requests[new_doi]["status"], "issue_opened")
            self.assertEqual(backend.requests[new_doi]["github_issue_url"], "https://github.com/runpapers/runpapers/issues/501")
            updated_draft = json.loads(draft_files[0].read_text())
            self.assertEqual(updated_draft["status"], "sent")

    def test_pre_approval_invisibility_and_approved_comment_export_fields(self):
        doi = "10.1016/j.cell.2026.10.012"
        backend = _FakeIntakeBackend(
            votes={doi: 7, "st-deadbeef:" + doi: 99},
            comments=[
                {
                    "id": "c_named",
                    "doi": doi,
                    "kind": "comment",
                    "author_name": "Dr. Rivera",
                    "body": "Donor-level proportions match our macaque cohort.",
                    "status": "pending",
                    "screen_note": None,
                    "test_action": "",
                    "created_date": "2026-11-25",
                    "created_at": 1795615200,
                },
                {
                    "id": "c_anon",
                    "doi": doi,
                    "kind": "comment",
                    "author_name": None,
                    "body": "Helpful guardrail note on ambient RNA.",
                    "status": "pending",
                    "screen_note": None,
                    "test_action": "",
                    "created_date": "2026-11-25",
                    "created_at": 1795615300,
                },
                {
                    "id": "c_selftest",
                    "doi": doi,
                    "kind": "comment",
                    "author_name": "Bot",
                    "body": "st probe",
                    "status": "approved",
                    "test_action": "st-deadbeef",
                    "created_date": "2026-11-25",
                    "created_at": 1795615400,
                },
            ],
        )
        env = {"RP_INTAKE_SECRET": "test-intake-secret"}

        # 1. Pending comments never appear in public export
        snap0 = intake.export_public(env=env, requester=backend)
        self.assertEqual(snap0["votes"], {doi: 7})
        self.assertEqual(snap0["approved_comments"], {})

        # 2. Screened comments still never appear in public export before approval
        intake.screen_comment("c_named", screen_note="Clean replication note", env=env, requester=backend)
        snap1 = intake.export_public(env=env, requester=backend)
        self.assertEqual(snap1["approved_comments"], {})

        # 3. After approval, ONLY approved non-test comments export, with date + optional name + body only
        intake.approve_comment("c_named", env=env, requester=backend)
        intake.approve_comment("c_anon", env=env, requester=backend)
        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "intake_public.json"
            snap2 = intake.export_public(out_path=out_file, env=env, requester=backend)
            disk = json.loads(out_file.read_text())
        self.assertEqual(snap2, disk)
        self.assertEqual(
            snap2,
            {
                "turnstile_sitekey": "0x4AAA_sitekey",
                "votes": {doi: 7},
                "approved_comments": {
                    doi: [
                        {
                            "id": "c_named",
                            "name": "Dr. Rivera",
                            "date": "2026-11-25",
                            "created_date": "2026-11-25",
                            "body": "Donor-level proportions match our macaque cohort.",
                        },
                        {
                            "id": "c_anon",
                            "name": None,
                            "date": "2026-11-25",
                            "created_date": "2026-11-25",
                            "body": "Helpful guardrail note on ambient RNA.",
                        },
                    ]
                },
                "feedback": {},
            },
        )

    def test_reject_purges_immediately_and_problem_report_stages_outbox_draft(self):
        doi = "10.1016/j.cell.2026.10.012"
        backend = _FakeIntakeBackend(
            comments=[
                {
                    "id": "c_pii",
                    "doi": doi,
                    "kind": "comment",
                    "author_name": "Spam",
                    "body": "Spam content to purge immediately",
                    "status": "pending",
                    "test_action": "",
                    "created_date": "2026-11-25",
                    "created_at": 1795615200,
                },
                {
                    "id": "p_1",
                    "doi": doi,
                    "kind": "problem",
                    "author_name": "Lab User",
                    "body": "Recipe fig2f failed on macOS arm64: checksum mismatch on sample table.",
                    "status": "pending",
                    "test_action": "",
                    "created_date": "2026-11-25",
                    "created_at": 1795615500,
                },
            ],
        )

        with tempfile.TemporaryDirectory() as td:
            ob = Path(td) / "outbox"
            env = {
                "RP_INTAKE_SECRET": "test-intake-secret",
                "RUNPAPERS_OUTBOX_DIR": str(ob),
                "GITHUB_REPOSITORY": "runpapers/runpapers",
            }

            # Reject permanently deletes c_pii from D1
            del_out = io.StringIO()
            rc = intake.main(["reject", "c_pii", "--json"], env=env, requester=backend, out=del_out)
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(del_out.getvalue())["deleted"])
            self.assertNotIn("c_pii", backend.comments)

            # Problem report stages a `pack-problem` outbox draft (zero GitHub POSTs) and transitions to `issue_opened` once sent
            prob_res = intake.stage_problem_issue("p_1", screen_note="Confirmed checksum bug", env=env, requester=backend)
            self.assertTrue(prob_res["created"])
            draft = json.loads(Path(prob_res["draft_path"]).read_text())
            self.assertEqual(draft["action"], "create_issue")
            self.assertEqual(draft["category"], "website-problem-issue")
            self.assertEqual(draft["template_id"], "website-problem-issue")
            self.assertEqual(draft["intake_source"], {"target": "comment", "comment_id": "p_1", "id": "p_1", "doi": doi})
            self.assertEqual(draft["labels"], ["pack-problem"])
            self.assertEqual(draft["title"], f"Problem: {doi}")
            self.assertEqual(backend.comments["p_1"]["status"], "screened")
            self.assertEqual(intake.export_public(env=env, requester=backend)["approved_comments"], {})

            intake.mark_issue_opened(
                "https://github.com/runpapers/runpapers/issues/502",
                draft_id=prob_res["draft_id"],
                env=env,
                requester=backend,
            )
            self.assertEqual(backend.comments["p_1"]["status"], "issue_opened")

            # Confirm zero RP_INTAKE_SECRET in any GitHub workflow
            for wf_path in (REPO_ROOT / ".github" / "workflows").glob("*.yml"):
                self.assertNotIn("RP_INTAKE_SECRET", wf_path.read_text(), f"RP_INTAKE_SECRET must not appear in {wf_path.name}")

    def test_selftest_check_intake_endpoints_unauthenticated_offline(self):
        selftest = _load_selftest()

        def fake_open(req, timeout=30):
            url = req.full_url
            if url.endswith("/_rp/api/public-counts"):
                payload = {"turnstile_sitekey": "0x4AAA_live", "votes": {"10.1016/j.cell.2026.10.012": 4}, "approved_comments": {}}
                return _FakeHTTPResponse(json.dumps(payload).encode(), status=200)
            if url.endswith("/_rp/api/vote"):
                return _FakeHTTPResponse(b'{"ok": false, "error": "Verification is required."}', status=403)
            if url.endswith("/_rp/api/admin/queue"):
                return _FakeHTTPResponse(b'{"ok": false, "error": "Unauthorized."}', status=401)
            raise AssertionError(f"Unexpected selftest URL: {url}")

        with mock.patch.object(selftest.OPENER, "open", side_effect=fake_open), \
             contextlib.redirect_stdout(io.StringIO()):
            selftest.results.clear()
            selftest.check_intake_endpoints(site="https://runpapers.com")

        self.assertEqual(len(selftest.results), 8)
        self.assertTrue(all(ok for ok, _, _ in selftest.results), selftest.results)

    def test_rp_intake_cli_subcommands_pull_queue_screen_approve_reject_export(self):
        doi = "10.1016/j.cell.2026.10.012"
        new_req_doi = "10.1038/s41593-026-01111-4"
        backend = _FakeIntakeBackend(
            votes={doi: 9},
            requests=[
                {
                    "doi": new_req_doi,
                    "pmid": "39111114",
                    "title": "Basal ganglia circuit dynamics",
                    "status": "pending_issue",
                    "test_action": "",
                }
            ],
            comments=[
                {
                    "id": "c_good",
                    "doi": doi,
                    "kind": "comment",
                    "author_name": "Prof. Kim",
                    "body": "Reproduced Figure 2B cleanly on 4 donors.",
                    "status": "pending",
                    "test_action": "",
                    "created_date": "2026-11-25",
                },
                {
                    "id": "c_spam",
                    "doi": doi,
                    "kind": "comment",
                    "author_name": "Spammer",
                    "body": "Buy cheap reagents",
                    "status": "pending",
                    "test_action": "",
                    "created_date": "2026-11-25",
                },
            ],
            gh_pages=[[]],
        )

        with tempfile.TemporaryDirectory() as td:
            ob = Path(td) / "outbox"
            exp_file = Path(td) / "intake.json"
            env_patch = {
                "RP_INTAKE_SECRET": "test-intake-secret",
                "RUNPAPERS_OUTBOX_DIR": str(ob),
                "GITHUB_REPOSITORY": "runpapers/runpapers",
            }
            with mock.patch.dict(os.environ, env_patch, clear=False), \
                 mock.patch("runpapers.intake._default_requester", side_effect=backend):
                # 1. rp intake pull --json
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    cli.main(["intake", "pull", "--outbox", str(ob), "--json"])
                pull_res = json.loads(buf.getvalue())
                self.assertEqual(len(pull_res["staged_requests"]), 1)
                self.assertEqual(pull_res["staged_requests"][0]["doi"], new_req_doi)

                # 2. rp intake queue --json
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    cli.main(["intake", "queue", "--json"])
                q_res = json.loads(buf.getvalue())
                self.assertEqual(len(q_res["pending_comments"]), 2)

                # 3. rp intake reject c_spam --json
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    cli.main(["intake", "reject", "c_spam", "--json"])
                self.assertTrue(json.loads(buf.getvalue())["deleted"])

                # 4. rp intake screen c_good --note ... --json
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    cli.main(["intake", "screen", "c_good", "--note", "Clean replication note", "--json"])
                self.assertEqual(json.loads(buf.getvalue())["status"], "screened")

                # 5. rp intake approve c_good --json
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    cli.main(["intake", "approve", "c_good", "--json"])
                self.assertEqual(json.loads(buf.getvalue())["status"], "approved")

                # 6. rp intake export --out ... --json
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    cli.main(["intake", "export", "--out", str(exp_file), "--json"])
                exp_res = json.loads(buf.getvalue())
                self.assertEqual(exp_res["votes"], {doi: 9})
                self.assertEqual(len(exp_res["approved_comments"][doi]), 1)
                self.assertEqual(json.loads(exp_file.read_text()), exp_res)


if __name__ == "__main__":
    unittest.main()
