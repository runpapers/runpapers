"""Offline unit tests for Spec 004-T1: user-agent classification (24+ real strings & Worker parity),
CLI/usertest usage headers (X-RunPapers-Action, X-RunPapers-Internal, X-RunPapers-NoCount),
and deploy/cloudflare/selftest.py helpers."""
import contextlib
import datetime as dt
import hashlib
import http.client
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _tmp  # noqa: E402
_tmp.ensure_roomy_tmpdir()

from runpapers import cli, data, ids, ops, registry, release, requests_log, stats, usertest, verify, workspace  # noqa: E402

REAL_USER_AGENTS = [
    # User-triggered AI agents & RunPapers CLI (8)
    ("Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; Claude-User/1.0; +Claude-User@anthropic.com)", "agent"),
    ("Claude-User (claude-code/2.1; +https://support.anthropic.com/)", "agent"),
    ("Claude-Code/1.0.24 (+https://anthropic.com)", "agent"),
    ("Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko); compatible; ChatGPT-User/1.0; +https://openai.com/bot", "agent"),
    ("Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; Perplexity-User/1.0; +https://perplexity.ai/perplexity-user)", "agent"),
    ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36 Google-Agent", "agent"),
    ("Mozilla/5.0 (compatible; MistralAI-User/1.0; +https://docs.mistral.ai/robots)", "agent"),
    ("runpapers/0.2 (+https://runpapers.com)", "agent"),
    # Training & search crawlers (10)
    ("Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; GPTBot/1.2; +https://openai.com/gptbot)", "crawler"),
    ("Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; ClaudeBot/1.0; +claudebot@anthropic.com)", "crawler"),
    ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36; compatible; OAI-SearchBot/1.0; +https://openai.com/searchbot", "crawler"),
    ("Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; Claude-SearchBot/1.0; +searchbot@anthropic.com)", "crawler"),
    ("Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; PerplexityBot/1.0; +https://perplexity.ai/perplexitybot)", "crawler"),
    ("Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)", "crawler"),
    ("Mozilla/5.0 (compatible; Google-Extended)", "crawler"),
    ("Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; GoogleOther)", "crawler"),
    ("CCBot/2.0 (https://commoncrawl.org/faq/)", "crawler"),
    ("Mozilla/5.0 (Linux; Android 5.0) AppleWebKit/537.36 (KHTML, like Gecko) Mobile Safari/537.36 (compatible; Bytespider; https://zhanzhang.toutiao.com/)", "crawler"),
    ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_10_1) AppleWebKit/600.2.5 (KHTML, like Gecko) Version/8.0.2 Safari/600.2.5 (Amazonbot/0.1; +https://developer.amazon.com/support/amazonbot)", "crawler"),
    # Command-line & library HTTP clients (6)
    ("curl/8.5.0", "script"),
    ("Wget/1.21.4 (linux-gnu)", "script"),
    ("python-requests/2.32.3", "script"),
    ("python-httpx/0.27.2", "script"),
    ("Python-urllib/3.12", "script"),
    ("", "script"),
    # Interactive browsers (5)
    ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36", "person"),
    ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_6 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.6 Mobile/15E148 Safari/604.1", "person"),
    ("Mozilla/5.0 (Macintosh; Intel Mac OS X 14_5) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Safari/605.1.15", "person"),
    ("Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:132.0) Gecko/20100101 Firefox/132.0", "person"),
    ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0", "person"),
]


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


class UsageCounterAndHeadersTests(unittest.TestCase):
    def test_user_agent_classification_24_real_strings(self):
        self.assertGreaterEqual(len(REAL_USER_AGENTS), 24)
        for ua, expected in REAL_USER_AGENTS:
            with self.subTest(ua=ua):
                self.assertEqual(data.classify_ua(ua), expected)

        if shutil.which("node"):
            worker_url = (REPO_ROOT / "deploy" / "cloudflare" / "worker.js").as_uri()
            script = (
                f"import {{ kindOf }} from {json.dumps(worker_url)};"
                "const uas = JSON.parse(process.env.RP_TEST_UAS);"
                "console.log(JSON.stringify(uas.map((u) => kindOf(u))));"
            )
            env = {**os.environ, "RP_TEST_UAS": json.dumps([ua for ua, _ in REAL_USER_AGENTS])}
            proc = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, env=env, check=True)
            worker_kinds = json.loads(proc.stdout)
            self.assertEqual(worker_kinds, [expected for _, expected in REAL_USER_AGENTS])

    def test_request_headers_env_flags(self):
        h_clean = data.request_headers(env={})
        self.assertEqual(h_clean, {"User-Agent": data.UA})

        h_get = data.request_headers(action="get", env={"CI": "0", "RUNPAPERS_INTERNAL": "false", "DO_NOT_TRACK": "0"})
        self.assertEqual(h_get, {"User-Agent": data.UA, "X-RunPapers-Action": "get"})

        h_ci = data.request_headers(env={"CI": "true"})
        self.assertEqual(h_ci["X-RunPapers-Internal"], "1")
        self.assertNotIn("X-RunPapers-NoCount", h_ci)

        h_internal = data.request_headers(env={"RUNPAPERS_INTERNAL": "1"})
        self.assertEqual(h_internal["X-RunPapers-Internal"], "1")

        h_dnt = data.request_headers(action="get", extra={"Range": "bytes=10-"}, env={"DO_NOT_TRACK": "1"})
        self.assertEqual(h_dnt["X-RunPapers-Action"], "get")
        self.assertEqual(h_dnt["X-RunPapers-NoCount"], "1")
        self.assertEqual(h_dnt["Range"], "bytes=10-")
        self.assertNotIn("X-RunPapers-Internal", h_dnt)

    def test_workspace_get_sends_action_and_privacy_headers(self):
        doi = "10.1234/test.2026.01"
        slug = "10-1234-test-2026-01"
        pack_files = {
            "pack.toml": (
                'spec = "runpapers/0.2"\n'
                f'[paper]\ndoi = "{doi}"\npmid = "99999999"\ntitle = "Test Paper"\n'
                'first_author = "Ada"\nsenior_author = "Grace"\njournal = "Cell"\nyear = 2026\nlicense = "CC-BY-4.0"\n'
                '[pack]\nversion = "0.1.0"\nsummary = "Test"\nlicense = "CC-BY-4.0"\n'
            ).encode(),
            "targets.toml": b"",
            "SKILL.md": b"---\nname: runpapers-10-1234-test-2026-01\ndescription: test\n---\n# Skill\n",
        }
        listing = {
            "doi": doi,
            "version": "0.1.0",
            "pack_hash": "abc",
            "files": [
                {"path": rel, "sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw)}
                for rel, raw in pack_files.items()
            ],
        }
        routes = {
            "https://example.org/index.json": json.dumps({"papers": [{"doi": doi, "pmid": "99999999"}]}).encode(),
            f"https://example.org/papers/{slug}/pack.json": json.dumps(listing).encode(),
            **{f"https://example.org/papers/{slug}/pack/{rel}": raw for rel, raw in pack_files.items()},
        }
        seen = []

        def fake_urlopen(req, timeout=60):
            hdrs = {k.lower(): v for k, v in req.header_items()}
            seen.append((req.full_url, hdrs))
            return _FakeHTTPResponse(routes[req.full_url], status=200)

        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td) / "cache"
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                with mock.patch.dict(os.environ, {"RUNPAPERS_CACHE": str(cache_dir), "CI": "", "RUNPAPERS_INTERNAL": "", "DO_NOT_TRACK": ""}, clear=False):
                    ws_dir, _ = workspace.get("PMID:99999999", dest=Path(td) / "ws1", source="https://example.org", quiet=True)
                    self.assertTrue((ws_dir / ".runpapers.json").is_file())

                by_url = dict(seen)
                self.assertNotIn("x-runpapers-action", by_url["https://example.org/index.json"])
                self.assertEqual(by_url[f"https://example.org/papers/{slug}/pack.json"].get("x-runpapers-action"), "get")
                self.assertNotIn("x-runpapers-internal", by_url[f"https://example.org/papers/{slug}/pack.json"])
                self.assertNotIn("x-runpapers-nocount", by_url[f"https://example.org/papers/{slug}/pack.json"])
                self.assertNotIn("x-runpapers-action", by_url[f"https://example.org/papers/{slug}/pack/SKILL.md"])

                seen.clear()
                with mock.patch.dict(os.environ, {"RUNPAPERS_CACHE": str(cache_dir), "RUNPAPERS_INTERNAL": "1", "DO_NOT_TRACK": "1"}, clear=False):
                    workspace.get(doi, dest=Path(td) / "ws2", source="https://example.org", quiet=True)
                pack_hdrs = dict(seen)[f"https://example.org/papers/{slug}/pack.json"]
                self.assertEqual(pack_hdrs.get("x-runpapers-action"), "get")
                self.assertEqual(pack_hdrs.get("x-runpapers-internal"), "1")
                self.assertEqual(pack_hdrs.get("x-runpapers-nocount"), "1")

    def test_data_download_sends_internal_and_nocount_headers(self):
        seen = []

        def fake_urlopen(req, timeout=60):
            seen.append({k.lower(): v for k, v in req.header_items()})
            return _FakeHTTPResponse(b"hello", status=200)

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "sample.bin"
            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                with mock.patch.dict(os.environ, {"CI": "true", "DO_NOT_TRACK": "1"}, clear=False):
                    data._download("https://example.org/sample.bin", dest, 5, quiet=True)
            self.assertEqual(dest.read_bytes(), b"hello")
            self.assertFalse(data.verified(dest, {"size": 5}))
            self.assertEqual(seen[0].get("x-runpapers-internal"), "1")
            self.assertEqual(seen[0].get("x-runpapers-nocount"), "1")
            self.assertTrue(seen[0].get("user-agent", "").startswith("runpapers/"))

    def test_usertest_sets_runpapers_internal_in_child_env(self):
        lab_key = "LAB_" + "CUSTOM"
        env = usertest.agent_env({"PATH": "/usr/bin", lab_key: "strip-me", "RUNPAPERS_HOME": "/tmp/rp"})
        self.assertEqual(env.get("RUNPAPERS_INTERNAL"), "1")
        self.assertEqual(env.get("PATH"), "/usr/bin")
        self.assertNotIn(lab_key, env)
        self.assertNotIn("RUNPAPERS_HOME", env)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pdir = root / "papers" / "10.1234" / "ut.1"
            (pdir / "recipes").mkdir(parents=True)
            (pdir / "evals").mkdir(parents=True)
            (pdir / "pack.toml").write_text(
                'spec = "runpapers/0.2"\n'
                '[paper]\ndoi = "10.1234/ut.1"\ntitle = "UT"\nfirst_author = "A"\nsenior_author = "B"\n'
                'journal = "J"\nyear = 2026\nlicense = "CC-BY-4.0"\n'
                '[pack]\nversion = "0.1.0"\nsummary = "S"\nlicense = "CC-BY-4.0"\n'
                '[[recipes]]\nid = "fig1"\ntitle = "F1"\npanel = "Figure 1"\nscript = "recipes/fig1.py"\n'
                'data = []\nneeds = { memory_gb = 1, gpu = false, minutes = 1 }\n'
            )
            (pdir / "targets.toml").write_text("")
            (pdir / "SKILL.md").write_text("---\nname: runpapers-10-1234-ut-1\ndescription: d\n---\n")
            (pdir / "recipes" / "fig1.py").write_text("print('ok')\n")
            (pdir / "evals" / "questions.toml").write_text(
                '[[question]]\nid = "q1"\nask = "How many?"\nanswer = 4\nkind = "number"\nlevel = "reproduce"\nsource = "s"\n'
            )
            (root / "runpapers.toml").write_text('[site]\nbase_url = "https://example.org"\n')
            reg = registry.Registry(root)
            pk = reg.pack("10.1234/ut.1")

            captured_envs = []

            def fake_run(cmd, cwd=None, env=None, stdout=None, stderr=None, timeout=None, stdin=None):
                captured_envs.append(dict(env or {}))
                (Path(cwd) / "answers.json").write_text(json.dumps({"q1": 4}))
                out_dir = Path(cwd) / "out" / "fig1"
                out_dir.mkdir(parents=True)
                (out_dir / "result.json").write_text(json.dumps({"pass": True}))
                return subprocess.CompletedProcess(cmd, 0)

            fake_httpd = mock.MagicMock()
            fake_httpd.server_address = ("127.0.0.1", 54321)
            with mock.patch.dict(os.environ, {"RUNPAPERS_CACHE": str(root / "cache"), lab_key: "hidden"}, clear=False), \
                 mock.patch("runpapers.site.serve", return_value=fake_httpd), \
                 mock.patch("runpapers.site.build", return_value=(root / "site", 1)), \
                 mock.patch("shutil.which", return_value="/usr/bin/claude"), \
                 mock.patch("subprocess.run", side_effect=fake_run):
                recs = usertest.run(reg, pk, ["claude"], record=False, quiet=True, keep=False)

            self.assertEqual(len(recs), 1)
            self.assertTrue(recs[0]["pass"])
            self.assertEqual(captured_envs[0].get("RUNPAPERS_INTERNAL"), "1")
            self.assertNotIn(lab_key, captured_envs[0])

    def test_selftest_helpers_and_workflow_offline(self):
        selftest = _load_selftest()

        # 1. selftest.get sends X-RunPapers-Action: st-<hex> WITHOUT X-RunPapers-Internal even inside CI,
        #    while /cdn-cgi/trace probes carry no X-RunPapers-* headers at all.
        seen_requests = []

        def fake_open(req, timeout=30):
            seen_requests.append((req.full_url, {k.lower(): v for k, v in req.header_items()}))
            if req.full_url.endswith("/cdn-cgi/trace"):
                return _FakeHTTPResponse(
                    b"ip=203.0.113.5\ncolo=IAD\n",
                    status=200,
                    headers={"CF-Ray": "8899aabb-IAD"},
                )
            if req.full_url.startswith("https://www."):
                return _FakeHTTPResponse(b"", status=301, headers={"Location": "https://runpapers.com/", "CF-Ray": "abc"})
            status = 404 if "no-such-page" in req.full_url else 200
            return _FakeHTTPResponse(b"ok", status=status, headers={"CF-Ray": "8899aabb-IAD"})

        with mock.patch.object(selftest.OPENER, "open", side_effect=fake_open), \
             mock.patch.dict(os.environ, {"CI": "true", "DO_NOT_TRACK": "1"}, clear=False), \
             contextlib.redirect_stdout(io.StringIO()):
            selftest.results.clear()
            selftest.send_requests("st-deadbeef", sleep_seconds=0, site="https://runpapers.com", host="runpapers.com")

        self.assertTrue(all(ok for ok, _, _ in selftest.results), selftest.results)
        self.assertFalse(seen_requests[0][0].endswith("/cdn-cgi/trace"))
        self.assertTrue(seen_requests[1][0].endswith("/cdn-cgi/trace"))
        trace_reqs = [(url, hdrs) for url, hdrs in seen_requests if url.endswith("/cdn-cgi/trace")]
        visit_reqs = [
            (url, hdrs)
            for url, hdrs in seen_requests
            if not url.endswith("/cdn-cgi/trace") and not url.startswith("https://www.")
        ]
        www_reqs = [(url, hdrs) for url, hdrs in seen_requests if url.startswith("https://www.")]

        self.assertEqual(len(trace_reqs), len(selftest.CASES) * 2)
        for url, hdrs in trace_reqs:
            self.assertNotIn("x-runpapers-action", hdrs, url)
            self.assertNotIn("x-runpapers-internal", hdrs, url)
            self.assertNotIn("x-runpapers-nocount", hdrs, url)

        self.assertEqual(len(visit_reqs), len(selftest.CASES) * 2)
        for url, hdrs in visit_reqs:
            self.assertEqual(hdrs.get("x-runpapers-action"), "st-deadbeef", url)
            self.assertNotIn("x-runpapers-internal", hdrs, url)
            self.assertNotIn("x-runpapers-nocount", hdrs, url)

        self.assertEqual(len(www_reqs), 1)
        self.assertEqual(www_reqs[0][1].get("x-runpapers-action"), "st-deadbeef")
        self.assertNotIn("x-runpapers-internal", www_reqs[0][1])
        self.assertNotIn("x-runpapers-nocount", www_reqs[0][1])

        for kind, path, _, _ in selftest.CASES:
            self.assertEqual(selftest.SEEN_FROM[(kind, path)], [("203.0.113.5", "IAD"), ("203.0.113.5", "IAD")])
        self.assertEqual(selftest.visit_moved([("203.0.113.5", "IAD"), ("203.0.113.5", "IAD")]), "")
        moved_msg = selftest.visit_moved([("203.0.113.5", "IAD"), ("198.51.100.9", "ORD")])
        self.assertIn("the public IP changed", moved_msg)
        self.assertIn("IAD to ORD", moved_msg)
        self.assertNotIn("203.0.113.5", moved_msg)
        self.assertNotIn("198.51.100.9", moved_msg)

        # 2. cert_days parses peer certificate expiry and issuer deterministically
        fake_cert = {
            "notAfter": "Mar 15 23:59:59 2027 GMT",
            "issuer": ((("countryName", "US"),), (("organizationName", "Let's Encrypt"),), (("commonName", "E5"),)),
        }
        fake_tls = mock.MagicMock()
        fake_tls.__enter__.return_value = fake_tls
        fake_tls.getpeercert.return_value = fake_cert
        fake_ctx = mock.MagicMock()
        fake_ctx.wrap_socket.return_value = fake_tls
        fake_sock = mock.MagicMock()
        fake_sock.__enter__.return_value = fake_sock

        with mock.patch.object(selftest.socket, "create_connection", return_value=fake_sock), \
             mock.patch.object(selftest.ssl, "create_default_context", return_value=fake_ctx):
            days_ok, end_iso, issuer = selftest.cert_days(
                "185.199.108.153", "runpapers.com", now=dt.datetime(2027, 2, 20, tzinfo=dt.timezone.utc)
            )
            days_warn, _, _ = selftest.cert_days(
                "185.199.108.153", "runpapers.com", now=dt.datetime(2027, 3, 2, tzinfo=dt.timezone.utc)
            )
        self.assertEqual((days_ok, end_iso, issuer), (23, "2027-03-15", "Let's Encrypt"))
        self.assertGreater(days_ok, 14)
        self.assertEqual(days_warn, 13)
        self.assertLessEqual(days_warn, 14)

        # 3. read_back rejects malformed action strings and parses WAE JSON rows offline
        with self.assertRaises(ValueError):
            selftest.read_back("bad'; DROP TABLE", {})

        want = {("person", "html", "", "/"): 1}
        payload = json.dumps({"data": [{"kind": "person", "type": "html", "paper": "", "path": "/", "n": "1"}]})
        with mock.patch.object(selftest, "cf_api", return_value=(200, payload)), \
             contextlib.redirect_stdout(io.StringIO()):
            selftest.results.clear()
            rows = selftest.read_back("st-0123abcd", want, poll_seconds=0, settle_seconds=0, timeout_seconds=1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["kind"], "person")
        self.assertTrue(all(ok for ok, _, _ in selftest.results))

        # 4. clean() strips pasted whitespace and describe() never leaks credential text
        sample_tok = "tok_Abc_123"
        with mock.patch.dict(os.environ, {"CLOUDFLARE_API_TOKEN": f"  {sample_tok}\n"}, clear=False):
            self.assertEqual(selftest.clean("CLOUDFLARE_API_TOKEN"), sample_tok)
        desc_good = selftest.describe(sample_tok, r"[A-Za-z0-9_-]")
        desc_bad = selftest.describe('Bearer "secret"', r"[A-Za-z0-9_-]")
        self.assertIn("looks well-formed", desc_good)
        self.assertNotIn(sample_tok, desc_good)
        self.assertIn("unexpected character", desc_bad)
        self.assertNotIn("secret", desc_bad)

        # 5. usage-selftest workflow does not run on routine pushes to main
        wf = (REPO_ROOT / ".github" / "workflows" / "usage-selftest.yml").read_text()
        self.assertIn("workflow_dispatch:", wf)
        self.assertIn("ops/usage-selftest", wf)
        self.assertNotIn("branches: [main]", wf)


class StatsPipelineAndCertTests(unittest.TestCase):
    DOI_AVAIL = "10.9999/avail.stats.1"
    DOI_ZERO = "10.9999/zero.stats.2"
    DOI_INPROG = "10.9999/inprog.stats.3"
    DOI_REQ = "10.9999/req.stats.4"
    DOI_CLOSED = "10.9999/closed.stats.5"

    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in ("RUNPAPERS_HOME", "RUNPAPERS_CACHE", "RUNPAPERS_NO_CAP")}
        self.addCleanup(self._restore_env)
        self.tmp = Path(tempfile.mkdtemp(prefix="rp-stats-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = self.tmp / "reg"
        (self.root / "papers").mkdir(parents=True)
        (self.root / "collections").mkdir()
        (self.root / "runpapers.toml").write_text(
            'name = "RunPapers"\n[publish]\ngithub_repo = "runpapers/runpapers"\nhf_org = "RunPapers"\n'
        )
        shutil.copytree(REPO_ROOT / "vocab", self.root / "vocab")
        os.environ["RUNPAPERS_HOME"] = str(self.root)
        os.environ["RUNPAPERS_CACHE"] = str(self.tmp / "cache")
        os.environ["RUNPAPERS_NO_CAP"] = "1"
        self.reg = registry.Registry(self.root)

    def _restore_env(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        self._restore_env()

    def _scaffold_pack(self, doi, *, title="Stats test paper", publish_at=None, zenodo_id="9999999"):
        d = self.reg.pack_dir(doi)
        (d / "recipes").mkdir(parents=True, exist_ok=True)
        (d / "evals").mkdir(exist_ok=True)
        csv_bytes = b"donor,n\nd1,10\n"
        (d / "pack.toml").write_text(
            f'spec = "runpapers/0.2"\n'
            f'[paper]\ndoi = "{doi}"\npmid = "12345678"\ntitle = {json.dumps(title)}\n'
            f'first_author = "Ada"\nsenior_author = "Grace"\njournal = "Cell"\nyear = 2026\nlicense = "CC-BY-4.0"\n'
            f'[pack]\nversion = "0.1.0"\nsummary = "Summary"\nlicense = "CC-BY-4.0"\n'
            f'maintainers = [{{ name = "RunPapers" }}]\n'
            f'[[data]]\nid = "counts"\nurl = "https://example.org/counts.csv"\nsize = {len(csv_bytes)}\n'
            f'md5 = "{hashlib.md5(csv_bytes).hexdigest()}"\nsource = "Archive"\nlicense = "CC0"\n'
            f'[[recipes]]\nid = "fig1"\ntitle = "Panel 1"\npanel = "Figure 1"\nscript = "recipes/fig1.py"\n'
            f'data = ["counts"]\nneeds = {{ memory_gb = 2, gpu = false, minutes = 1 }}\n'
        )
        (d / "targets.toml").write_text(
            '[[target]]\nrecipe = "fig1"\nmetric = "m"\nexpected = 1\ntolerance = { exact = true }\nsource = "Fig 1"\n'
        )
        (d / "SKILL.md").write_text(
            f"---\nname: {ids.skill_name(doi)}\ndescription: d\n---\n"
            "# Skill\n## What this paper did and found\nx\n## Data\nx\n## Recipes\nx\n## Guardrails\nx\n## Answering new questions\nx\n"
        )
        (d / "recipes" / "fig1.py").write_text(
            'import json, os\nfrom pathlib import Path\n'
            'out = Path(os.environ["RP_OUT_DIR"])\n'
            '(out / "metrics.json").write_text(json.dumps({"m": 1}))\n'
        )
        (d / "evals" / "questions.toml").write_text(
            "".join(
                f'[[question]]\nid = "q{i}"\nask = "Q{i}?"\nanswer = {i}\ntolerance = {{ exact = true }}\nsource = "s"\n'
                for i in range(1, 4)
            )
        )
        pk = self.reg.pack(doi)
        h = pk.content_hash()
        # Give pre-release packs internal verification badges ("checked") so we also prove internal stages never leak publicly.
        registry.write_json(d / "verify" / "l1.json", {"pack_hash": h, "pass": True, "at": "2026-11-24T00:00:00Z", "recipes": {"fig1": {"pass": True}}})
        registry.write_json(d / "verify" / "review.json", {"pack_hash": h, "verdict": "pass", "by": "reviewer", "at": "2026-11-24T00:05:00Z"})
        if publish_at:
            registry.write_json(d / "verify" / "signoff.json", {"pack_hash": h, "decision": "approve", "by": "RunPapers", "at": publish_at})
            registry.write_json(d / "verify" / "usertest.json", {
                "runs": [
                    {"agent": "claude", "family": "anthropic", "pass": True, "pack_hash": h, "at": publish_at},
                    {"agent": "agy", "family": "google", "pass": True, "pack_hash": h, "at": publish_at},
                ]
            })
            registry.write_json(d / "verify" / "release.json", {
                "pack_hash": h,
                "releases": [{
                    "version": "0.1.0",
                    "pack_hash": h,
                    "built": publish_at,
                    "zip": f"runpapers-{pk.slug}-v0.1.0.zip",
                    "published": {
                        "zenodo": {
                            "at": publish_at,
                            "doi": f"10.5281/zenodo.{zenodo_id}",
                            "url": f"https://zenodo.org/records/{zenodo_id}",
                        },
                        "huggingface": {
                            "at": publish_at,
                            "repo": f"RunPapers/{pk.slug}",
                            "url": f"https://huggingface.co/datasets/RunPapers/{pk.slug}",
                        },
                        "github": {
                            "at": publish_at,
                            "tag": f"pack/{pk.slug}/v0.1.0",
                            "url": f"https://github.com/runpapers/runpapers/releases/tag/pack/{pk.slug}/v0.1.0",
                        },
                    },
                }],
            })
        return pk

    # AC 1: rp stats pull writes stats.json and one daily snapshot, and a second run on the same day replaces nothing.
    def test_stats_pull_writes_snapshot_and_is_idempotent_on_same_day(self):
        pk_avail = self._scaffold_pack(self.DOI_AVAIL, title="Available stats pack", publish_at="2026-11-24T12:00:00Z", zenodo_id="11111")
        pk_zero = self._scaffold_pack(self.DOI_ZERO, title="Unvisited available pack", publish_at="2026-11-25T12:00:00Z", zenodo_id="22222")
        self._scaffold_pack(self.DOI_INPROG, title="In-progress pack", publish_at=None)
        registry.write_json(self.root / "requests" / "github.json", {
            "repo": "runpapers/runpapers",
            "synced": "2026-11-26T00:00:00Z",
            "issues": [
                {"number": 1, "url": "https://github.com/runpapers/runpapers/issues/1", "doi": self.DOI_REQ, "state": "open", "votes": 6, "opened": "2026-11-20T00:00:00Z"},
                {"number": 2, "url": "https://github.com/runpapers/runpapers/issues/2", "doi": self.DOI_CLOSED, "state": "closed", "state_reason": "not_planned", "votes": 2, "opened": "2026-11-21T00:00:00Z", "reason": "controlled-access human cohort"},
            ],
        })

        cf_env = {"CLOUDFLARE_API_TOKEN": "cf_tok_test", "CLOUDFLARE_ACCOUNT_ID": "a" * 32}

        def make_http(people_n, zenodo_n):
            def fake_http(url, *, method="GET", headers=None, body=None, timeout=60):
                if "analytics_engine/sql" in url:
                    self.assertEqual(method, "POST")
                    self.assertIn("AND blob4 NOT LIKE 'st-%'", body)
                    return 200, json.dumps({
                        "data": [
                            {"kind": "person", "type": "html", "paper": pk_avail.slug, "action": "", "n": str(people_n)},
                            {"kind": "agent", "type": "agent", "paper": pk_avail.slug, "action": "", "n": "14"},
                            {"kind": "script", "type": "md", "paper": pk_avail.slug, "action": "", "n": "5"},
                            {"kind": "script", "type": "pack", "paper": pk_avail.slug, "action": "get", "n": "7"},
                            {"kind": "crawler", "type": "md", "paper": pk_avail.slug, "action": "", "n": "11"},
                        ]
                    })
                if url == "https://zenodo.org/api/records/11111":
                    return 200, json.dumps({"stats": {"unique_downloads": zenodo_n}})
                if url == "https://zenodo.org/api/records/22222":
                    return 200, json.dumps({"stats": {"unique_downloads": 0}})
                if f"datasets/RunPapers/{pk_avail.slug}" in url:
                    return 200, json.dumps({"downloadsAllTime": 5})
                if f"datasets/RunPapers/{pk_zero.slug}" in url:
                    return 200, json.dumps({"downloadsAllTime": 0})
                if "api.github.com/repos/runpapers/runpapers/releases" in url:
                    return 200, json.dumps([
                        {
                            "tag_name": f"pack/{pk_avail.slug}/v0.1.0",
                            "draft": False,
                            "assets": [{"name": f"runpapers-{pk_avail.slug}-v0.1.0.zip", "download_count": 3}],
                        }
                    ])
                raise AssertionError(f"unexpected URL {url}")
            return fake_http

        # Run 1 via CLI (`rp stats pull --date 2026-11-26 --json`)
        buf1 = io.StringIO()
        with mock.patch.dict(os.environ, cf_env, clear=False), \
             mock.patch("runpapers.stats.default_http", side_effect=make_http(42, 12)), \
             contextlib.redirect_stdout(buf1):
            cli.main(["stats", "pull", "--date", "2026-11-26", "--json"])
        res1 = json.loads(buf1.getvalue())
        self.assertTrue(res1["daily_written"])

        daily_path = self.root / "stats" / "daily" / "2026-11-26.json"
        events_path = self.root / "stats" / "events.jsonl"
        stats_path = self.root / "build" / "stats.json"
        for p in (daily_path, events_path, stats_path):
            self.assertTrue(p.is_file(), p)

        snap1_bytes = daily_path.read_bytes()
        events1_bytes = events_path.read_bytes()
        stats1_bytes = stats_path.read_bytes()

        public1 = json.loads(stats1_bytes)
        p_avail = public1["papers"][self.DOI_AVAIL]
        self.assertEqual(p_avail["status"], "Available")
        self.assertEqual(p_avail["people_views"], 42)
        self.assertEqual(p_avail["human_views"], 42)
        self.assertEqual(p_avail["agent_views"], 19)  # 14 agent + 5 script md
        self.assertEqual(p_avail["downloads"], 27)    # 7 rp_get + 12 zenodo + 5 hf + 3 github
        self.assertEqual(p_avail["downloads_breakdown"], {"rp_get": 7, "zenodo": 12, "huggingface": 5, "github": 3})

        # Zero-visit paper shows exact 0s, and all four public statuses map without exposing internal stages.
        p_zero = public1["papers"][self.DOI_ZERO]
        self.assertEqual((p_zero["people_views"], p_zero["agent_views"], p_zero["downloads"]), (0, 0, 0))
        self.assertEqual(public1["papers"][self.DOI_INPROG]["status"], "In progress")
        self.assertEqual(public1["papers"][self.DOI_REQ]["status"], "Requested")
        self.assertEqual(public1["papers"][self.DOI_REQ]["votes"], 6)
        self.assertEqual(public1["papers"][self.DOI_CLOSED]["status"], "Not possible")
        for raw_txt in (snap1_bytes.decode(), events1_bytes.decode(), stats1_bytes.decode()):
            for internal_stage in ("agent-tested", "reproduces", "checked"):
                self.assertNotIn(internal_stage, raw_txt)

        # Run 2 on the SAME date with mutated API values (9999 views, 888 downloads) replaces NOTHING already written.
        res2 = stats.pull(self.reg, date_str="2026-11-26", env=cf_env, http_fn=make_http(9999, 888))
        self.assertFalse(res2["daily_written"])
        self.assertEqual(res2["events_appended"], 0)
        self.assertEqual(daily_path.read_bytes(), snap1_bytes)
        self.assertEqual(events_path.read_bytes(), events1_bytes)
        self.assertEqual(stats_path.read_bytes(), stats1_bytes)

    # AC 2: Moving a test paper from Requested to In progress to Available appends exact two lines to events.jsonl.
    def test_status_transitions_append_exact_events(self):
        doi = "10.9999/journey.2026"
        issue_url = "https://github.com/runpapers/runpapers/issues/42"
        registry.write_json(self.root / "requests" / "github.json", {
            "repo": "runpapers/runpapers",
            "synced": "2026-11-24T00:00:00Z",
            "issues": [{"number": 42, "url": issue_url, "doi": doi, "state": "open", "votes": 9, "opened": "2026-11-24T00:00:00Z"}],
        })
        noop_http = lambda url, **kw: (200, "[]" if "releases" in url else "{}")

        # Initial observation as Requested on 2026-11-24.
        stats.pull(self.reg, date_str="2026-11-24", env={}, http_fn=noop_http)
        events_path = self.root / "stats" / "events.jsonl"
        initial_lines = events_path.read_text().splitlines()
        self.assertEqual(len(initial_lines), 1)
        ev0 = json.loads(initial_lines[0])
        self.assertEqual((ev0["from"], ev0["to"]), (None, "Requested"))

        # Transition 1 (2026-11-25): Requested -> In progress (pack created in registry, not yet released).
        self._scaffold_pack(doi, title="Journey test paper", publish_at=None)
        stats.pull(self.reg, date_str="2026-11-25", env={}, http_fn=noop_http)

        # Transition 2 (2026-11-26): In progress -> Available (pack released as v0.1.0).
        self._scaffold_pack(doi, title="Journey test paper", publish_at="2026-11-26T10:00:00Z", zenodo_id="55555")
        stats.pull(self.reg, date_str="2026-11-26", env={}, http_fn=noop_http)
        # Re-run on 2026-11-26 must append nothing.
        stats.pull(self.reg, date_str="2026-11-26", env={}, http_fn=noop_http)

        all_lines = events_path.read_text().splitlines()
        self.assertEqual(all_lines[:1], initial_lines)  # Initial line never rewritten
        appended = [json.loads(line) for line in all_lines[1:]]
        self.assertEqual(len(appended), 2)
        self.assertEqual(
            [(e["date"], e["doi"], e["from"], e["to"]) for e in appended],
            [
                ("2026-11-25", doi, "Requested", "In progress"),
                ("2026-11-26", doi, "In progress", "Available"),
            ],
        )
        self.assertTrue(all(bool(e["reason"]) for e in appended))
        self.assertEqual(appended[1]["reason"], "released v0.1.0")
        self.assertEqual(appended[0]["issue"], issue_url)

    # Self-test `st-*` rows are excluded in both WAE SQL and Python row classification, and UTC bounds use toDateTime().
    def test_selftest_st_rows_excluded(self):
        sql = stats.build_wae_sql("2026-11-26")
        self.assertIn("AND blob4 NOT LIKE 'st-%'", sql)
        self.assertIn("WHERE timestamp >= toDateTime('2026-11-26 00:00:00')", sql)
        self.assertIn("AND timestamp < toDateTime('2026-11-27 00:00:00')", sql)
        self.assertNotIn("timestamp >= '2026-11-26 00:00:00'", sql)
        with self.assertRaises(ValueError):
            stats.build_wae_sql("2026-11-26' OR 1=1--")

        pk = self._scaffold_pack(self.DOI_AVAIL, publish_at="2026-11-25T00:00:00Z")
        rows = [
            {"kind": "person", "type": "html", "paper": pk.slug, "action": "st-deadbeef", "n": "50"},
            {"kind": "agent", "type": "agent", "paper": pk.slug, "action": "st-0123abcd", "n": "40"},
            {"kind": "script", "type": "pack", "paper": pk.slug, "action": "st-9999", "n": "30"},
            {"kind": "crawler", "type": "md", "paper": pk.slug, "action": "ST-UPPER", "n": "20"},
            {"kind": "person", "type": "html", "paper": pk.slug, "action": "", "n": "3"},
            {"kind": "agent", "type": "agent", "paper": pk.slug, "action": "", "n": "2"},
            {"kind": "script", "type": "pack", "paper": pk.slug, "action": "get", "n": "1"},
        ]
        classified = stats.classify_wae_rows(rows, {pk.slug: pk.doi})
        self.assertEqual(
            classified[pk.doi],
            {"people_views": 3, "agent_views": 2, "rp_get": 1, "crawlers": 0},
        )

    # 10x daily spike is held out of public totals and surfaced in held_spikes; crawlers stay out of stats.json.
    def test_10x_spike_held_out_and_crawlers_hidden(self):
        pk = self._scaffold_pack(self.DOI_AVAIL, publish_at="2026-11-20T00:00:00Z", zenodo_id="77777")
        cf_env = {"CLOUDFLARE_API_TOKEN": "cf_tok", "CLOUDFLARE_ACCOUNT_ID": "b" * 32}

        def run_day(day_str, pv, av, rg, cr):
            def fake_http(url, *, method="GET", headers=None, body=None, timeout=60):
                if "analytics_engine/sql" in url:
                    return 200, json.dumps({"data": [
                        {"kind": "person", "type": "html", "paper": pk.slug, "action": "", "n": str(pv)},
                        {"kind": "agent", "type": "agent", "paper": pk.slug, "action": "", "n": str(av)},
                        {"kind": "script", "type": "pack", "paper": pk.slug, "action": "get", "n": str(rg)},
                        {"kind": "crawler", "type": "html", "paper": pk.slug, "action": "", "n": str(cr)},
                    ]})
                if "zenodo.org" in url:
                    return 200, json.dumps({"stats": {"unique_downloads": 10}})
                if "huggingface.co" in url:
                    return 200, json.dumps({"downloadsAllTime": 4})
                return 200, "[]"
            return stats.pull(self.reg, date_str=day_str, env=cf_env, http_fn=fake_http)

        # 4 normal days establish trailing baseline B = max(20, 25) = 25 (10x threshold = 250).
        for d in ("2026-11-21", "2026-11-22", "2026-11-23", "2026-11-24"):
            r = run_day(d, pv=25, av=8, rg=2, cr=30)
            self.assertEqual(r["held_spikes"], [])

        # Day 5 has a 400-view bot spike (> 250) plus 95 crawler hits.
        r_spike = run_day("2026-11-25", pv=400, av=8, rg=2, cr=95)
        self.assertEqual(len(r_spike["held_spikes"]), 1)
        self.assertEqual(r_spike["held_spikes"][0]["date"], "2026-11-25")
        self.assertEqual(r_spike["held_spikes"][0]["doi"], self.DOI_AVAIL)

        # Internal daily snapshot keeps crawlers=95 and held=True.
        daily_spike = json.loads((self.root / "stats" / "daily" / "2026-11-25.json").read_text())
        self.assertTrue(daily_spike["papers"][self.DOI_AVAIL]["held"])
        self.assertEqual(daily_spike["papers"][self.DOI_AVAIL]["crawlers"], 95)

        # Public stats.json excludes the held day's WAE counts (4 * 25 = 100, NOT 500) and hides crawlers completely.
        pub_raw = (self.root / "build" / "stats.json").read_text()
        self.assertNotIn("crawler", pub_raw.lower())
        pub = json.loads(pub_raw)
        p = pub["papers"][self.DOI_AVAIL]
        self.assertEqual(p["people_views"], 100)
        self.assertEqual(p["agent_views"], 32)
        self.assertEqual(p["downloads_breakdown"]["rp_get"], 8)
        self.assertEqual(p["downloads"], 8 + 10 + 4)

    # AC 5: "New" is True on days 0..7 after first release and False on day 8+.
    def test_new_flag_7_days_and_not_day_8(self):
        self._scaffold_pack(self.DOI_AVAIL, publish_at="2026-11-10T09:00:00Z", zenodo_id="33333")
        noop_http = lambda url, **kw: (200, "[]" if "releases" in url else "{}")
        stats.pull(self.reg, date_str="2026-11-10", env={}, http_fn=noop_http)

        for offset in range(0, 8):
            day_str = (dt.date(2026, 11, 10) + dt.timedelta(days=offset)).isoformat()
            compiled = stats.compile_public_stats(self.reg, self.root / "stats", day_str)
            self.assertTrue(compiled["papers"][self.DOI_AVAIL]["is_new"], f"expected is_new=True on day {offset} ({day_str})")

        for offset in (8, 9, 30):
            day_str = (dt.date(2026, 11, 10) + dt.timedelta(days=offset)).isoformat()
            compiled = stats.compile_public_stats(self.reg, self.root / "stats", day_str)
            self.assertFalse(compiled["papers"][self.DOI_AVAIL]["is_new"], f"expected is_new=False on day {offset} ({day_str})")

    def test_multi_version_stats_sums_github_tags_reads_latest_zenodo_once_and_logs_version_event(self):
        pk = self._scaffold_pack(self.DOI_AVAIL, publish_at="2026-11-10T09:00:00Z", zenodo_id="10101")
        noop_http = lambda url, **kw: (200, "[]" if "releases" in url else "{}")
        stats.pull(self.reg, date_str="2026-11-10", env={}, http_fn=noop_http)

        # Publish v0.1.1 ten days later (2026-11-20) under a new Zenodo version record (10102) sharing concept_doi 10100.
        d = self.reg.pack_dir(self.DOI_AVAIL)
        (d / "pack.toml").write_text((d / "pack.toml").read_text().replace('version = "0.1.0"', 'version = "0.1.1"'))
        (d / "CHANGELOG.md").write_text("# Changelog\n\n## 0.1.1 (2026-11-20)\n- Clarified donor count note.\n")
        pk_v011 = self.reg.pack(self.DOI_AVAIL)
        h_v011 = pk_v011.content_hash()
        rel_rec = json.loads((d / "verify" / "release.json").read_text())
        rel_rec["pack_hash"] = h_v011
        rel_rec["releases"].append({
            "version": "0.1.1",
            "pack_hash": h_v011,
            "built": "2026-11-20T10:00:00Z",
            "zip": f"runpapers-{pk_v011.slug}-v0.1.1.zip",
            "published": {
                "zenodo": {
                    "at": "2026-11-20T10:00:00Z",
                    "deposition_id": 10102,
                    "doi": "10.5281/zenodo.10102",
                    "concept_doi": "10.5281/zenodo.10100",
                    "url": "https://zenodo.org/records/10102",
                },
                "huggingface": {
                    "at": "2026-11-20T10:01:00Z",
                    "repo": f"RunPapers/{pk_v011.slug}",
                    "tag": "v0.1.1",
                    "url": f"https://huggingface.co/datasets/RunPapers/{pk_v011.slug}",
                },
                "github": {
                    "at": "2026-11-20T10:02:00Z",
                    "tag": f"pack/{pk_v011.slug}/v0.1.1",
                    "url": f"https://github.com/runpapers/runpapers/releases/tag/pack/{pk_v011.slug}/v0.1.1",
                },
            },
        })
        registry.write_json(d / "verify" / "release.json", rel_rec)

        queried_zenodo = []

        def fake_multi_http(url, *, method="GET", headers=None, body=None, timeout=60):
            if "zenodo.org/api/records/" in url:
                queried_zenodo.append(url)
                if url.endswith("/10102"):
                    return 200, json.dumps({"stats": {"unique_downloads": 29}})
                raise AssertionError(f"should never query older Zenodo version record: {url}")
            if "api.github.com/repos/runpapers/runpapers/releases" in url:
                return 200, json.dumps([
                    {
                        "tag_name": f"pack/{pk_v011.slug}/v0.1.0",
                        "draft": False,
                        "assets": [{"name": f"runpapers-{pk_v011.slug}-v0.1.0.zip", "download_count": 11}],
                    },
                    {
                        "tag_name": f"pack/{pk_v011.slug}/v0.1.1",
                        "draft": False,
                        "assets": [{"name": f"runpapers-{pk_v011.slug}-v0.1.1.zip", "download_count": 6}],
                    },
                ])
            if f"datasets/RunPapers/{pk_v011.slug}" in url:
                return 200, json.dumps({"downloadsAllTime": 8})
            return 200, "{}"

        res_v011 = stats.pull(self.reg, date_str="2026-11-20", env={}, http_fn=fake_multi_http)
        self.assertEqual(queried_zenodo, ["https://zenodo.org/api/records/10102"])
        self.assertEqual(res_v011["events_appended"], 1)

        # Idempotent re-run appends zero duplicate version events.
        res_v011_again = stats.pull(self.reg, date_str="2026-11-20", env={}, http_fn=fake_multi_http)
        self.assertEqual(res_v011_again["events_appended"], 0)

        evs = stats.read_events(self.root / "stats" / "events.jsonl")
        self.assertEqual(len(evs), 2)
        self.assertEqual(evs[1]["from"], "Available")
        self.assertEqual(evs[1]["to"], "Available")
        self.assertEqual(evs[1]["version"], "0.1.1")
        self.assertEqual(evs[1]["previous_version"], "0.1.0")
        self.assertEqual(evs[1]["reason"], "released v0.1.1")

        pub = json.loads((self.root / "build" / "stats.json").read_text())["papers"][self.DOI_AVAIL]
        self.assertEqual(pub["first_released"], "2026-11-10")
        self.assertFalse(pub["is_new"])
        self.assertEqual(pub["downloads_breakdown"]["zenodo"], 29)
        self.assertEqual(pub["downloads_breakdown"]["github"], 17)
        self.assertEqual(pub["downloads_breakdown"]["huggingface"], 8)

    # AC 7: rp ops cert-check validates both Cloudflare edge and GitHub Pages origin TLS and warns at <= 14 days.
    def test_ops_cert_check_warns_at_14_days(self):
        ref_now = dt.datetime(2027, 2, 1, 12, 0, 0, tzinfo=dt.timezone.utc)

        def make_cert(not_after_str, org):
            return {
                "notAfter": not_after_str,
                "issuer": ((("organizationName", org),),),
            }

        # 1. Both edge (60d) and GitHub Pages origin (22d > 14d) healthy -> ok=True, exit 0, no fallback note.
        healthy_certs = {
            ("runpapers.com", "runpapers.com"): make_cert("Apr 02 23:59:59 2027 GMT", "Google Trust Services"),
            ("185.199.108.153", "runpapers.com"): make_cert("Feb 23 23:59:59 2027 GMT", "Let's Encrypt"),
        }
        ok_res = ops.cert_check(now_dt=ref_now, inspect_fn=lambda host, sni: healthy_certs[(host, sni)])
        self.assertTrue(ok_res["ok"])
        self.assertIsNone(ok_res["fallback"])
        self.assertEqual([c["days_left"] for c in ok_res["checks"]], [60, 22])

        buf_ok = io.StringIO()
        with mock.patch("runpapers.ops._fetch_peer_cert", side_effect=lambda h, s, timeout=20: healthy_certs[(h, s)]), \
             mock.patch("runpapers.ops._now_utc", return_value=ref_now), \
             contextlib.redirect_stdout(buf_ok):
            with self.assertRaises(SystemExit) as ctx_ok:
                cli.main(["ops", "cert-check", "--json"])
        self.assertEqual(ctx_ok.exception.code, 0)
        self.assertTrue(json.loads(buf_ok.getvalue())["ok"])

        # 2. Exactly 14 days remaining on GitHub Pages origin -> warns (ok=False, exit 1) with grey-cloud fallback note.
        expiring_certs = {
            ("runpapers.com", "runpapers.com"): make_cert("Apr 02 23:59:59 2027 GMT", "Google Trust Services"),
            ("185.199.108.153", "runpapers.com"): make_cert("Feb 15 12:00:00 2027 GMT", "Let's Encrypt"),
        }
        warn_res = ops.cert_check(now_dt=ref_now, inspect_fn=lambda host, sni: expiring_certs[(host, sni)])
        self.assertFalse(warn_res["ok"])
        by_target = {c["target"]: c for c in warn_res["checks"]}
        self.assertTrue(by_target["edge"]["ok"])
        self.assertFalse(by_target["origin"]["ok"])
        self.assertTrue(by_target["origin"]["warning"])
        self.assertEqual(by_target["origin"]["days_left"], 14)
        self.assertIn("DNS only", warn_res["fallback"])

        buf_warn = io.StringIO()
        with mock.patch("runpapers.ops._fetch_peer_cert", side_effect=lambda h, s, timeout=20: expiring_certs[(h, s)]), \
             mock.patch("runpapers.ops._now_utc", return_value=ref_now), \
             contextlib.redirect_stdout(buf_warn):
            with self.assertRaises(SystemExit) as ctx_warn:
                cli.main(["ops", "cert-check"])
        self.assertEqual(ctx_warn.exception.code, 1)
        self.assertIn("WARN GitHub Pages origin", buf_warn.getvalue())
        self.assertIn("DNS only", buf_warn.getvalue())

    def test_wae_failure_degrades_cleanly_preserving_archive_downloads_and_redacting_secrets(self):
        pk = self._scaffold_pack(self.DOI_AVAIL, publish_at="2026-11-30T12:00:00Z", zenodo_id="24697861")
        cf_tok = "cf_tok_secret_" + ("k9q2" * 6) + "ab"   # 40 chars
        cf_acct = "a1b2c3d4e5f60718" * 2                   # 32 chars
        cf_env = {
            "CLOUDFLARE_API_TOKEN": cf_tok,
            "CLOUDFLARE_ACCOUNT_ID": cf_acct,
            "RP_GITHUB_ANNOTATE": "1",
        }

        def make_archive_http(wae_handler, *, gh_handler=None):
            def fake_http(url, *, method="GET", headers=None, body=None, timeout=60):
                for h_val in (headers or {}).values():
                    str(h_val).encode("latin-1")
                if "analytics_engine/sql" in url:
                    return wae_handler(url, body)
                if url == "https://zenodo.org/api/records/24697861":
                    return 200, json.dumps({"stats": {"unique_downloads": 7}})
                if f"datasets/RunPapers/{pk.slug}" in url:
                    return 200, json.dumps({"downloadsAllTime": 39})
                if "api.github.com/repos/runpapers/runpapers/releases" in url:
                    if gh_handler is not None:
                        return gh_handler(url)
                    return 200, json.dumps([
                        {
                            "tag_name": f"pack/{pk.slug}/v0.1.0",
                            "draft": False,
                            "assets": [{"name": f"runpapers-{pk.slug}-v0.1.0.zip", "download_count": 50}],
                        }
                    ])
                raise AssertionError(f"unexpected URL {url}")
            return fake_http

        # 1. HTTP 422 JSON where cf_tok straddles the 240-char truncation boundary (offset 225) degrades cleanly,
        #    preserves 96 archive downloads, logs warning + GitHub annotation to stderr, and leaks zero token prefixes.
        msg_straddle_240 = ("x" * 218) + cf_tok + " 100% on " + cf_acct
        self.assertGreater(len("[7003] ") + 218 + len(cf_tok), 240)
        http_422 = make_archive_http(
            lambda url, body: (
                422,
                json.dumps({"success": False, "errors": [{"code": 7003, "message": msg_straddle_240}]}),
            )
        )
        out_buf = io.StringIO()
        err_buf = io.StringIO()
        with mock.patch.dict(os.environ, cf_env, clear=False), \
             mock.patch("runpapers.stats.default_http", side_effect=http_422), \
             contextlib.redirect_stdout(out_buf), \
             contextlib.redirect_stderr(err_buf):
            cli.main(["stats", "pull", "--date", "2026-12-01", "--json"])

        res_422 = json.loads(out_buf.getvalue())
        stderr_txt = err_buf.getvalue()
        self.assertTrue(res_422["daily_written"])
        self.assertIs(res_422["wae_ok"], False)
        self.assertEqual(res_422["events_appended"], 1)
        self.assertEqual(len(res_422["warnings"]), 1)
        self.assertIn("HTTP 422", res_422["warnings"][0])
        self.assertIn("warning: Cloudflare Analytics Engine query failed for 2026-12-01 (HTTP 422)", stderr_txt)
        self.assertIn("::warning title=RunPapers usage stats::", stderr_txt)
        for leak in (cf_tok, cf_tok[:8], cf_acct, cf_acct[:8]):
            self.assertNotIn(leak, out_buf.getvalue())
            self.assertNotIn(leak, stderr_txt)

        snap_422 = json.loads((self.root / "stats" / "daily" / "2026-12-01.json").read_text())
        self.assertIs(snap_422.get("wae_degraded"), True)
        pub_422 = json.loads((self.root / "build" / "stats.json").read_text())["papers"][self.DOI_AVAIL]
        self.assertEqual(pub_422["status"], "Available")
        self.assertEqual(pub_422["people_views"], 0)
        self.assertEqual(pub_422["agent_views"], 0)
        self.assertEqual(pub_422["downloads"], 96)
        self.assertEqual(
            pub_422["downloads_breakdown"],
            {"rp_get": 0, "zenodo": 7, "huggingface": 39, "github": 50},
        )

        # 2. Invalid JSON body with cf_tok straddling the 160-char cut (offset 145) redacts before slicing.
        html_straddle_160 = "<html>" + ("y" * 139) + cf_tok + "</html>"
        res_bad_json = stats.pull(
            self.reg,
            date_str="2026-12-02",
            env=cf_env,
            http_fn=make_archive_http(lambda url, body: (200, html_straddle_160)),
        )
        self.assertIs(res_bad_json["wae_ok"], False)
        self.assertIn("invalid JSON", res_bad_json["warnings"][0])
        self.assertNotIn(cf_tok[:8], res_bad_json["warnings"][0])

        # 3. http.client.IncompleteRead and non-ASCII credential UnicodeEncodeError are caught and redacted cleanly.
        def raise_incomplete(url, body=None):
            raise http.client.IncompleteRead(b"partial", 100)

        res_http_exc = stats.pull(
            self.reg,
            date_str="2026-12-03",
            env=cf_env,
            http_fn=make_archive_http(raise_incomplete, gh_handler=lambda u: raise_incomplete(u)),
        )
        self.assertIs(res_http_exc["wae_ok"], False)
        self.assertTrue(any("IncompleteRead" in w for w in res_http_exc["warnings"]))
        self.assertTrue(any("GitHub releases error" in w for w in res_http_exc["warnings"]))

        smart_tok = "\u201ccf_unicode_secret_778899\u201d"
        res_unicode = stats.pull(
            self.reg,
            date_str="2026-12-04",
            env={**cf_env, "CLOUDFLARE_API_TOKEN": smart_tok},
            http_fn=make_archive_http(lambda url, body: (200, '{"data": []}')),
        )
        self.assertIs(res_unicode["wae_ok"], False)
        self.assertEqual(len(res_unicode["warnings"]), 1)
        self.assertNotIn("cf_unicode_secret_778899", res_unicode["warnings"][0])
        self.assertNotIn(smart_tok, res_unicode["warnings"][0])
        pub_unicode = json.loads((self.root / "build" / "stats.json").read_text())["papers"][self.DOI_AVAIL]
        self.assertEqual(pub_unicode["downloads"], 96)

        # 4. --skip-degraded-daily omits writing daily/YYYY-MM-DD.json when WAE fails, and evaluate_spike_holdout
        #    ignores wae_degraded snapshots so 28 degraded days cannot evict active baseline days.
        skip_out = io.StringIO()
        skip_err = io.StringIO()
        with mock.patch.dict(os.environ, cf_env, clear=False), \
             mock.patch("runpapers.stats.default_http", side_effect=http_422), \
             contextlib.redirect_stdout(skip_out), \
             contextlib.redirect_stderr(skip_err):
            cli.main(["stats", "pull", "--date", "2026-12-05", "--skip-degraded-daily", "--json"])
        res_skip = json.loads(skip_out.getvalue())
        self.assertFalse(res_skip["daily_written"])
        self.assertIs(res_skip["wae_ok"], False)
        self.assertFalse((self.root / "stats" / "daily" / "2026-12-05.json").exists())

        prior_mixed = [
            *(
                (f"2026-10-{10 + i:02d}", {"papers": {self.DOI_AVAIL: {"people_views": 100, "agent_views": 10, "downloads": {"rp_get": 5}}}})
                for i in range(4)
            ),
            *(
                (f"2026-11-{1 + i:02d}", {"wae_degraded": True, "papers": {self.DOI_AVAIL: {"people_views": 0, "agent_views": 0, "downloads": {"rp_get": 0}}}})
                for i in range(28)
            ),
        ]
        held_ok, _ = stats.evaluate_spike_holdout(
            self.DOI_AVAIL,
            {"people_views": 300, "agent_views": 10, "rp_get": 5},
            prior_mixed,
        )
        self.assertFalse(held_ok)
        held_spike, spike_reason = stats.evaluate_spike_holdout(
            self.DOI_AVAIL,
            {"people_views": 5000, "agent_views": 10, "rp_get": 5},
            prior_mixed,
        )
        self.assertTrue(held_spike)
        self.assertIn("people_views=5000", spike_reason)

        # 5. Local run without Cloudflare credentials emits zero warnings to stderr while preserving archive counts.
        local_out = io.StringIO()
        local_err = io.StringIO()
        with mock.patch.dict(os.environ, {"CLOUDFLARE_API_TOKEN": "", "CLOUDFLARE_ACCOUNT_ID": "", "RP_GITHUB_ANNOTATE": ""}, clear=False), \
             mock.patch("runpapers.stats.default_http", side_effect=make_archive_http(raise_incomplete)), \
             contextlib.redirect_stdout(local_out), \
             contextlib.redirect_stderr(local_err):
            cli.main(["stats", "pull", "--date", "2026-12-06", "--json"])
        res_local = json.loads(local_out.getvalue())
        self.assertIsNone(res_local["wae_ok"])
        self.assertEqual(res_local["warnings"], [])
        self.assertEqual(local_err.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
