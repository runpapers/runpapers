"""Unit tests for PyPI and MCP Registry distribution: `server.json`, `README.md` ownership marker
and clean terminology, tag-only `.github/workflows/pypi.yml`, isolated wheel build & MCP stdio smoke test,
maintainer launch guides, `ops.pypi_health`, and `release` tool-version/install_cmd helpers."""
import json
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zipfile
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import runpapers
from runpapers import ops, registry, release

BANNED_README_RE = re.compile(r"\b(lite|full[- ]tier|laptop[- ]size|stages?|badges?)\b", re.IGNORECASE)


class DistributionAndRegistryTests(unittest.TestCase):
    def test_pypi_workflow_triggers_only_on_v_tags(self):
        wf_path = REPO_ROOT / ".github" / "workflows" / "pypi.yml"
        self.assertTrue(wf_path.is_file())
        raw = wf_path.read_text()

        # Extract the top-level `on:` block up to the next top-level key (`permissions:` or `jobs:`).
        m = re.search(r"^on:\n((?:  .*\n)+)", raw, re.MULTILINE)
        self.assertIsNotNone(m, "pypi.yml must have a structured top-level `on:` block")
        on_block = m.group(1)

        # Must trigger strictly on `push:` -> `tags: ["v*"]`; never on branches, pull_request, schedule, or pack/* tags.
        self.assertIn("push:", on_block)
        self.assertRegex(on_block, r'tags:\s*\[\s*"v\*"\s*\]')
        for forbidden in ("branches", "pull_request", "pull_request_target", "workflow_dispatch", "schedule", "pack/"):
            self.assertNotIn(forbidden, on_block, f"pypi.yml `on:` block must not contain {forbidden!r}")

        # Must use PyPI OIDC Trusted Publishing (`id-token: write`, `pypa/gh-action-pypi-publish`) with zero API tokens.
        self.assertIn("id-token: write", raw)
        self.assertIn("environment: pypi", raw)
        self.assertIn("pypa/gh-action-pypi-publish@release/v1", raw)
        self.assertNotIn("PYPI_API_TOKEN", raw)
        self.assertNotIn("TWINE_PASSWORD", raw)

    def test_server_json_schema_and_version_sync(self):
        srv_path = REPO_ROOT / "server.json"
        self.assertTrue(srv_path.is_file())
        srv = json.loads(srv_path.read_text())

        self.assertEqual(srv["$schema"], "https://static.modelcontextprotocol.io/schemas/2025-07-09/server.schema.json")
        self.assertEqual(srv["name"], "com.runpapers/runpapers")
        self.assertIsInstance(srv["description"], str)
        self.assertGreater(len(srv["description"]), 10)
        self.assertLessEqual(len(srv["description"]), 100)
        self.assertEqual(srv["repository"], {"url": "https://github.com/runpapers/runpapers", "source": "github"})

        pkgs = srv.get("packages") or []
        self.assertEqual(len(pkgs), 1)
        pkg = pkgs[0]
        self.assertEqual(pkg["registryType"], "pypi")
        self.assertEqual(pkg["identifier"], "runpapers")
        self.assertEqual(pkg["runtimeHint"], "uvx")
        self.assertEqual(pkg["transport"], {"type": "stdio"})
        self.assertEqual(pkg["packageArguments"], [{"type": "positional", "value": "mcp"}])

        # Exact version sync across pyproject.toml, __init__.py, and server.json
        pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
        py_ver = pyproject["project"]["version"]
        self.assertEqual(py_ver, runpapers.__version__)
        self.assertEqual(srv["version"], py_ver)
        self.assertEqual(pkg["version"], py_ver)
        sync = release.check_tool_version_sync(REPO_ROOT)
        self.assertTrue(sync["ok"], sync)

        # README.md carries the MCP Registry PyPI ownership marker on its own line and zero stale tier/stage/badge words
        readme = (REPO_ROOT / "README.md").read_text()
        self.assertIn("<!-- mcp-name: com.runpapers/runpapers -->", readme.splitlines())
        hit = BANNED_README_RE.search(readme)
        self.assertIsNone(hit, f"README.md contains banned pre-v1 word: {hit.group(0) if hit else None!r}")

    def test_wheel_build_and_isolated_venv_smoke_test_without_git(self):
        if not shutil.which("uv"):
            self.skipTest("uv not installed")
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dist_dir = td_path / "dist"
            subprocess.run(
                ["uv", "build", "--out-dir", str(dist_dir)],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            wheels = list(dist_dir.glob("runpapers-*.whl"))
            sdists = list(dist_dir.glob("runpapers-*.tar.gz"))
            self.assertEqual(len(wheels), 1)
            self.assertEqual(len(sdists), 1)
            self.assertLess(wheels[0].stat().st_size, 250 * 1024)
            self.assertGreater(sdists[0].stat().st_size, 0)
            with zipfile.ZipFile(wheels[0]) as zf:
                names = zf.namelist()
                bad_paths = [n for n in names if not (n.startswith("runpapers/") or n.startswith("runpapers-"))]
                self.assertEqual(bad_paths, [])
                self.assertTrue(any(n.startswith("runpapers/_vocab/") and n.endswith(".toml") for n in names))
                meta_name = [n for n in names if n.endswith(".dist-info/METADATA")][0]
                meta = zf.read(meta_name).decode("utf-8")
                uncond_deps = [
                    ln for ln in meta.splitlines()
                    if ln.startswith("Requires-Dist:") and "extra ==" not in ln
                ]
                self.assertEqual(uncond_deps, [])

            venv_dir = td_path / "venv"
            subprocess.run(["uv", "venv", "--quiet", "--python", sys.executable, str(venv_dir)], check=True)
            bin_dir = venv_dir / "bin"
            subprocess.run(
                ["uv", "pip", "install", "--quiet", "--python", str(bin_dir / "python"), "--no-deps", str(wheels[0])],
                check=True,
            )

            work_dir = td_path / "empty_cwd"
            work_dir.mkdir()
            env = {"PATH": str(bin_dir), "HOME": str(td_path)}
            ver_out = subprocess.check_output([str(bin_dir / "runpapers"), "--version"], cwd=work_dir, env=env, text=True)
            self.assertIn(runpapers.__version__, ver_out)

            help_out = subprocess.check_output([str(bin_dir / "rp"), "search", "--help"], cwd=work_dir, env=env, text=True)
            self.assertIn("search", help_out.lower())

            rpc_in = (
                json.dumps({
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "test", "version": "0.1"}},
                }) + "\n"
                + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"
                + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}) + "\n"
            )
            mcp_out = subprocess.check_output([str(bin_dir / "rp"), "mcp"], input=rpc_in, cwd=work_dir, env=env, text=True)
            msgs = [json.loads(line) for line in mcp_out.splitlines() if line.strip()]
            self.assertEqual(len(msgs), 2)
            self.assertEqual(msgs[0]["result"]["serverInfo"]["version"], runpapers.__version__)
            tool_names = {t["name"] for t in msgs[1]["result"]["tools"]}
            self.assertTrue({"search_papers", "get_paper", "get_skill", "list_recipes", "request_paper"}.issubset(tool_names))

    def test_setup_pypi_and_mcp_guide_exists_and_clean(self):
        guide_path = REPO_ROOT / "docs" / "setup-pypi-and-mcp-registry.md"
        self.assertTrue(guide_path.is_file())
        text = guide_path.read_text()
        self.assertIn("pypi.yml", text)
        self.assertIn("Environment name", text)
        self.assertIn("v=MCPv1; k=ed25519; p=", text)
        self.assertIn("com.runpapers/runpapers", text)
        self.assertIn("mcp-publisher", text)
        leak_rx = "|".join(("T-" + r"\d{3,4}", "DECI" + "SIONS", "B" + r"G-\d{2}", r"\bthe " + r"PI\b"))
        self.assertIsNone(re.search(leak_rx, text))

    def test_ops_pypi_health_and_release_install_cmd_switch(self):
        # 1. Pre-launch 404 and transient 503 on PyPI report cleanly without error
        pre = ops.pypi_health("runpapers", expected_version="0.1.0", fetch_fn=lambda url: (404, None))
        self.assertIs(pre["published"], False)
        self.assertFalse(pre["version_matches"])
        self.assertEqual(pre["scope"], "tool_only")

        err = ops.pypi_health("runpapers", expected_version="0.1.0", fetch_fn=lambda url: (503, None))
        self.assertIsNone(err["published"])
        self.assertIn("503", err["error"])

        # 2. Post-launch 200 reports latest version, version match, and tool-only scope (never mixed into pack counts)
        def fake_live_fetch(url):
            if "pypi.org/pypi/" in url:
                return 200, {"info": {"version": "0.1.0"}, "releases": {"0.1.0": [{"filename": "runpapers-0.1.0.whl"}]}}
            return 200, {"data": {"last_day": 12, "last_week": 85, "last_month": 310}}

        post = ops.pypi_health("runpapers", expected_version="0.1.0", fetch_fn=fake_live_fetch)
        self.assertIs(post["published"], True)
        self.assertTrue(post["version_matches"])
        self.assertEqual(post["releases"], ["0.1.0"])
        self.assertEqual(post["recent_downloads"]["last_week"], 85)

        # 3. switch_install_cmd_to_pypi refuses to flip runpapers.toml before PyPI 0.1.0 is live, and flips cleanly once live
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("pyproject.toml", "server.json", "runpapers.toml"):
                shutil.copy2(REPO_ROOT / name, root / name)
            (root / "src" / "runpapers").mkdir(parents=True)
            shutil.copy2(REPO_ROOT / "src" / "runpapers" / "__init__.py", root / "src" / "runpapers" / "__init__.py")
            (root / "vocab").mkdir()
            for vf in (REPO_ROOT / "vocab").glob("*.toml"):
                shutil.copy2(vf, root / "vocab" / vf.name)

            reg = registry.Registry(root)
            with self.assertRaises(SystemExit):
                release.switch_install_cmd_to_pypi(reg, pypi_check_fn=lambda pkg, ver: False)
            self.assertIn("git+https://", (root / "runpapers.toml").read_text())

            switched = release.switch_install_cmd_to_pypi(reg, pypi_check_fn=lambda pkg, ver: True)
            self.assertEqual(switched["install_cmd"], "uvx runpapers")
            self.assertTrue(switched["changed"])
            self.assertEqual(reg.config["site"]["install_cmd"], "uvx runpapers")

            # Live repo's runpapers.toml remains on git+https:// until 0.1.0 is published on PyPI
            live_cfg = tomllib.loads((REPO_ROOT / "runpapers.toml").read_text())
            self.assertIn("git+https://github.com/runpapers/runpapers", live_cfg["site"]["install_cmd"])

            # publish_tool_tag validates sync & prepublish and creates `v0.1.0` locally without pushing when push=False
            subprocess.run(["git", "-C", str(root), "init", "-q"], check=True)
            subprocess.run(["git", "-C", str(root), "config", "user.name", "RunPapers"], check=True)
            subprocess.run(["git", "-C", str(root), "config", "user.email", "1+runpapers@users.noreply.github.com"], check=True)
            subprocess.run(["git", "-C", str(root), "add", "."], check=True)
            subprocess.run(["git", "-C", str(root), "commit", "-q", "-m", "init"], check=True)
            with mock.patch("runpapers.release.prepublish_scan", return_value=[]):
                tag_res = release.publish_tool_tag(reg, push=False)
            self.assertEqual(tag_res, {"tag": f"v{runpapers.__version__}", "version": runpapers.__version__, "pushed": False})


if __name__ == "__main__":
    unittest.main()
