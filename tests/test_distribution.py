"""Unit tests for PyPI, MCP Registry, and Agent Skills distribution: `< 320 KiB` wheel/sdist build with bundled
`_vocab` and `_skills`, `skills/runpapers/SKILL.md` and `README.md` terminology hygiene, `rp skill install`,
`server.json`, tag-only `.github/workflows/pypi.yml`, isolated venv smoke tests without git, maintainer launch
guides, `ops.pypi_health`, and `release` tool-version/install_cmd helpers."""
import contextlib
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import unittest
import zipfile
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _tmp  # noqa: E402
_tmp.ensure_roomy_tmpdir()

import runpapers
from runpapers import catalog, cli, ops, registry, release

BANNED_README_RE = re.compile(
    r"agent-tested|reproduces:|\b(lite|full[- ]tier|tier|laptop[- ]size|stages?|badges?)\b",
    re.IGNORECASE,
)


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

        self.assertEqual(srv["$schema"], "https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json")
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

    def test_skills_runpapers_skill_md_and_readme_clean_and_skill_install_cli(self):
        skill_path = REPO_ROOT / "skills" / "runpapers" / "SKILL.md"
        self.assertTrue(skill_path.is_file())
        skill_txt = skill_path.read_text(encoding="utf-8")
        readme_txt = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

        for label, txt in (("skills/runpapers/SKILL.md", skill_txt), ("README.md", readme_txt)):
            hit = BANNED_README_RE.search(txt)
            self.assertIsNone(hit, f"{label} contains banned pre-v1 word: {hit.group(0) if hit else None!r}")

        fm = catalog.parse_skill_frontmatter(skill_txt)
        self.assertEqual(fm["name"], "runpapers")
        self.assertGreater(len(fm["description"]), 20)
        self.assertIn("uvx runpapers", skill_txt)
        self.assertIn("RP get <DOI>", skill_txt)
        self.assertIn("RP run <recipe>", skill_txt)

        # `rp skill install` installs to .claude/skills, .agents/skills (Codex/Antigravity), and .gemini/skills
        # strictly inside --dest without touching anything outside --dest.
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            outer_sentinel = td_path / "untouched"
            outer_sentinel.mkdir()
            dest_all = td_path / "dest-all"
            fake_home = td_path / "fake-home"
            fake_home.mkdir()

            with mock.patch("pathlib.Path.home", return_value=fake_home):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    cli.main(["skill", "install", "--dest", str(dest_all), "--json"])
                res_all = json.loads(buf.getvalue())
                self.assertEqual(res_all["agents"], ["claude", "codex", "gemini"])
                expected_all = [
                    dest_all / ".claude" / "skills" / "runpapers" / "SKILL.md",
                    dest_all / ".agents" / "skills" / "runpapers" / "SKILL.md",
                    dest_all / ".gemini" / "skills" / "runpapers" / "SKILL.md",
                ]
                for p in expected_all:
                    self.assertTrue(p.is_file(), p)
                    self.assertEqual(p.read_text(encoding="utf-8"), skill_txt)
                # Nothing written to fake_home or outer_sentinel when --dest is given
                self.assertEqual(list(fake_home.iterdir()), [])
                self.assertEqual(list(outer_sentinel.iterdir()), [])

                # Single --agent selection writes only that agent's directory
                dest_codex = td_path / "dest-codex"
                with contextlib.redirect_stdout(io.StringIO()):
                    cli.main(["skill", "install", "--agent", "codex", "--dest", str(dest_codex)])
                self.assertTrue((dest_codex / ".agents" / "skills" / "runpapers" / "SKILL.md").is_file())
                self.assertFalse((dest_codex / ".claude").exists())
                self.assertFalse((dest_codex / ".gemini").exists())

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
            # Both wheel and sdist stay under 320 KiB (327,680 bytes), with >= 8 KB wheel headroom (<= 319,500 bytes)
            # and a strict member-path whitelist: only runpapers/*.py, _vocab/*.toml, _skills/runpapers/SKILL.md, and metadata.
            self.assertLessEqual(wheels[0].stat().st_size, 319_500)
            self.assertLess(wheels[0].stat().st_size, 320 * 1024)
            self.assertLess(sdists[0].stat().st_size, 320 * 1024)
            self.assertGreater(sdists[0].stat().st_size, 0)

            sdist_prefix = f"runpapers-{runpapers.__version__}/"
            sdist_allowed_rx = re.compile(
                r"^(\.gitignore|pyproject\.toml|README\.md|LICENSE|PKG-INFO|skills/runpapers/SKILL\.md|"
                r"src/runpapers/[A-Za-z0-9_]+\.py|vocab/[a-z_]+\.toml)$"
            )
            with tarfile.open(sdists[0], "r:gz") as tf:
                file_members = [m.name for m in tf.getmembers() if m.isfile()]
                self.assertGreater(len(file_members), 10)
                for mname in file_members:
                    self.assertTrue(mname.startswith(sdist_prefix), mname)
                    rel_m = mname[len(sdist_prefix):]
                    self.assertRegex(rel_m, sdist_allowed_rx, f"unexpected file in sdist: {mname}")
                self.assertIn(f"{sdist_prefix}vocab/species.toml", file_members)
                self.assertIn(f"{sdist_prefix}skills/runpapers/SKILL.md", file_members)

            wheel_allowed_rx = re.compile(
                rf"^(runpapers/[A-Za-z0-9_]+\.py|runpapers/_vocab/[a-z_]+\.toml|"
                rf"runpapers/_skills/runpapers/SKILL\.md|"
                rf"runpapers-{re.escape(runpapers.__version__)}\.dist-info/.+)$"
            )
            with zipfile.ZipFile(wheels[0]) as zf:
                names = zf.namelist()
                unexpected_wheel = [n for n in names if not wheel_allowed_rx.fullmatch(n)]
                self.assertEqual(unexpected_wheel, [])
                self.assertTrue(any(n.startswith("runpapers/_vocab/") and n.endswith(".toml") for n in names))
                self.assertIn("runpapers/_skills/runpapers/SKILL.md", names)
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
            fake_home = td_path / "isolated_home"
            fake_home.mkdir()
            # PATH contains ONLY bin_dir, so `git` is completely unreachable and RUNPAPERS_HOME is unset.
            env = {"PATH": str(bin_dir), "HOME": str(fake_home)}
            self.assertIsNone(shutil.which("git", path=env["PATH"]))

            ver_out = subprocess.check_output([str(bin_dir / "runpapers"), "--version"], cwd=work_dir, env=env, text=True)
            self.assertIn(runpapers.__version__, ver_out)

            help_out = subprocess.check_output([str(bin_dir / "rp"), "search", "--help"], cwd=work_dir, env=env, text=True)
            self.assertIn("search", help_out.lower())

            # Verify installed wheel resolves bundled `_vocab/*.toml` outside any repo checkout without git.
            vocab_out = subprocess.check_output(
                [
                    str(bin_dir / "python"),
                    "-c",
                    "from runpapers import vocab; v = vocab.load(); print(v.resolve_slug('species', 'Callithrix jacchus'))",
                ],
                cwd=work_dir,
                env=env,
                text=True,
            ).strip()
            self.assertEqual(vocab_out, "marmoset")

            # Verify `rp skill install --dest` works from the installed wheel without git or repo files.
            skill_dest = td_path / "wheel_skills"
            sk_json = subprocess.check_output(
                [str(bin_dir / "rp"), "skill", "install", "--dest", str(skill_dest), "--json"],
                cwd=work_dir,
                env=env,
                text=True,
            )
            sk_res = json.loads(sk_json)
            self.assertEqual(len(sk_res["files"]), 3)
            for rel in (".claude/skills/runpapers/SKILL.md", ".agents/skills/runpapers/SKILL.md", ".gemini/skills/runpapers/SKILL.md"):
                self.assertTrue((skill_dest / rel).is_file(), rel)
            self.assertEqual(list(fake_home.iterdir()), [])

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
            # Start from the pre-PyPI install line (the live file switched when 0.1.0 went live on 2026-11-30).
            cfg = root / "runpapers.toml"
            cfg.write_text(re.sub(r'(?m)^install_cmd = "[^"]*"',
                                  'install_cmd = "uvx --from git+https://github.com/runpapers/runpapers runpapers"',
                                  cfg.read_text()))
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

            # runpapers 0.1.0 is on PyPI (2026-11-30), so the live site shows the PyPI install line
            live_cfg = tomllib.loads((REPO_ROOT / "runpapers.toml").read_text())
            self.assertEqual(live_cfg["site"]["install_cmd"], "uvx runpapers")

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
