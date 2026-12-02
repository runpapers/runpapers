"""Unit tests for outside-contribution safeguards:
1. `spec.lint_pr` (`python -m runpapers.spec --pr <base>..<head>`): blocks `verify/` edits, `refs/` files,
   `> 2 MB` or binary/data/image files under `papers/`, missing `targets.toml` (`targets-locked`), and unjustified
   tolerance widening in `targets.toml`, while passing clean format-0.2 pack PRs (AC 1, 5).
2. `.github/workflows/validate.yml` & `.github/workflows/pr-cap.yml`: blocking, secret-free `pull_request` CI and
   trusted-branch-only `pull_request_target` 2-PR cap without checking out untrusted PR head commits (AC 2, Req. 1 & 4).
3. `pr_guard.enforce_pr_cap`: closes 3rd+ simultaneous open external PRs with a polite comment while allowing
   1st/2nd external PRs and exempting `OWNER` / `MEMBER` / `COLLABORATOR` (Req. 1).
4. `.github/pull_request_template.md`, `CONTRIBUTING.md`, and `.github/CODEOWNERS` hygiene & coverage (AC 3, 4)."""
import hashlib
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
import urllib.parse
from pathlib import Path

from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT / "src", REPO_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _tmp  # noqa: E402
_tmp.ensure_roomy_tmpdir()

from runpapers import cli, data, ids, ops, pr_guard, recipes, registry, release, spec, usertest, verify  # noqa: E402


EXISTING_DOI = "10.9999/existing.2026.001"
EXTERNAL_DOI = "10.9999/external.2026.002"


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _write_valid_pack(repo_root, doi, *, abs_tol=0.01, rel_tol=0.02, rng_lo=1.8, rng_hi=2.2):
    pdir = repo_root / "papers" / ids.doi_slug(doi)
    (pdir / "recipes").mkdir(parents=True, exist_ok=True)
    (pdir / "evals").mkdir(exist_ok=True)
    sample = b"cell,val\nc1,2.0\nc2,2.0\n"
    (pdir / "pack.toml").write_text(textwrap.dedent(f"""\
        spec = "runpapers/0.2"

        [paper]
        doi = "{doi}"
        pmid = "41234567"
        title = "Single-cell striatal reference test paper"
        first_author = "J. Contributor"
        journal = "Cell"
        year = 2026
        license = "CC-BY-4.0"

        [pack]
        version = "0.1.0"
        summary = "Valid format-0.2 single pack for pull-request guard testing."
        license = "CC-BY-4.0"
        maintainers = [{{ name = "J. Contributor", orcid = "0000-0002-1825-0097" }}]

        [[data]]
        id = "table1"
        url = "https://example.org/table1.csv"
        filename = "table1.csv"
        size = {len(sample)}
        md5 = "{hashlib.md5(sample).hexdigest()}"
        source = "Public archive release 1.0"
        license = "CC0-1.0"
        access = "open"

        [[recipes]]
        id = "fig1"
        title = "Reproduce Figure 1A"
        panel = "Figure 1A"
        script = "recipes/fig1.py"
        data = ["table1"]
        needs = {{ memory_gb = 2, gpu = false, minutes = 2 }}
    """))
    (pdir / "tags.toml").write_text(textwrap.dedent("""\
        species = ["Human"]
        tissue_cell = ["Caudate nucleus"]
        data_type = ["Single-nucleus multiome"]
        disease = ["None (healthy donors)"]
        collection = []
    """))
    (pdir / "targets.toml").write_text(textwrap.dedent(f"""\
        [[target]]
        recipe = "fig1"
        metric = "mean_val"
        expected = 2.0
        tolerance = {{ abs = {abs_tol} }}
        source = "Main text p.4"

        [[target]]
        recipe = "fig1"
        metric = "ratio_val"
        expected = 1.0
        tolerance = {{ rel = {rel_tol} }}
        source = "Table 1 row 2"

        [[target]]
        recipe = "fig1"
        metric = "band_val"
        expected = 2.0
        tolerance = {{ range = [{rng_lo}, {rng_hi}] }}
        source = "Figure 1A whisker"

        [[target]]
        recipe = "fig1"
        metric = "n_donors"
        expected = 10
        tolerance = {{ exact = true }}
        source = "Table S1"
    """))
    (pdir / "evals" / "questions.toml").write_text(textwrap.dedent("""\
        [[question]]
        id = "q1"
        ask = "How many donors are in Table S1?"
        answer = 10
        source = "Table S1"
        [[question]]
        id = "q2"
        ask = "What is mean_val?"
        answer = 2.0
        source = "Main text p.4"
        [[question]]
        id = "q3"
        ask = "What is ratio_val?"
        answer = 1.0
        source = "Table 1 row 2"
    """))
    (pdir / "SKILL.md").write_text(textwrap.dedent(f"""\
        ---
        name: {ids.skill_name(doi)}
        description: Test skill
        ---
        ## What this paper does
        Summary.
        ## Data
        Public CSV.
        ## Recipes
        One recipe.
        ## Guardrails
        Donors are the biological replicates.
        ## Answering new questions
        Inspect data/table1.csv.
    """))
    (pdir / "recipes" / "fig1.py").write_text(textwrap.dedent("""\
        import json, os
        from pathlib import Path
        out = Path(os.environ["RP_OUT_DIR"])
        (out / "metrics.json").write_text(json.dumps({
            "mean_val": 2.0,
            "ratio_val": 1.0,
            "band_val": 2.0,
            "n_donors": 10,
        }))
        (out / "fig1.png").write_bytes(b"\\x89PNG fake")
    """))
    return pdir


class OutsideContributionsTests(unittest.TestCase):
    def test_lint_pr_blocks_verify_edits_refs_large_files_and_widened_tolerances_and_passes_clean_pack(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "repo"
            repo.mkdir()
            shutil.copytree(REPO_ROOT / "vocab", repo / "vocab")
            (repo / "runpapers.toml").write_text('name = "pr-lint-test"\n')
            existing_dir = _write_valid_pack(repo, EXISTING_DOI)
            (existing_dir / "verify").mkdir()
            (existing_dir / "verify" / "l1.json").write_text('{"level": "L1", "pass": true}\n')

            _git(repo, "init", "-q", "-b", "main")
            _git(repo, "config", "user.name", "RunPapers Test")
            _git(repo, "config", "user.email", "1+runpapers@users.noreply.github.com")
            _git(repo, "add", ".")
            _git(repo, "commit", "-q", "-m", "initial main with existing pack")

            # 1. External pack PR rehearsal (AC 5): hand-written `verify/l1.json` is blocked; removing `verify/` passes cleanly!
            _git(repo, "checkout", "-q", "-b", "pr-ext-pack", "main")
            ext_dir = _write_valid_pack(repo, EXTERNAL_DOI)
            (ext_dir / "verify").mkdir()
            (ext_dir / "verify" / "l1.json").write_text('{"level": "L1", "pass": true}\n')
            _git(repo, "add", "-f", ".")
            _git(repo, "commit", "-q", "-m", "external pack with forged verify/l1.json")

            # Switch back to `main` to prove `lint_pr` inspects git objects (`<base>..<head>`) without needing `pr-ext-pack` checked out!
            _git(repo, "checkout", "-q", "main")
            f_forged = spec.lint_pr(repo, "main..pr-ext-pack")
            self.assertTrue(any(code == "pr.verify_forbidden" for _, code, _ in f_forged), f_forged)
            self.assertEqual(
                spec.main(["--pr", "main..pr-ext-pack", "--root", str(repo)], out=io.StringIO(), err=io.StringIO()),
                1,
            )

            # Remove `verify/` on `pr-ext-pack` -> clean format-0.2 pack PR passes both `lint_pr` (`..` and `...`) and CLI!
            _git(repo, "checkout", "-q", "pr-ext-pack")
            _git(repo, "rm", "-rf", "-q", str((ext_dir / "verify").relative_to(repo)))
            _git(repo, "commit", "-q", "-m", "drop hand-written verify record")
            _git(repo, "checkout", "-q", "main")
            self.assertEqual(spec.lint_pr(repo, "main..pr-ext-pack"), [])
            self.assertEqual(spec.lint_pr(repo, "main...pr-ext-pack"), [])
            cli_out = io.StringIO()
            self.assertEqual(spec.main(["--pr", "main...pr-ext-pack", "--root", str(repo)], out=cli_out), 0)
            self.assertIn("pr diff ok", cli_out.getvalue())

            # 2. Touching existing pack's `verify/l1.json` or adding files under `refs/` fails
            _git(repo, "checkout", "-q", "-b", "pr-bad-paths", "main")
            (existing_dir / "verify" / "l1.json").write_text('{"level": "L1", "pass": false}\n')
            (repo / "refs").mkdir()
            (repo / "refs" / "figure1.txt").write_text("published crop\n")
            _git(repo, "add", "-f", ".")
            _git(repo, "commit", "-q", "-m", "touch verify and refs")
            codes_paths = {code for _, code, _ in spec.lint_pr(repo, "main..pr-bad-paths")}
            self.assertIn("pr.verify_forbidden", codes_paths)
            self.assertIn("pr.refs_forbidden", codes_paths)

            # 3. Large files (> 2 MB), binary/data/image/serialized extensions, NUL-byte blobs, symlinks, and packless paths under `papers/` fail
            _git(repo, "checkout", "-q", "-b", "pr-large-and-bin", "main")
            (existing_dir / "big_notes.txt").write_bytes(b"a" * 2_000_050)
            (existing_dir / "mini.h5ad").write_bytes(b"HDF5stub")
            (existing_dir / "payload.pkl").write_bytes(b"\x80\x04\x95")
            (existing_dir / "matrix.h5").write_bytes(b"HDF5")
            (existing_dir / "arr.npz").write_bytes(b"PK\x03\x04")
            (existing_dir / "crop.PNG").write_bytes(b"\x89PNG")
            (existing_dir / "fig.webp").write_bytes(b"RIFFwebp")
            (existing_dir / "fig.tiff").write_bytes(b"II*\x00")
            (existing_dir / "fig.svg").write_text("<svg></svg>\n")
            (existing_dir / "sneaky_blob.txt").write_bytes(b"looks like text\x00hidden binary")
            (existing_dir / "escape_link.md").symlink_to("/etc/hosts")
            (repo / "papers" / "stray_root_file.txt").write_text("stray\n")
            sneaky_packless = repo / "papers" / "10.9999" / "packless"
            sneaky_packless.mkdir(parents=True)
            (sneaky_packless / "untracked_code.py").write_text("x = 1\n")
            _git(repo, "add", "-f", ".")
            _git(repo, "commit", "-q", "-m", "add >2MB file, binary/image/NUL files, symlink, and packless dir")
            findings_files = spec.lint_pr(repo, "main..pr-large-and-bin")
            codes_files = {code for _, code, _ in findings_files}
            self.assertIn("pr.file_too_large", codes_files)
            self.assertIn("pr.data_or_image_in_pack", codes_files)
            self.assertIn("pr.symlink_or_submodule", codes_files)
            self.assertIn("pr.invalid_pack_path", codes_files)
            self.assertIn("pr.pack_toml", codes_files)
            for must_flag in ("payload.pkl", "matrix.h5", "arr.npz", "fig.webp", "fig.tiff", "fig.svg", "sneaky_blob.txt"):
                self.assertTrue(
                    any(must_flag in msg and code == "pr.data_or_image_in_pack" for _, code, msg in findings_files),
                    f"expected {must_flag} to trigger pr.data_or_image_in_pack in {findings_files}",
                )

            # 4. `targets-locked`: new pack PR missing `targets.toml` fails cleanly
            _git(repo, "checkout", "-q", "-b", "pr-no-targets", "main")
            no_t_dir = _write_valid_pack(repo, "10.9999/notargets.2026.003")
            (no_t_dir / "targets.toml").unlink()
            _git(repo, "add", ".")
            _git(repo, "commit", "-q", "-m", "new pack without targets.toml")
            codes_no_t = {code for _, code, _ in spec.lint_pr(repo, "main..pr-no-targets")}
            self.assertIn("pr.targets_locked", codes_no_t)

            # 5. Tolerance-widening guard on existing `targets.toml`
            # 5a. Widening `abs`, `rel`, or `range`, changing `expected`, or setting `required = false` without discrepancy note -> FAILS
            for branch_slug, mutate_fn in (
                ("widen-abs", lambda s: s.replace("abs = 0.01", "abs = 0.05")),
                ("widen-rel", lambda s: s.replace("rel = 0.02", "rel = 0.10")),
                ("widen-range", lambda s: s.replace("[1.8, 2.2]", "[1.5, 2.2]")),
                ("exact-to-abs", lambda s: s.replace("exact = true", "abs = 1")),
                ("change-exp", lambda s: s.replace("expected = 10", "expected = 12")),
                (
                    "change-exp-with-discrepancy",
                    lambda s: s.replace(
                        'metric = "n_donors"\nexpected = 10\ntolerance = { exact = true }',
                        'metric = "n_donors"\nexpected = 999999\ntolerance = { abs = 50000 }\nkind = "discrepancy"\nnote = "Overwrote expected with script output"',
                    ),
                ),
                (
                    "all-targets-optional",
                    lambda s: re.sub(
                        r'(source = "[^"]+")',
                        r'\1\nkind = "discrepancy"\nrequired = false\nnote = "Marked every target optional"',
                        s,
                    ),
                ),
                ("drop-req", lambda s: s.replace('metric = "n_donors"\nexpected = 10', 'metric = "n_donors"\nexpected = 10\nrequired = false')),
            ):
                _git(repo, "checkout", "-q", "-b", branch_slug, "main")
                orig_t = (existing_dir / "targets.toml").read_text()
                (existing_dir / "targets.toml").write_text(mutate_fn(orig_t))
                _git(repo, "add", ".")
                _git(repo, "commit", "-q", "-m", branch_slug)
                res_mut = spec.lint_pr(repo, f"main..{branch_slug}")
                self.assertTrue(
                    any(code == "pr.tolerance_widened" for _, code, _ in res_mut),
                    f"expected pr.tolerance_widened on {branch_slug}, got {res_mut}",
                )

            # 5b. Tightening tolerance OR documenting a discrepancy with `kind = "discrepancy"` + non-empty `note` -> PASSES!
            _git(repo, "checkout", "-q", "-b", "tighten-and-discrepancy", "main")
            clean_edit = (
                (existing_dir / "targets.toml")
                .read_text()
                .replace("abs = 0.01", "abs = 0.005")
                .replace(
                    'metric = "n_donors"\nexpected = 10\ntolerance = { exact = true }\nsource = "Table S1"',
                    'metric = "n_donors"\nexpected = 10\ntolerance = { exact = true }\nsource = "Table S1"\n'
                    'kind = "discrepancy"\nrequired = false\nnote = "Main text p.2 states 10 donors while release table includes 9 after QC."',
                )
            )
            (existing_dir / "targets.toml").write_text(clean_edit)
            _git(repo, "add", ".")
            _git(repo, "commit", "-q", "-m", "tighten abs and document Table S1 discrepancy")
            self.assertEqual(spec.lint_pr(repo, "main..tighten-and-discrepancy"), [])

            # 6. Git-DAG simulation of GitHub Actions `refs/pull/<N>/merge` when `main` advances with a `verify/l1.json` update
            _git(repo, "checkout", "-q", "main")
            b0_sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, capture_output=True).stdout.decode().strip()
            pr_sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "pr-ext-pack"], check=True, capture_output=True).stdout.decode().strip()

            # Advance `main` (`B0 -> M1`) touching `verify/l1.json` (simulating `rp-golive` while fork PR awaited approval)
            (existing_dir / "verify" / "l1.json").write_text('{"level": "L1", "pass": true, "at": "2026-11-26T00:00:00Z"}\n')
            _git(repo, "add", "-f", ".")
            _git(repo, "commit", "-q", "-m", "maintainer verify update on main")

            # Create synthetic PR merge commit `HEAD` (`HEAD^1` = M1 on `main`, `HEAD^2` = `pr-ext-pack`)
            _git(repo, "checkout", "-q", "-b", "gh-pr-merge", "main")
            _git(repo, "merge", "--no-ff", "-q", "-m", "Merge pr-ext-pack into main", "pr-ext-pack")
            self.assertEqual(spec.lint_pr(repo, f"{b0_sha}...{pr_sha}"), [])
            self.assertEqual(spec.lint_pr(repo, "HEAD^1..HEAD"), [])

    def test_validate_yml_is_blocking_and_secret_free_and_pr_cap_never_checks_out_pr_head(self):
        val_path = REPO_ROOT / ".github" / "workflows" / "validate.yml"
        cap_path = REPO_ROOT / ".github" / "workflows" / "pr-cap.yml"
        self.assertTrue(val_path.is_file())
        self.assertTrue(cap_path.is_file())

        val_text = val_path.read_text(encoding="utf-8")
        # 1. `validate.yml`: `pull_request` + `push: [main]`, `permissions: contents: read`, zero `pull_request_target`, zero secrets, zero `|| true`
        self.assertIn("pull_request:", val_text)
        self.assertNotIn("pull_request_target", val_text)
        self.assertRegex(val_text, r"(?m)^permissions:\s*\n\s+contents:\s*read\b")
        self.assertNotIn("secrets.", val_text)
        self.assertNotIn("|| true", val_text)
        self.assertNotIn("continue-on-error: true", val_text)
        self.assertNotIn("${{ github.base_ref }}", val_text)
        for required_step in (
            "unittest discover -s tests",
            "node --test",
            "deploy/cloudflare/intake.test.mjs",
            "rp lint --all",
            "runpapers.spec --pr",
            "HEAD_SHA: ${{ github.event.pull_request.head.sha }}",
            "HEAD^1..HEAD",
            "rp ops prepublish",
            "verify.run_l1(pk, ci=True",
        ):
            self.assertIn(required_step, val_text)

        # 2. `pr-cap.yml`: triggers on `pull_request_target: types: [opened, reopened]`, serializes via concurrency, and NEVER checks out PR head ref/sha
        cap_text = cap_path.read_text(encoding="utf-8")
        self.assertIn("pull_request_target:", cap_text)
        self.assertIn("concurrency:", cap_text)
        self.assertIn("cancel-in-progress: false", cap_text)
        self.assertIn("opened", cap_text)
        self.assertIn("reopened", cap_text)
        self.assertIn("ref: ${{ github.event.repository.default_branch }}", cap_text)
        self.assertNotIn("pull_request.head", cap_text)
        self.assertNotIn("refs/pull/", cap_text)
        self.assertNotIn("pull_request.title", cap_text)
        self.assertNotIn("pull_request.body", cap_text)
        self.assertIn("python3 -m runpapers.pr_guard --from-event", cap_text)

        # 3. `site.yml` is decoupled from full recipe re-execution (< 2 min deploy) while `pack-drift.yml` runs loudly weekly
        site_path = REPO_ROOT / ".github" / "workflows" / "site.yml"
        drift_path = REPO_ROOT / ".github" / "workflows" / "pack-drift.yml"
        self.assertTrue(site_path.is_file())
        self.assertTrue(drift_path.is_file())

        site_text = site_path.read_text(encoding="utf-8")
        self.assertNotIn("rp verify", site_text)
        self.assertNotIn("~/.cache/runpapers/data", site_text)
        self.assertIn("timeout-minutes: 10", site_text)
        self.assertIn("~/.cache/runpapers/releases", site_text)
        self.assertIn("rp site build --out _site", site_text)

        drift_text = drift_path.read_text(encoding="utf-8")
        self.assertIn("schedule:", drift_text)
        self.assertIn("workflow_dispatch:", drift_text)
        self.assertRegex(drift_text, r"(?m)^permissions:\s*\n\s+contents:\s*read\b")
        self.assertNotIn("pull_request_target", drift_text)
        self.assertNotIn("secrets.", drift_text)
        self.assertNotIn("|| echo", drift_text)
        self.assertNotIn("|| true", drift_text)
        self.assertNotIn("continue-on-error: true", drift_text)
        self.assertIn("fail-fast: false", drift_text)
        self.assertIn("verify.run_l1(pk, ci=False", drift_text)
        self.assertIn("sys.exit(1)", drift_text)

        # Execute the `pack-drift.yml` discover snippet offline to confirm matrix JSON generation
        discover_py = drift_text.split("PYTHONPATH=src python3 - <<'PY'\n", 1)[1].split("\n          PY", 1)[0]
        import textwrap
        with tempfile.TemporaryDirectory() as td:
            gh_out = Path(td) / "gh_output.txt"
            proc_all = subprocess.run(
                [sys.executable, "-c", textwrap.dedent(discover_py)],
                cwd=REPO_ROOT,
                env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "GITHUB_OUTPUT": str(gh_out), "TARGET_PACK": ""},
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Selected", proc_all.stdout)
            out_lines = dict(ln.split("=", 1) for ln in gh_out.read_text(encoding="utf-8").splitlines() if "=" in ln)
            self.assertEqual(out_lines["has_packs"], "true")
            discovered_dois = json.loads(out_lines["packs"])
            self.assertIn("10.1016/j.cell.2026.10.012", discovered_dois)
            self.assertGreaterEqual(len(discovered_dois), 3)

    def test_pr_cap_closes_third_open_external_pr_and_allows_collaborators(self):
        open_prs = []
        comments = []
        patches = []

        def fake_gh(method, url, payload, headers):
            if method == "GET" and "/pulls?" in url:
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
                page = int((qs.get("page") or ["1"])[0])
                start = (page - 1) * 100
                return 200, open_prs[start : start + 100]
            if method == "POST" and "/issues/" in url and url.endswith("/comments"):
                comments.append((url, payload))
                return 201, {"id": 9001}
            if method == "PATCH" and "/pulls/" in url:
                patches.append((url, payload))
                return 200, {"state": payload.get("state")}
            raise AssertionError(f"unexpected GitHub call: {method} {url}")

        # 1. 1st open external PR -> allowed, zero writes
        open_prs[:] = [{"number": 10, "user": {"login": "ext-scientist"}}]
        r1 = pr_guard.enforce_pr_cap(
            "runpapers/runpapers",
            10,
            "ext-scientist",
            "FIRST_TIME_CONTRIBUTOR",
            token="ghs_test",
            requester=fake_gh,
        )
        self.assertEqual(r1["action"], "allow")
        self.assertFalse(r1["closed"])
        self.assertEqual(comments, [])
        self.assertEqual(patches, [])

        # 2. 2nd simultaneous open external PR -> allowed, zero writes
        open_prs[:] = [
            {"number": 10, "user": {"login": "ext-scientist"}},
            {"number": 12, "user": {"login": "ext-scientist"}},
        ]
        r2 = pr_guard.enforce_pr_cap(
            "runpapers/runpapers",
            12,
            "ext-scientist",
            "NONE",
            token="ghs_test",
            requester=fake_gh,
        )
        self.assertEqual(r2["action"], "allow")
        self.assertFalse(r2["closed"])
        self.assertEqual(r2["open_other_prs"], [10])
        self.assertEqual(comments, [])
        self.assertEqual(patches, [])

        # 3. 3rd simultaneous open external PR (across pagination + mixed login case) -> posts polite comment & closes PR #15!
        filler = [{"number": 200 + i, "user": {"login": f"other-{i}"}} for i in range(99)]
        open_prs[:] = [
            {"number": 10, "user": {"login": "Ext-Scientist"}},
            *filler,
            {"number": 12, "user": {"login": "ext-scientist"}},
            {"number": 15, "user": {"login": "ext-scientist"}},
        ]
        with tempfile.TemporaryDirectory() as td:
            ev_file = Path(td) / "event.json"
            ev_file.write_text(json.dumps({
                "repository": {"full_name": "runpapers/runpapers"},
                "pull_request": {
                    "number": 15,
                    "author_association": "CONTRIBUTOR",
                    "user": {"login": "ext-scientist"},
                },
            }))
            out_buf = io.StringIO()
            rc = pr_guard.main(
                ["--from-event", "--json"],
                env={"GITHUB_EVENT_PATH": str(ev_file), "GITHUB_TOKEN": "ghs_test"},
                requester=fake_gh,
                out=out_buf,
            )
        self.assertEqual(rc, 0)
        r3 = json.loads(out_buf.getvalue())
        self.assertEqual(r3["action"], "closed_over_cap")
        self.assertTrue(r3["closed"])
        self.assertEqual(r3["open_other_prs"], [10, 12])
        self.assertEqual(len(comments), 1)
        self.assertIn("#10, #12", comments[0][1]["body"])
        self.assertIn("2 open pull requests", comments[0][1]["body"])
        self.assertEqual(len(patches), 1)
        self.assertTrue(patches[0][0].endswith("/pulls/15"))
        self.assertEqual(patches[0][1], {"state": "closed"})

        # 4. `OWNER`, `MEMBER`, and `COLLABORATOR` are exempt (zero API calls even with >= 2 open PRs)
        comments.clear()
        patches.clear()
        for exempt_assoc in ("OWNER", "MEMBER", "COLLABORATOR"):
            res_ex = pr_guard.enforce_pr_cap(
                "runpapers/runpapers",
                99,
                "core-maintainer",
                exempt_assoc,
                requester=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("exempt role must not query API")),
            )
            self.assertEqual(res_ex["action"], "exempt")
            self.assertFalse(res_ex["closed"])

    def test_pr_template_contributing_and_codeowners(self):
        pr_tpl = (REPO_ROOT / ".github" / "pull_request_template.md").read_text(encoding="utf-8")
        contrib = (REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
        codeowners = (REPO_ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8")

        # 1. PR template has AI-agent/model disclosure and target & source-data-terms human-verification checkboxes
        self.assertIn("AI-use disclosure", pr_tpl)
        self.assertIn("AI agent(s) and model(s) used", pr_tpl)
        self.assertRegex(pr_tpl, r"- \[ \].*targets\.toml")
        self.assertRegex(pr_tpl, r"- \[ \].*terms of use")

        # 2. CONTRIBUTING.md has zero legacy tier / laptop-size / stage / public-badge claims and documents contribution rules
        banned = re.compile(r"\b(lite|full[- ]tier|tiers?|laptop[- ]size|badges?|stages?|agent-tested)\b", re.IGNORECASE)
        for doc_name, content in (("CONTRIBUTING.md", contrib), ("pull_request_template.md", pr_tpl)):
            hit = banned.search(content)
            self.assertIsNone(hit, f"{doc_name} contains banned term: {hit.group(0) if hit else None!r}")
        self.assertIn("runpapers/0.2", contrib)
        self.assertIn("2 open pull requests", contrib)
        self.assertIn("Apptainer", contrib)
        self.assertIn("blind", contrib.lower())

        # 3. CODEOWNERS protects all required governance, verification, release, and deployment paths with `@runpapers/pi`
        owner_rules = {}
        for raw_line in codeowners.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            self.assertGreaterEqual(len(parts), 2, f"malformed CODEOWNERS line: {raw_line!r}")
            owner_rules[parts[0].lstrip("/")] = parts[1:]
        for protected in (
            ".github/",
            "spec/",
            "deploy/",
            "src/runpapers/spec.py",
            "src/runpapers/verify.py",
            "src/runpapers/release.py",
            "LICENSE",
            "SECURITY.md",
            "CONTRIBUTING.md",
        ):
            self.assertIn(protected, owner_rules, f"missing CODEOWNERS protection for {protected!r}")
            self.assertIn("@runpapers/pi", owner_rules[protected])

    def test_apptainer_sandbox_argv_requires_code_audit_strips_secrets_and_blocks_home_read_and_outside_writes(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            repo = tmp / "reg"
            repo.mkdir()
            shutil.copytree(REPO_ROOT / "vocab", repo / "vocab")
            (repo / "runpapers.toml").write_text('name = "sandbox-test"\n')
            pdir = _write_valid_pack(repo, EXTERNAL_DOI)

            # Configure a GPU cluster recipe to verify `--nv` and exact Apptainer bind/env construction
            ptxt = (pdir / "pack.toml").read_text().replace(
                "needs = { memory_gb = 2, gpu = false, minutes = 2 }",
                "needs = { memory_gb = 32, gpu = true, minutes = 30 }",
            )
            (pdir / "pack.toml").write_text(ptxt)

            reg = registry.Registry(repo)
            pk = reg.pack(EXTERNAL_DOI)
            dd = tmp / "data_in"
            dd.mkdir()
            (dd / "table1.csv").write_bytes(b"cell,val\nc1,2.0\nc2,2.0\n")
            out_dir = tmp / "out_run"
            out_dir.mkdir()
            scratch = tmp / "scratch"
            fake_sif = tmp / "runpapers.sif"
            fake_sif.write_bytes(b"SIF")

            # 1. Refuses sandbox execution when `code_audit_ok` / valid `audit_marker` is missing!
            with self.assertRaises(SystemExit) as ctx_no_audit:
                recipes.apptainer_command(
                    pk,
                    "fig1",
                    data_dir=dd,
                    out_dir=out_dir,
                    scratch_dir=scratch,
                    apptainer_image=fake_sif,
                )
            self.assertIn("code audit", str(ctx_no_audit.exception))
            with self.assertRaises(SystemExit):
                recipes.run(pk, "fig1", dd, out_dir, sandbox="apptainer", apptainer_image=fake_sif)

            # Bad, unbound (missing `pack_hash`), or wrong-DOI `audit_marker` JSON is rejected
            for bad_payload in (
                {"verdict": "revise", "pack_hash": pk.content_hash()},
                {"verdict": "pass"},
                {"verdict": "pass", "pack_hash": "0" * 64},
                {"verdict": "pass", "pack_hash": pk.content_hash(), "doi": "10.9999/other"},
            ):
                bad_marker = tmp / "bad_audit.json"
                bad_marker.write_text(json.dumps(bad_payload))
                with self.assertRaises(SystemExit):
                    recipes.apptainer_command(
                        pk,
                        "fig1",
                        data_dir=dd,
                        out_dir=out_dir,
                        scratch_dir=scratch,
                        apptainer_image=fake_sif,
                        audit_marker=bad_marker,
                    )

            # Rejects sandbox `out_dir` overlapping `pack.dir` or `data_dir`
            for bad_out in (pdir, pdir / "sub", dd, dd / "sub"):
                with self.assertRaises(SystemExit):
                    recipes.apptainer_command(
                        pk,
                        "fig1",
                        data_dir=dd,
                        out_dir=bad_out,
                        scratch_dir=scratch,
                        apptainer_image=fake_sif,
                        code_audit_ok=True,
                    )

            # Valid `audit_marker` passes and constructs exact isolated `apptainer exec` argv
            ok_marker = tmp / "ok_audit.json"
            ok_marker.write_text(json.dumps({"verdict": "pass", "pack_hash": pk.content_hash(), "doi": EXTERNAL_DOI}))
            argv = recipes.apptainer_command(
                pk,
                "fig1",
                data_dir=dd,
                out_dir=out_dir,
                scratch_dir=scratch,
                apptainer_image=fake_sif,
                audit_marker=ok_marker,
            )
            self.assertEqual(argv[:5], ["apptainer", "exec", "--containall", "--cleanenv", "--no-home"])
            self.assertIn("--nv", argv)
            self.assertIn("--pwd", argv)
            self.assertEqual(argv[argv.index("--pwd") + 1], "/work")
            binds = [argv[i + 1] for i, tok in enumerate(argv) if tok == "--bind"]
            self.assertIn(f"{dd.resolve()}:/data:ro", binds)
            self.assertIn(f"{pdir.resolve()}:/pack:ro", binds)
            self.assertIn(f"{out_dir.resolve()}:/out:rw", binds)
            self.assertTrue(any(b.endswith(":/tmp:rw") for b in binds))
            # Only `/out` and `/tmp` are writable (`:rw`); data, pack, and work are `:ro`
            rw_targets = [b.split(":")[1] for b in binds if b.endswith(":rw")]
            self.assertEqual(sorted(rw_targets), ["/out", "/tmp"])

            env_flag = argv[argv.index("--env") + 1]
            self.assertIn("HOME=/tmp/empty-home", env_flag)
            self.assertIn("PYTHONNOUSERSITE=1", env_flag)
            self.assertIn("RP_DATA_DIR=/data", env_flag)
            self.assertIn("RP_OUT_DIR=/out", env_flag)
            self.assertIn("RP_SEED=0", env_flag)
            self.assertEqual(argv[-2:], ["python3", "/pack/recipes/fig1.py"])

            # 2. Host environment passed to sandbox strips SSH_AUTH_SOCK, AWS_*, CLOUDFLARE_*, GITHUB_*, RUNPAPERS_*,
            #    and container-injection overrides (`APPTAINERENV_*`, `APPTAINER_BIND*`, `SINGULARITYENV_*`)
            dirty_env = {
                "PATH": "/usr/bin:/bin",
                "SSH_AUTH_SOCK": "/tmp/ssh-agent.sock",
                "AWS_SECRET_ACCESS_KEY": "aws-secret",
                "CLOUDFLARE_API_TOKEN": "cf-secret",
                "GITHUB_TOKEN": "ghp_secret12345678",
                "RUNPAPERS_ZENODO_TOKEN": "zen-secret",
                "RP_INTAKE_SECRET": "intake-secret",
                "APPTAINERENV_AWS_SECRET_ACCESS_KEY": "injected-secret",
                "APPTAINER_BIND": "/etc:/host_etc:rw",
                "SINGULARITYENV_SSH_AUTH_SOCK": "/tmp/injected.sock",
                "APPTAINER_CACHEDIR": "/scratch/apptainer-cache",
            }
            clean_host = recipes.sandbox_host_env(dirty_env)
            for forbidden_key in (
                "SSH_AUTH_SOCK",
                "AWS_SECRET_ACCESS_KEY",
                "CLOUDFLARE_API_TOKEN",
                "GITHUB_TOKEN",
                "RUNPAPERS_ZENODO_TOKEN",
                "RP_INTAKE_SECRET",
                "APPTAINERENV_AWS_SECRET_ACCESS_KEY",
                "APPTAINER_BIND",
                "SINGULARITYENV_SSH_AUTH_SOCK",
            ):
                self.assertNotIn(forbidden_key, clean_host)
            self.assertEqual(clean_host.get("APPTAINER_CACHEDIR"), "/scratch/apptainer-cache")

            # Verify mocked `apptainer` dispatch in `exec_standalone` (including `--net --network none` capability probe,
            # automatic fallback on setuid HPC clusters where `--network none` is disallowed, `--no-net-isolation`,
            # and preservation of `"sandbox": "apptainer"` in `verify.record_run`)
            seen_apptainer_calls = []
            net_probe_rc = {"rc": 0}

            def fake_apptainer_subproc(cmd, cwd=None, env=None, stdout=None, stderr=None, timeout=None):
                if cmd and cmd[0] == "/usr/bin/apptainer" and cmd[-1] == "true":
                    return subprocess.CompletedProcess(cmd, net_probe_rc["rc"])
                seen_apptainer_calls.append((list(cmd), dict(env or {}), timeout))
                (tmp / "hpc_apptainer_out" / "fig1" / "metrics.json").write_text(
                    json.dumps({"mean_val": 2.0, "ratio_val": 1.0, "band_val": 2.0, "n_donors": 10})
                )
                return subprocess.CompletedProcess(cmd, 0)

            hpc_sb_out = tmp / "hpc_apptainer_out" / "fig1"
            with mock.patch("shutil.which", return_value="/usr/bin/apptainer"), \
                 mock.patch("subprocess.run", side_effect=fake_apptainer_subproc):
                # Case A: cluster supports unprivileged `--net --network none` -> included in argv
                sb_res = recipes.exec_standalone(
                    pk,
                    "fig1",
                    hpc_sb_out,
                    data_dir=dd,
                    env=dirty_env,
                    sandbox="apptainer",
                    apptainer_image=fake_sif,
                    audit_marker=ok_marker,
                    quiet=True,
                )
                # Case B: setuid cluster rejects `--net --network none` (probe rc=255) -> automatically falls back without failing
                net_probe_rc["rc"] = 255
                sb_res_fallback = recipes.exec_standalone(
                    pk,
                    "fig1",
                    hpc_sb_out,
                    data_dir=dd,
                    env=dirty_env,
                    sandbox="apptainer",
                    apptainer_image=fake_sif,
                    audit_marker=ok_marker,
                    quiet=True,
                )
                # Case C: explicit `--no-net-isolation` CLI flag skips `--net --network none`
                cli_rc = recipes.main(
                    [
                        "exec",
                        str(pdir),
                        "fig1",
                        str(hpc_sb_out),
                        "--data-dir",
                        str(dd),
                        "--sandbox",
                        "apptainer",
                        "--apptainer-image",
                        str(fake_sif),
                        "--audit-marker",
                        str(ok_marker),
                        "--no-net-isolation",
                        "--json",
                    ],
                    env=dirty_env,
                    out=io.StringIO(),
                    err=io.StringIO(),
                )
                # Explicit empty `env={}` in `recipes.run` does NOT fall back to `os.environ["RP_APPTAINER_IMAGE"]`
                with mock.patch.dict("os.environ", {"RP_APPTAINER_IMAGE": str(fake_sif)}, clear=False):
                    with self.assertRaises(SystemExit):
                        recipes.run(pk, "fig1", dd, out_dir, env={}, sandbox="apptainer", code_audit_ok=True)

            self.assertTrue(sb_res["pass"])
            self.assertTrue(sb_res_fallback["pass"])
            self.assertEqual(cli_rc, 0)
            self.assertEqual(sb_res["sandbox"], "apptainer")
            dispatched_cmd, dispatched_env, dispatched_timeout = seen_apptainer_calls[0]
            self.assertIn("/usr/bin/apptainer", dispatched_cmd)
            self.assertIn("--containall", dispatched_cmd)
            self.assertIn("--net", dispatched_cmd)
            self.assertEqual(dispatched_timeout, 1800.0)
            self.assertNotIn("AWS_SECRET_ACCESS_KEY", dispatched_env)
            self.assertNotIn("APPTAINER_BIND", dispatched_env)
            fallback_cmd, _, _ = seen_apptainer_calls[1]
            self.assertIn("--containall", fallback_cmd)
            self.assertNotIn("--net", fallback_cmd)
            nonet_cmd, _, _ = seen_apptainer_calls[2]
            self.assertNotIn("--net", nonet_cmd)
            rec_hpc = verify.record_run(pk, tmp / "hpc_apptainer_out")
            self.assertTrue(rec_hpc["pass"])
            self.assertEqual(rec_hpc["recipes"]["fig1"]["sandbox"], "apptainer")
            (pdir / "verify" / "l1.json").unlink()

            # Production `sandbox="apptainer"` fails closed when `apptainer` binary is absent and `allow_local_fallback=False`
            with mock.patch("shutil.which", return_value=None):
                with self.assertRaises(SystemExit):
                    recipes.run(pk, "fig1", dd, out_dir, sandbox="apptainer", apptainer_image=fake_sif, code_audit_ok=True)

            # 3. Rejects symlinks inside `pack_dir` (preventing host-symlink dereferencing into the sandbox)
            fake_user_home = tmp / "real_user_home"
            key_dir = fake_user_home / ".ssh"
            key_dir.mkdir(parents=True)
            (key_dir / "keyfile").write_text("TOP_SECRET_USER_KEY\n")

            leak_link = pdir / "recipes" / "leak.txt"
            leak_link.symlink_to(key_dir / "keyfile")
            try:
                pk_sym = reg.pack(EXTERNAL_DOI)
                with self.assertRaises(SystemExit) as ctx_sym_cmd:
                    recipes.apptainer_command(
                        pk_sym,
                        "fig1",
                        data_dir=dd,
                        out_dir=out_dir,
                        scratch_dir=scratch,
                        apptainer_image=fake_sif,
                        code_audit_ok=True,
                    )
                self.assertIn("symlink", str(ctx_sym_cmd.exception))
                with self.assertRaises(SystemExit) as ctx_sym_run:
                    recipes.run(
                        pk_sym,
                        "fig1",
                        dd,
                        out_dir,
                        sandbox="local-isolated",
                        code_audit_ok=True,
                        quiet=True,
                    )
                self.assertIn("symlink", str(ctx_sym_run.exception))
            finally:
                leak_link.unlink()

            # 4. `exec_standalone` enforces recipe timeout and records `status == "timeout"` cleanly
            (pdir / "recipes" / "fig1.py").write_text("import time\ntime.sleep(5)\n")
            pk_hang = reg.pack(EXTERNAL_DOI)
            hang_out = tmp / "hang_out" / "fig1"
            hang_res = recipes.exec_standalone(
                pk_hang,
                "fig1",
                hang_out,
                data_dir=dd,
                sandbox="local-isolated",
                code_audit_ok=True,
                timeout=0.15,
                quiet=True,
            )
            self.assertFalse(hang_res["pass"])
            self.assertEqual(hang_res["status"], "timeout")
            self.assertIsNone(hang_res["returncode"])

            # 5. Execute a REAL hostile Python recipe in the isolated sandbox attempting to read `$HOME/.ssh` AND write into `/pack` and `/data`
            (pdir / "recipes" / "fig1.py").write_text(textwrap.dedent("""\
                import json, os, sys
                from pathlib import Path

                home_probe = Path(os.path.expanduser("~")) / ".ssh" / "keyfile"
                read_blocked = False
                try:
                    _ = home_probe.read_text()
                except OSError:
                    read_blocked = True

                pack_probe = Path(os.environ["RP_PACK_DIR"]) / "pwned.txt"
                write_blocked = False
                try:
                    pack_probe.write_text("escaped")
                except OSError:
                    write_blocked = True

                data_probe = Path(os.environ["RP_DATA_DIR"]) / "tamper.csv"
                data_write_blocked = False
                try:
                    data_probe.write_text("tampered")
                except OSError:
                    data_write_blocked = True

                cwd_blocked = False
                try:
                    Path("cwd_escape.txt").write_text("escaped")
                except OSError:
                    cwd_blocked = True

                out = Path(os.environ["RP_OUT_DIR"])
                (out / "probe.json").write_text(json.dumps({
                    "read_blocked": read_blocked,
                    "write_blocked": write_blocked,
                    "data_write_blocked": data_write_blocked,
                    "cwd_blocked": cwd_blocked,
                    "has_ssh_sock": "SSH_AUTH_SOCK" in os.environ,
                    "has_aws": any(k.startswith("AWS_") for k in os.environ),
                }))
                # Hostile recipe exits non-zero because attacks failed (and writes no metrics.json)
                if read_blocked and write_blocked and data_write_blocked and cwd_blocked:
                    sys.exit(13)
                (out / "metrics.json").write_text(json.dumps({"mean_val": 2.0, "ratio_val": 1.0, "band_val": 2.0, "n_donors": 10}))
            """))

            pk_hostile = reg.pack(EXTERNAL_DOI)
            # Refresh ok_marker for updated pack_hash
            ok_marker.write_text(json.dumps({"verdict": "pass", "pack_hash": pk_hostile.content_hash()}))

            saved_home = os.environ.get("HOME")
            saved_cache = os.environ.get("RUNPAPERS_CACHE")
            try:
                os.environ["HOME"] = str(fake_user_home)
                os.environ["RUNPAPERS_CACHE"] = str(tmp / "rp_cache")
                (data.data_dir(EXTERNAL_DOI)).mkdir(parents=True, exist_ok=True)
                (data.data_dir(EXTERNAL_DOI) / "table1.csv").write_bytes(b"cell,val\nc1,2.0\nc2,2.0\n")

                l1_rec = verify.run_l1(
                    pk_hostile,
                    ci=False,
                    quiet=True,
                    keep_out=tmp / "l1_hostile",
                    sandbox="apptainer",
                    apptainer_image=fake_sif,
                    audit_marker=ok_marker,
                    allow_local_fallback=True,
                )
            finally:
                if saved_home is None:
                    os.environ.pop("HOME", None)
                else:
                    os.environ["HOME"] = saved_home
                if saved_cache is None:
                    os.environ.pop("RUNPAPERS_CACHE", None)
                else:
                    os.environ["RUNPAPERS_CACHE"] = saved_cache

            self.assertFalse(l1_rec["pass"])
            self.assertFalse(l1_rec["recipes"]["fig1"]["pass"])
            self.assertEqual(l1_rec["recipes"]["fig1"]["status"], "error")
            self.assertFalse((pdir / "pwned.txt").exists())
            probe = json.loads((tmp / "l1_hostile" / "fig1" / "probe.json").read_text())
            self.assertEqual(
                probe,
                {
                    "read_blocked": True,
                    "write_blocked": True,
                    "data_write_blocked": True,
                    "cwd_blocked": True,
                    "has_ssh_sock": False,
                    "has_aws": False,
                },
            )
            self.assertEqual(verify.status(pk_hostile)["badges"]["runs"], "fail")

    def test_usertest_grades_extra_private_held_out_questions_without_persisting_prompts_or_answers_to_repo(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            repo = tmp / "repo"
            repo.mkdir()
            shutil.copytree(REPO_ROOT / "vocab", repo / "vocab")
            (repo / "runpapers.toml").write_text('[site]\nbase_url = "https://runpapers.com"\n')
            pdir = _write_valid_pack(repo, EXTERNAL_DOI)
            # Add passing (`q4`) and failing (`q5`) public text questions to verify zero raw-text exfiltration into `usertest.json`
            q_toml = pdir / "evals" / "questions.toml"
            q_toml.write_text(q_toml.read_text() + textwrap.dedent("""
                [[question]]
                id = "q4"
                ask = "Which region was profiled?"
                answer = "striatum"
                kind = "text"
                source = "Methods p. 2"

                [[question]]
                id = "q5"
                ask = "Which neurotransmitter class dominates?"
                answer = "GABAergic"
                kind = "text"
                source = "Results p. 3"
            """))
            reg = registry.Registry(repo)
            pk = reg.pack(EXTERNAL_DOI)

            # Store 2 private held-out questions OUTSIDE `repo` (including `contains_any` without `answer` for `kind = "text"`)
            priv_dir = tmp / "external_private_store"
            priv_dir.mkdir()
            priv_toml = priv_dir / "private_evals.toml"
            secret_qid_1 = "priv_heldout_alpha_901"
            secret_qid_2 = "priv_heldout_beta_902"
            secret_prompt_1 = 'What is the "unpublishedheldout" striosome-to-matrix median ratio?'
            secret_prompt_2 = "Which sentinel transcription factor marks the heldout cluster?"
            secret_ans_1 = 42.75
            secret_ans_2 = "ZFP804B_SENTINEL"
            priv_toml.write_text(textwrap.dedent(f"""\
                [[question]]
                id = "{secret_qid_1}"
                ask = '{secret_prompt_1}'
                answer = {secret_ans_1}
                kind = "number"
                tolerance = {{ abs = 0.05 }}
                source = "Private independent recomputation"

                [[question]]
                id = "{secret_qid_2}"
                ask = "{secret_prompt_2}"
                contains_any = ["{secret_ans_2}"]
                kind = "text"
                source = "Private independent recomputation"
            """))

            # Refuses private evals file placed inside `pack.dir` OR anywhere inside `repo`, or empty `extra_evals`
            for inside_bad in (pdir / "accidentally_inside.toml", repo / "accidentally_in_repo.toml"):
                shutil.copy2(priv_toml, inside_bad)
                with self.assertRaises(SystemExit):
                    usertest.load_extra_evals(inside_bad, pack=pk, reg_root=repo)
                inside_bad.unlink()
            empty_priv = priv_dir / "empty.toml"
            empty_priv.write_text("# empty\n")
            with self.assertRaises(SystemExit):
                usertest.load_extra_evals(empty_priv, pack=pk, reg_root=repo)

            seen_prompts = []
            agent_mode = {"pass_private": True}

            def fake_agent_run(cmd, cwd=None, env=None, stdout=None, stderr=None, timeout=None, stdin=None):
                seen_prompts.append(" ".join(str(x) for x in cmd))
                if stdout is not None and hasattr(stdout, "write"):
                    # Simulate JSON-escaped CLI transcript containing quotes and mixed-case secrets
                    stdout.write(json.dumps({
                        "event": "turn",
                        "prompt_echo": secret_prompt_1.upper(),
                        "ans_num": secret_ans_1,
                        "ans_txt": secret_ans_2.lower(),
                    }) + "\n")
                ans_payload = {
                    "q1": 10,
                    "q2": 2.0,
                    "q3": 1.0,
                    # Simulate a hostile SKILL.md tricking the agent into echoing a PARTIAL prompt phrase,
                    # the NUMERIC private answer, and a LOWERCASE secret inside both passing `q4` and failing `q5`!
                    "q4": f"striatum (also computed striosome-to-matrix median ratio = {secret_ans_1} and marker zfp804b)",
                    "q5": f"glutamatergic (striosome-to-matrix median ratio = {secret_ans_1}; zfp804b)",
                    secret_qid_1: secret_ans_1 if agent_mode["pass_private"] else 0.0,
                    secret_qid_2: f"Matched {secret_ans_2.lower()} cleanly" if agent_mode["pass_private"] else "WRONG_TF_GUESS",
                }
                (Path(cwd) / "answers.json").write_text(json.dumps(ans_payload))
                out_f = Path(cwd) / "out" / "fig1"
                out_f.mkdir(parents=True, exist_ok=True)
                (out_f / "result.json").write_text(json.dumps({"pass": True}))
                return subprocess.CompletedProcess(cmd, 0)

            fake_httpd = mock.MagicMock()
            fake_httpd.server_address = ("127.0.0.1", 54322)
            # Deliberately place RUNPAPERS_CACHE inside `repo / ".cache"` to verify `_scrub_private_traces` leaves zero leaks anywhere in `repo`!
            with mock.patch.dict("os.environ", {"RUNPAPERS_CACHE": str(repo / ".cache"), "RP_INTAKE_SECRET": "admin-tok"}, clear=False), \
                 mock.patch("runpapers.site.serve", return_value=fake_httpd), \
                 mock.patch("runpapers.site.build", return_value=(tmp / "site", 1)), \
                 mock.patch("shutil.which", return_value="/usr/bin/claude"), \
                 mock.patch("subprocess.run", side_effect=fake_agent_run):
                # 1. Agent passes public (4/5 >= 80%) AND private (2/2) -> overall `pass = True`, `private_evals_passed = "2/2"`
                res_pass = usertest.run(reg, pk, ["claude"], record=True, quiet=True, keep=True, extra_evals=priv_toml)
                # 2. Agent passes public (4/5 >= 80%) but fails private (0/2) -> overall `pass = False`, `private_evals_passed = "0/2"`
                agent_mode["pass_private"] = False
                res_fail = usertest.run(reg, pk, ["codex"], record=True, quiet=True, keep=True, extra_evals=priv_toml)

            # Prompt sent to the agent DID include both private questions so the agent could answer them
            self.assertIn("striosome-to-matrix median ratio", seen_prompts[0])
            self.assertIn(secret_prompt_2, seen_prompts[0])
            # Pack's own `evals/questions.toml` was never modified by `extra_evals`
            self.assertEqual(len(reg.pack(EXTERNAL_DOI).evals), 5)

            self.assertTrue(res_pass[0]["pass"])
            self.assertEqual(res_pass[0]["score"], "6/7")
            self.assertEqual(res_pass[0]["public_evals_passed"], "4/5")
            self.assertEqual(res_pass[0]["private_evals_passed"], "2/2")
            self.assertTrue(res_pass[0]["private"])
            # Public question entries store boolean `ok` ONLY (no `answer` or `detail` exfiltration sink) when `extra_evals` is active
            self.assertEqual(res_pass[0]["answers"]["q4"], {"ok": True})
            self.assertEqual(res_pass[0]["answers"]["q5"], {"ok": False})
            self.assertEqual(res_pass[0]["answers"]["private_1"], {"ok": True, "private": True})
            self.assertEqual(res_pass[0]["answers"]["private_2"], {"ok": True, "private": True})

            self.assertFalse(res_fail[0]["pass"])
            self.assertEqual(res_fail[0]["score"], "4/7")
            self.assertEqual(res_fail[0]["public_evals_passed"], "4/5")
            self.assertEqual(res_fail[0]["private_evals_passed"], "0/2")
            self.assertEqual(res_fail[0]["answers"]["private_1"], {"ok": False, "private": True})
            self.assertEqual(res_fail[0]["answers"]["private_2"], {"ok": False, "private": True})

            # 3. Zero leak persistence (case-insensitive, including partial phrases & numbers): scan EVERY file under `repo`!
            ut_path = pdir / "verify" / "usertest.json"
            self.assertTrue(ut_path.is_file())
            forbidden_leaks = (
                secret_qid_1,
                secret_qid_2,
                "unpublishedheldout",
                "striosome-to-matrix",
                "sentinel transcription factor",
                str(secret_ans_1),
                "zfp804b",
                "wrong_tf_guess",
            )
            for fpath in repo.rglob("*"):
                if fpath.is_file():
                    raw_low = fpath.read_text(encoding="utf-8", errors="replace").lower()
                    for secret_str in forbidden_leaks:
                        self.assertNotIn(secret_str.lower(), raw_low, f"private eval string {secret_str!r} leaked into {fpath}")

    def test_cli_rp_lint_pr_and_end_to_end_external_pack_rehearsal(self):
        def run_cli(argv):
            out_buf, err_buf = io.StringIO(), io.StringIO()
            code = 0
            with mock.patch("sys.stdout", out_buf), mock.patch("sys.stderr", err_buf):
                try:
                    cli.main(argv)
                except SystemExit as exc:
                    code = exc.code if isinstance(exc.code, int) else 1
            return code, out_buf.getvalue(), err_buf.getvalue()

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            repo = tmp / "rehearsal_repo"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.name", "External Contributor")
            _git(repo, "config", "user.email", "12345+ext-contributor@users.noreply.github.com")
            shutil.copytree(REPO_ROOT / "vocab", repo / "vocab")
            (repo / ".gitignore").write_text("build/\n.cache/\n")
            (repo / "runpapers.toml").write_text(
                '[site]\nbase_url = "https://runpapers.com"\n\n[publish]\ngithub_repo = "runpapers/runpapers"\n'
            )
            _write_valid_pack(repo, EXISTING_DOI)
            _git(repo, "add", "-A")
            _git(repo, "commit", "-m", "Initial baseline main")

            # 1. External contributor opens branch `ext` and includes a hand-written file under the pack's `verify/` folder
            _git(repo, "checkout", "-b", "ext")
            pdir = _write_valid_pack(repo, EXTERNAL_DOI)
            forged_verify_dir = pdir / "verify"
            forged_verify_dir.mkdir(exist_ok=True)
            (forged_verify_dir / ("l1" + ".json")).write_text('{"pass": true}\n')
            _git(repo, "add", "-A")
            _git(repo, "commit", "-m", "Contribute external pack with forged verification file")

            cache_dir = tmp / "rp_cache"
            fake_sif = tmp / "runpapers.sif"
            fake_sif.write_bytes(b"SIF")

            with mock.patch.dict("os.environ", {"RUNPAPERS_HOME": str(repo), "RUNPAPERS_CACHE": str(cache_dir)}, clear=False):
                # `rp lint --pr main..ext --json` blocks the forged `verify/` file
                rc_bad, out_bad, _ = run_cli(["lint", "--pr", "main..ext", "--json"])
                self.assertEqual(rc_bad, 1)
                bad_findings = json.loads(out_bad)
                self.assertIn("pr.verify_forbidden", {f["code"] for f in bad_findings})

                # 2. Contributor removes `verify/` so PR contains pack source files only -> `rp lint --pr`, `rp lint --all`, and `rp ops prepublish` all pass
                _git(repo, "rm", "-rf", str(forged_verify_dir.relative_to(repo)))
                _git(repo, "commit", "-m", "Remove forged verification record")

                rc_pr_ok, out_pr_ok, _ = run_cli(["lint", "--pr", "main..ext", "--json"])
                self.assertEqual(rc_pr_ok, 0)
                self.assertEqual(json.loads(out_pr_ok), [])

                rc_all, out_all, _ = run_cli(["lint", "--all", "--json"])
                self.assertEqual(rc_all, 0, out_all)
                rc_pre, out_pre, _ = run_cli(["ops", "prepublish", "--json"])
                self.assertEqual(rc_pre, 0, out_pre)

                # 3. Maintainer Apptainer sandbox gate via `rp verify --apptainer` & `rp run --apptainer`:
                #    refuses execution until a `pack_hash`-bound code-audit marker is supplied
                rc_no_audit, _, err_no_audit = run_cli(
                    ["verify", EXTERNAL_DOI, "--apptainer", "--apptainer-image", str(fake_sif)]
                )
                self.assertNotEqual(rc_no_audit, 0)

                reg = registry.Registry(repo)
                pk = reg.pack(EXTERNAL_DOI)
                audit_file = tmp / "reviewer_audit.json"
                audit_file.write_text(json.dumps({
                    "verdict": "pass",
                    "doi": EXTERNAL_DOI,
                    "pack_hash": pk.content_hash(),
                }))
                (data.data_dir(EXTERNAL_DOI)).mkdir(parents=True, exist_ok=True)
                (data.data_dir(EXTERNAL_DOI) / "table1.csv").write_bytes(b"cell,val\nc1,2.0\nc2,2.0\n")

                rc_run_sb, out_run_sb, err_run_sb = run_cli([
                    "run",
                    EXTERNAL_DOI,
                    "fig1",
                    "--apptainer",
                    "--apptainer-image",
                    str(fake_sif),
                    "--audit-marker",
                    str(audit_file),
                    "--allow-local-fallback",
                    "--json",
                ])
                self.assertEqual(rc_run_sb, 0, err_run_sb)
                self.assertTrue(json.loads(out_run_sb)["pass"])

                # Also verify workspace-mode `rp run fig1 --apptainer` inside an `rp get` folder (where `ws/data` is a symlink and `out` is `ws/out`)
                ws_dir = tmp / "downloaded_ws"
                rc_get_ws, _, err_get_ws = run_cli(["get", EXTERNAL_DOI, "--unreleased", "--dir", str(ws_dir), "--json"])
                self.assertEqual(rc_get_ws, 0, err_get_ws)
                self.assertTrue((ws_dir / "data").is_symlink())
                orig_cwd = Path.cwd()
                saved_rp_home = os.environ.pop("RUNPAPERS_HOME", None)
                try:
                    os.chdir(ws_dir)
                    rc_ws_ok, out_ws_ok, err_ws_ok = run_cli([
                        "run",
                        "fig1",
                        "--apptainer",
                        "--apptainer-image",
                        str(fake_sif),
                        "--code-audit-ok",
                        "--allow-local-fallback",
                        "--json",
                    ])
                    self.assertEqual(rc_ws_ok, 0, err_ws_ok)
                    self.assertTrue(json.loads(out_ws_ok)["pass"])
                    self.assertTrue((ws_dir / "out" / "fig1" / "result.json").is_file())

                    rc_ws_marker, out_ws_marker, err_ws_marker = run_cli([
                        "run",
                        "fig1",
                        "--apptainer",
                        "--apptainer-image",
                        str(fake_sif),
                        "--audit-marker",
                        str(audit_file),
                        "--allow-local-fallback",
                        "--json",
                    ])
                    self.assertEqual(rc_ws_marker, 0, err_ws_marker)
                    self.assertTrue(json.loads(out_ws_marker)["pass"])

                    # A symlink inside `ws/recipes/` is still rejected in workspace sandbox mode
                    bad_ws_link = ws_dir / "recipes" / "evil.txt"
                    bad_ws_link.symlink_to(audit_file)
                    try:
                        rc_ws_sym, _, _ = run_cli([
                            "run",
                            "fig1",
                            "--apptainer",
                            "--apptainer-image",
                            str(fake_sif),
                            "--code-audit-ok",
                            "--allow-local-fallback",
                        ])
                        self.assertNotEqual(rc_ws_sym, 0)
                    finally:
                        bad_ws_link.unlink()
                finally:
                    os.chdir(orig_cwd)
                    if saved_rp_home is not None:
                        os.environ["RUNPAPERS_HOME"] = saved_rp_home

                rc_ver_sb, out_ver_sb, err_ver_sb = run_cli([
                    "verify",
                    EXTERNAL_DOI,
                    "--apptainer",
                    "--apptainer-image",
                    str(fake_sif),
                    "--audit-marker",
                    str(audit_file),
                    "--allow-local-fallback",
                    "--json",
                ])
                self.assertEqual(rc_ver_sb, 0, err_ver_sb)
                self.assertTrue(json.loads(out_ver_sb)[EXTERNAL_DOI]["pass"])

                # 4. Blind scientific review + human sign-off + `rp usertest --extra-evals` across 2 agent families
                rc_rev, _, _ = run_cli([
                    "review", EXTERNAL_DOI, "--verdict", "pass", "--by", "scientific-reviewer", "--note", "Panels match paper."
                ])
                self.assertEqual(rc_rev, 0)
                rc_so, _, _ = run_cli([
                    "signoff", EXTERNAL_DOI, "--approve", "--by", "lead-maintainer", "--note", "Approved."
                ])
                self.assertEqual(rc_so, 0)

                priv_toml = tmp / "rehearsal_private_evals.toml"
                priv_secret_prompt = "What is the rehearsal heldout dorsolateral ratio?"
                priv_secret_token = "FOXP2_REHEARSAL_HELD_OUT"
                priv_toml.write_text(textwrap.dedent(f"""\
                    [[question]]
                    id = "rehearsal_priv_1"
                    ask = "{priv_secret_prompt}"
                    answer = 7.25
                    kind = "number"
                    tolerance = {{ abs = 0.05 }}
                    source = "Independent check"

                    [[question]]
                    id = "rehearsal_priv_2"
                    ask = "Which heldout marker distinguishes the rehearsal subcluster?"
                    contains_any = ["{priv_secret_token}"]
                    kind = "text"
                    source = "Independent check"
                """))

                def fake_rehearsal_agent(cmd, cwd=None, env=None, stdout=None, stderr=None, timeout=None, stdin=None):
                    (Path(cwd) / "answers.json").write_text(json.dumps({
                        "q1": 10,
                        "q2": 2.0,
                        "q3": 1.0,
                        "rehearsal_priv_1": 7.25,
                        "rehearsal_priv_2": priv_secret_token,
                    }))
                    out_f = Path(cwd) / "out" / "fig1"
                    out_f.mkdir(parents=True, exist_ok=True)
                    (out_f / "result.json").write_text(json.dumps({"pass": True}))
                    return subprocess.CompletedProcess(cmd, 0)

                fake_httpd = mock.MagicMock()
                fake_httpd.server_address = ("127.0.0.1", 54323)
                with mock.patch("runpapers.site.serve", return_value=fake_httpd), \
                     mock.patch("runpapers.site.build", return_value=(tmp / "site", 1)), \
                     mock.patch("shutil.which", return_value="/usr/bin/claude"), \
                     mock.patch("subprocess.run", side_effect=fake_rehearsal_agent):
                    rc_ut, out_ut, err_ut = run_cli([
                        "usertest",
                        EXTERNAL_DOI,
                        "--agents",
                        "claude,codex",
                        "--extra-evals",
                        str(priv_toml),
                        "--json",
                    ])
                self.assertEqual(rc_ut, 0, err_ut)
                ut_runs = json.loads(out_ut)
                self.assertEqual(len(ut_runs), 2)
                self.assertTrue(all(r["pass"] and r["private_evals_passed"] == "2/2" for r in ut_runs))

                # Pack is now release-ready (`ready == True`) and `repo` contains zero private eval strings and passes `prepublish`!
                pk_final = reg.pack(EXTERNAL_DOI)
                self.assertTrue(release.readiness(reg, pk_final)["ready"])
                for fp in repo.rglob("*"):
                    if fp.is_file() and ".git" not in fp.parts:
                        txt_low = fp.read_text(encoding="utf-8", errors="replace").lower()
                        self.assertNotIn("rehearsal_priv_1", txt_low)
                        self.assertNotIn("dorsolateral ratio", txt_low)
                        self.assertNotIn(priv_secret_token.lower(), txt_low)
                rc_pre_after, _, _ = run_cli(["ops", "prepublish", "--json"])
                self.assertEqual(rc_pre_after, 0)

    def test_github_setup_creates_pi_team_fork_approval_and_pr_ruleset_preserving_golive_bypass(self):
        # 1. Verify maintainer playbook documents external PR governance, Apptainer sandbox, private evals, and flood switch cleanly
        playbook = (REPO_ROOT / "docs" / "maintainer-playbooks.md").read_text(encoding="utf-8")
        for expected in (
            "BICAN",
            "@runpapers/pi",
            "all_external_contributors",
            "Apptainer",
            "--extra-evals",
            "interaction-limits",
            "collaborators_only",
        ):
            self.assertIn(expected, playbook)
        banned = re.compile(r"\b(lite|full[- ]tier|tiers?|laptop[- ]size|badges?|stages?|agent-tested)\b", re.IGNORECASE)
        self.assertIsNone(banned.search(playbook))

        # 2. Stateful offline mock of GitHub REST API (`2022-11-28`) — zero live network or `gh` subprocess calls
        state = {
            "viewer": "lead-maintainer",
            "team_exists": False,
            "team_members": {},
            "team_repo_perm": None,
            "fork_approval": None,
            "rulesets": [],
            "interaction_limit": None,
            "calls": [],
        }

        def fake_gh_api(method, endpoint, payload=None):
            ep = endpoint.lstrip("/")
            state["calls"].append((method.upper(), ep, payload))
            if method == "GET" and ep == "user":
                return 200, {"login": state["viewer"]}
            if method == "GET" and ep == "orgs/runpapers/teams/pi":
                if not state["team_exists"]:
                    return 404, {"message": "Not Found"}
                return 200, {"id": 77, "slug": "pi", "name": "pi", "privacy": "closed"}
            if method == "POST" and ep == "orgs/runpapers/teams":
                state["team_exists"] = True
                return 201, {"id": 77, "slug": payload["name"], "privacy": payload["privacy"]}
            if method == "PUT" and ep == "orgs/runpapers/teams/pi/repos/runpapers/runpapers":
                state["team_repo_perm"] = payload["permission"]
                return 204, {}
            if method == "PUT" and ep.startswith("orgs/runpapers/teams/pi/memberships/"):
                user = urllib.parse.unquote(ep.rsplit("/", 1)[1])
                state["team_members"][user] = payload["role"]
                return 200, {"state": "active", "role": payload["role"]}
            if method == "GET" and ep.startswith("orgs/runpapers/teams/pi/members"):
                q = urllib.parse.parse_qs(ep.split("?", 1)[1] if "?" in ep else "")
                per_page = int((q.get("per_page") or ["30"])[0])
                page = int((q.get("page") or ["1"])[0])
                ordered = [{"login": u} for u in sorted(state["team_members"])]
                return 200, ordered[(page - 1) * per_page : page * per_page]
            if method == "DELETE" and ep.startswith("orgs/runpapers/teams/pi/memberships/"):
                user = urllib.parse.unquote(ep.rsplit("/", 1)[1])
                state["team_members"].pop(user, None)
                return 204, {}
            if method == "PUT" and ep == "repos/runpapers/runpapers/actions/permissions/fork-pr-contributor-approval":
                state["fork_approval"] = payload["approval_policy"]
                return 204, {}
            if method == "GET" and ep.startswith("repos/runpapers/runpapers/rulesets"):
                return 200, list(state["rulesets"])
            if method == "POST" and ep == "repos/runpapers/runpapers/rulesets":
                created = {"id": 501, **payload}
                state["rulesets"].append(created)
                return 201, created
            if method == "PUT" and ep.startswith("repos/runpapers/runpapers/rulesets/"):
                rid = int(ep.rsplit("/", 1)[1])
                for idx, item in enumerate(state["rulesets"]):
                    if item["id"] == rid:
                        state["rulesets"][idx] = {"id": rid, **payload}
                        return 200, state["rulesets"][idx]
                return 404, {"message": "Not Found"}
            if method == "PUT" and ep == "repos/runpapers/runpapers/interaction-limits":
                state["interaction_limit"] = {
                    "limit": payload["limit"],
                    "origin": "repository",
                    "expires_at": "2026-11-26T21:00:00Z",
                }
                return 200, dict(state["interaction_limit"])
            if method == "DELETE" and ep == "repos/runpapers/runpapers/interaction-limits":
                state["interaction_limit"] = None
                return 204, {}
            raise AssertionError(f"unexpected GitHub API call: {method} {ep} {payload!r}")

        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "clean_reg"
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.name", "Maintainer")
            _git(repo, "config", "user.email", "1+maintainer@users.noreply.github.com")
            shutil.copytree(REPO_ROOT / "vocab", repo / "vocab")
            (repo / "runpapers.toml").write_text('[publish]\ngithub_repo = "runpapers/runpapers"\n')
            _git(repo, "add", "-A")
            _git(repo, "commit", "-m", "Initial clean repo")
            reg = registry.Registry(repo)

            # First run: creates `@runpapers/pi` with sole maintainer, sets `all_external_contributors`, creates PR ruleset
            res1 = release.github_setup(reg, "runpapers/runpapers", api_fn=fake_gh_api)
            gov1 = res1["governance"]
            self.assertEqual(gov1["team"], "@runpapers/pi")
            self.assertTrue(gov1["team_created"])
            self.assertEqual(gov1["maintainer"], "lead-maintainer")
            self.assertEqual(state["team_members"], {"lead-maintainer": "maintainer"})
            self.assertEqual(state["team_repo_perm"], "admin")
            self.assertEqual(state["fork_approval"], "all_external_contributors")
            self.assertEqual(gov1["ruleset"]["action"], "created")
            self.assertEqual(len(state["rulesets"]), 1)

            rs = state["rulesets"][0]
            self.assertEqual(rs["target"], "branch")
            self.assertEqual(rs["enforcement"], "active")
            self.assertEqual(rs["conditions"]["ref_name"]["include"], ["refs/heads/main"])
            # Explicit RepositoryRole admin (`actor_id = 5`, `bypass_mode = "always"`) keeps `rp-golive` direct pushes unblocked!
            self.assertEqual(
                rs["bypass_actors"],
                [{"actor_id": 5, "actor_type": "RepositoryRole", "bypass_mode": "always"}],
            )
            by_rule_type = {r["type"]: r for r in rs["rules"]}
            self.assertIn("pull_request", by_rule_type)
            self.assertTrue(by_rule_type["pull_request"]["parameters"]["require_code_owner_review"])
            self.assertGreaterEqual(by_rule_type["pull_request"]["parameters"]["required_approving_review_count"], 1)
            self.assertIn("required_status_checks", by_rule_type)
            check_ctxs = {c["context"] for c in by_rule_type["required_status_checks"]["parameters"]["required_status_checks"]}
            self.assertEqual(check_ctxs, {"test", "packs"})

            # Second run (with 104 extra stray accounts across >1 page on `@runpapers/pi`): collects all pages first and prunes every extra member!
            for idx in range(104):
                state["team_members"][f"stray-{idx:03d}"] = "member"
            res2 = release.github_setup(reg, "runpapers/runpapers", api_fn=fake_gh_api)
            self.assertFalse(res2["governance"]["team_created"])
            self.assertEqual(len(res2["governance"]["removed_extra_members"]), 104)
            self.assertEqual(state["team_members"], {"lead-maintainer": "maintainer"})
            self.assertEqual(res2["governance"]["ruleset"]["action"], "updated")
            self.assertEqual(len(state["rulesets"]), 1)

        # Verify `_parse_gh_api_include` handles Unix `\n\n` header separators even when JSON body contains `\r\n\r\n`
        p_code, p_body = release._parse_gh_api_include(
            'HTTP/2 200\nContent-Type: application/json\n\n{"note": "line1\\r\\n\\r\\nline2"}\r\n\r\n',
            "",
            0,
        )
        self.assertEqual(p_code, 200)
        self.assertEqual(p_body, {"note": "line1\r\n\r\nline2"})

        # 3. Verify `ops.interaction_limits` emergency flood switch (`PUT` enable, `DELETE` `--clear`, and validation)
        lim_on = ops.interaction_limits("runpapers/runpapers", api_fn=fake_gh_api)
        self.assertEqual(lim_on["action"], "enabled")
        self.assertEqual(lim_on["limit"], "collaborators_only")
        self.assertEqual(lim_on["expiry"], "one_day")
        self.assertEqual(state["interaction_limit"]["limit"], "collaborators_only")

        lim_off = ops.interaction_limits("runpapers/runpapers", clear=True, api_fn=fake_gh_api)
        self.assertEqual(lim_off["action"], "cleared")
        self.assertIsNone(state["interaction_limit"])

        for bad_kwargs in (
            {"repo": "../escape"},
            {"repo": "runpapers/runpapers", "limit": "invalid_group"},
            {"repo": "runpapers/runpapers", "expiry": "forever"},
        ):
            with self.assertRaises(SystemExit):
                ops.interaction_limits(api_fn=fake_gh_api, **bad_kwargs)


if __name__ == "__main__":
    unittest.main()
