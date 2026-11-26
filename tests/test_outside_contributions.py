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
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
import urllib.parse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from runpapers import ids, pr_guard, spec  # noqa: E402


EXISTING_DOI = "10.9999/existing.2026.001"
EXTERNAL_DOI = "10.9999/external.2026.002"


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _write_valid_pack(repo_root, doi, *, abs_tol=0.01, rel_tol=0.02, rng_lo=1.8, rng_hi=2.2):
    pdir = repo_root / "papers" / ids.doi_relpath(doi)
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

            # 3. Large files (> 2 MB), binary/data/image extensions, and symlinks under `papers/` fail
            _git(repo, "checkout", "-q", "-b", "pr-large-and-bin", "main")
            (existing_dir / "big_notes.txt").write_bytes(b"a" * 2_000_050)
            (existing_dir / "mini.h5ad").write_bytes(b"HDF5stub")
            (existing_dir / "crop.PNG").write_bytes(b"\x89PNG")
            (existing_dir / "escape_link.md").symlink_to("/etc/hosts")
            _git(repo, "add", "-f", ".")
            _git(repo, "commit", "-q", "-m", "add >2MB file, binary/image files, and symlink")
            codes_files = {code for _, code, _ in spec.lint_pr(repo, "main..pr-large-and-bin")}
            self.assertIn("pr.file_too_large", codes_files)
            self.assertIn("pr.data_or_image_in_pack", codes_files)
            self.assertIn("pr.symlink_or_submodule", codes_files)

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
            "rp lint --all",
            "runpapers.spec --pr",
            "rp ops prepublish",
            "verify.run_l1",
        ):
            self.assertIn(required_step, val_text)

        # 2. `pr-cap.yml`: triggers on `pull_request_target: types: [opened, reopened]` and NEVER checks out PR head ref/sha
        cap_text = cap_path.read_text(encoding="utf-8")
        self.assertIn("pull_request_target:", cap_text)
        self.assertIn("opened", cap_text)
        self.assertIn("reopened", cap_text)
        self.assertIn("ref: ${{ github.event.repository.default_branch }}", cap_text)
        self.assertNotIn("pull_request.head", cap_text)
        self.assertNotIn("refs/pull/", cap_text)
        self.assertNotIn("pull_request.title", cap_text)
        self.assertNotIn("pull_request.body", cap_text)
        self.assertIn("python3 -m runpapers.pr_guard --from-event", cap_text)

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


if __name__ == "__main__":
    unittest.main()
