"""Unit tests for recipe code/helper/data/target provenance hashes, `RP_*` environment override rejection
in `verify.record_run` (`rp verify --record`), standalone cluster (`sbatch`) provenance capture, selective
HPC verification reuse across unrelated pack edits, and backward compatibility with existing pack records."""
import hashlib
import io
import json
import os
import shutil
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

from runpapers import data, ids, ops, recipes, registry, spec, verify  # noqa: E402


TEST_DOI = "10.9999/prov.2026.001"


class VerifyProvenanceTests(unittest.TestCase):
    def setUp(self):
        self._saved_env = {
            "RUNPAPERS_HOME": os.environ.get("RUNPAPERS_HOME"),
            "RUNPAPERS_CACHE": os.environ.get("RUNPAPERS_CACHE"),
            "RUNPAPERS_NO_CAP": os.environ.get("RUNPAPERS_NO_CAP"),
        }
        self.addCleanup(self._restore_env)
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.root = self.tmp / "reg"
        self.cache = self.tmp / "cache"
        (self.root / "papers").mkdir(parents=True)
        (self.root / "collections").mkdir()
        shutil.copytree(REPO_ROOT / "vocab", self.root / "vocab")
        (self.root / "runpapers.toml").write_text('name = "prov-test"\n')

        os.environ["RUNPAPERS_HOME"] = str(self.root)
        os.environ["RUNPAPERS_CACHE"] = str(self.cache)
        os.environ["RUNPAPERS_NO_CAP"] = "1"

        self.reg = registry.Registry(self.root)
        self.pack_dir = self.reg.pack_dir(TEST_DOI)
        (self.pack_dir / "recipes").mkdir(parents=True)
        (self.pack_dir / "evals").mkdir()

        self.d1_bytes = b"gene,val\nDRD1,4.0\nDRD2,2.0\n"
        self.d2_bytes = b"peak,score\np1,8.5\np2,3.5\n"
        dd = data.data_dir(TEST_DOI)
        dd.mkdir(parents=True, exist_ok=True)
        (dd / "expr.csv").write_bytes(self.d1_bytes)
        (dd / "peaks.csv").write_bytes(self.d2_bytes)

        self._write_pack_files()

    def _restore_env(self):
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def tearDown(self):
        self._restore_env()
        self._tmp.cleanup()

    def _write_pack_files(self, *, d1_md5=None, d2_md5=None, d2_size=None, fig1_expected=6.0):
        d1_hash = d1_md5 or hashlib.md5(self.d1_bytes).hexdigest()
        d2_hash = d2_md5 or hashlib.md5(self.d2_bytes).hexdigest()
        peaks_size = len(self.d2_bytes) if d2_size is None else d2_size
        (self.pack_dir / "pack.toml").write_text(textwrap.dedent(f"""\
            spec = "runpapers/0.2"

            [paper]
            doi = "{TEST_DOI}"
            pmid = "41000111"
            title = "Striatal circuit provenance test paper"
            first_author = "A. Researcher"
            journal = "Neuron"
            year = 2026
            license = "CC-BY-4.0"

            [pack]
            version = "0.1.0"
            summary = "Test pack exercising recipe provenance and selective HPC verification reuse."
            license = "CC-BY-4.0"
            maintainers = [{{ name = "Maintainer" }}]

            [[data]]
            id = "expr"
            url = "https://example.org/expr.csv"
            filename = "expr.csv"
            size = {len(self.d1_bytes)}
            md5 = "{d1_hash}"
            source = "Public test table"
            license = "CC0"
            access = "open"

            [[data]]
            id = "peaks"
            url = "https://example.org/peaks.csv"
            filename = "peaks.csv"
            size = {peaks_size}
            md5 = "{d2_hash}"
            source = "Public peak table"
            license = "CC0"
            access = "open"

            [[recipes]]
            id = "fig0_ci"
            title = "Fast summary check"
            panel = "Figure 1A"
            script = "recipes/fig0_ci.py"
            data = ["expr"]
            needs = {{ memory_gb = 2, gpu = false, minutes = 2 }}

            [[recipes]]
            id = "fig1"
            title = "Cluster expression model"
            panel = "Figure 1B"
            script = "recipes/fig1.py"
            data = ["expr"]
            needs = {{ memory_gb = 64, gpu = false, minutes = 45 }}

            [[recipes]]
            id = "fig2"
            title = "Cluster chromatin model"
            panel = "Figure 2A"
            script = "recipes/fig2.py"
            data = ["peaks"]
            needs = {{ memory_gb = 64, gpu = true, minutes = 90 }}

            [[recipes]]
            id = "fig3_indep"
            title = "Independent cluster panel without shared helper"
            panel = "Figure 3A"
            script = "recipes/fig3_indep.py"
            data = ["peaks"]
            needs = {{ memory_gb = 32, gpu = false, minutes = 30 }}
        """))
        (self.pack_dir / "tags.toml").write_text(textwrap.dedent("""\
            species = ["Human"]
            tissue_cell = ["Caudate nucleus", "Putamen"]
            data_type = ["Single-nucleus multiome"]
            disease = ["None (healthy donors)"]
            collection = []
        """))
        (self.pack_dir / "targets.toml").write_text(textwrap.dedent(f"""\
            [[target]]
            recipe = "fig0_ci"
            metric = "n_rows"
            expected = 2
            tolerance = {{ exact = true }}
            source = "Table S1"

            [[target]]
            recipe = "fig1"
            metric = "sum_expr"
            expected = {fig1_expected}
            tolerance = {{ abs = 0.01 }}
            source = "Figure 1B"

            [[target]]
            recipe = "fig2"
            metric = "max_peak"
            expected = 8.5
            tolerance = {{ abs = 0.01 }}
            source = "Figure 2A"

            [[target]]
            recipe = "fig3_indep"
            metric = "min_peak"
            expected = 3.5
            tolerance = {{ abs = 0.01 }}
            source = "Figure 3A"
        """))
        (self.pack_dir / "evals" / "questions.toml").write_text(textwrap.dedent("""\
            [[question]]
            id = "q1"
            ask = "How many rows are in expr?"
            answer = 2
            source = "Table S1"
            [[question]]
            id = "q2"
            ask = "What is max_peak?"
            answer = 8.5
            source = "Figure 2A"
            [[question]]
            id = "q3"
            ask = "What is min_peak?"
            answer = 3.5
            source = "Figure 3A"
        """))
        (self.pack_dir / "SKILL.md").write_text(textwrap.dedent(f"""\
            ---
            name: {ids.skill_name(TEST_DOI)}
            description: Provenance test skill
            ---
            ## What this paper does
            Test summary.
            ## Data
            Two CSV tables.
            ## Recipes
            Four recipes.
            ## Guardrails
            Donor-level replicates.
            ## Answering new questions
            Read the tables in data/.
        """))

        # Transitive helper chain: fig1 & fig2 -> helper_shared -> helper_leaf; fig3_indep imports neither
        if not (self.pack_dir / "recipes" / "helper_leaf.py").exists():
            (self.pack_dir / "recipes" / "helper_leaf.py").write_text(textwrap.dedent("""\
                SCALE = 1.0
            """))
        if not (self.pack_dir / "recipes" / "helper_shared.py").exists():
            (self.pack_dir / "recipes" / "helper_shared.py").write_text(textwrap.dedent("""\
                import os
                from pathlib import Path
                from helper_leaf import SCALE

                def data_path(name):
                    return Path(os.environ["RP_DATA_DIR"]) / name

                def out_path():
                    return Path(os.environ["RP_OUT_DIR"])
            """))
        if not (self.pack_dir / "recipes" / "fig0_ci.py").exists():
            (self.pack_dir / "recipes" / "fig0_ci.py").write_text(textwrap.dedent("""\
                import json, os
                from pathlib import Path
                rows = (Path(os.environ["RP_DATA_DIR"]) / "expr.csv").read_text().strip().splitlines()[1:]
                out = Path(os.environ["RP_OUT_DIR"])
                (out / "metrics.json").write_text(json.dumps({"n_rows": len(rows)}))
                (out / "fig0.png").write_bytes(b"\\x89PNG fig0")
            """))
        if not (self.pack_dir / "recipes" / "fig1.py").exists():
            (self.pack_dir / "recipes" / "fig1.py").write_text(textwrap.dedent("""\
                import json
                from helper_shared import SCALE, data_path, out_path
                lines = data_path("expr.csv").read_text().strip().splitlines()[1:]
                vals = [float(line.split(",")[1]) * SCALE for line in lines]
                out = out_path()
                (out / "metrics.json").write_text(json.dumps({"sum_expr": sum(vals)}))
                (out / "fig1.png").write_bytes(b"\\x89PNG fig1")
            """))
        if not (self.pack_dir / "recipes" / "fig2.py").exists():
            (self.pack_dir / "recipes" / "fig2.py").write_text(textwrap.dedent("""\
                import json
                import helper_shared as hs
                lines = hs.data_path("peaks.csv").read_text().strip().splitlines()[1:]
                vals = [float(line.split(",")[1]) * hs.SCALE for line in lines]
                out = hs.out_path()
                (out / "metrics.json").write_text(json.dumps({"max_peak": max(vals)}))
                (out / "fig2.png").write_bytes(b"\\x89PNG fig2")
            """))
        if not (self.pack_dir / "recipes" / "fig3_indep.py").exists():
            (self.pack_dir / "recipes" / "fig3_indep.py").write_text(textwrap.dedent("""\
                import json, os
                from pathlib import Path
                lines = (Path(os.environ["RP_DATA_DIR"]) / "peaks.csv").read_text().strip().splitlines()[1:]
                vals = [float(line.split(",")[1]) for line in lines]
                out = Path(os.environ["RP_OUT_DIR"])
                (out / "metrics.json").write_text(json.dumps({"min_peak": min(vals)}))
                (out / "fig3.png").write_bytes(b"\\x89PNG fig3")
            """))

    def pack(self):
        return self.reg.pack(TEST_DOI)

    def test_record_refuses_stale_script_or_helper_hash_and_unexpected_rp_env_override(self):
        pk = self.pack()
        self.assertEqual(spec.lint(pk), [])

        # Transitive AST discovery captures fig1.py + helper_shared.py + helper_leaf.py, while fig3_indep has only fig3_indep.py
        ch_fig1 = recipes.code_hashes(pk, "fig1")
        self.assertEqual(
            set(ch_fig1),
            {"recipes/fig1.py", "recipes/helper_shared.py", "recipes/helper_leaf.py"},
        )
        self.assertEqual(set(recipes.code_hashes(pk, "fig3_indep")), {"recipes/fig3_indep.py"})

        # 1. Standalone cluster sbatch CLI (`python -m runpapers.recipes exec` and `provenance`) writes hashes & sanitizes RP_* env
        sbatch_out = self.tmp / "sbatch_out"
        clean_env = {
            **os.environ,
            "RP_DATA_DIR": str(data.data_dir(TEST_DOI)),
            "RP_THREADS": "8",
            "RP_CACHE_DIR": str(self.tmp / "rp_cache"),
            "RP_INTAKE_SECRET": "desktop-admin-secret-never-logged",
        }
        buf = io.StringIO()
        rc = recipes.main(
            ["exec", str(self.pack_dir), "fig1", str(sbatch_out / "fig1"), "--json"],
            env=clean_env,
            out=buf,
        )
        self.assertEqual(rc, 0)
        rjson_fig1 = json.loads((sbatch_out / "fig1" / "result.json").read_text())
        self.assertEqual(rjson_fig1["code_hashes"], ch_fig1)
        self.assertEqual(rjson_fig1["recipe_hash"], recipes.recipe_hash(pk, "fig1"))
        self.assertEqual(rjson_fig1["rp_env_overrides"], [])
        self.assertNotIn("desktop-admin-secret-never-logged", (sbatch_out / "fig1" / "result.json").read_text())

        # 1b. Standalone post-run `python -m runpapers.recipes provenance` stamps hashes onto a raw `metrics.json` folder
        raw_sbatch = self.tmp / "raw_sbatch" / "fig3_indep"
        raw_sbatch.mkdir(parents=True)
        (raw_sbatch / "metrics.json").write_text(json.dumps({"min_peak": 3.5}))
        (raw_sbatch / "fig3.png").write_bytes(b"\x89PNG fig3")
        rc_prov = recipes.main(
            ["provenance", str(self.pack_dir), "fig3_indep", str(raw_sbatch), "--json"],
            env=clean_env,
            out=io.StringIO(),
        )
        self.assertEqual(rc_prov, 0)
        prov_json = json.loads((raw_sbatch / "result.json").read_text())
        self.assertEqual(prov_json["recipe_hash"], recipes.recipe_hash(pk, "fig3_indep"))
        self.assertTrue(prov_json["pass"])

        # 2. Editing `fig1.py` after the run causes `record_run` to refuse on `code_hashes` mismatch (even if pack_hash is absent)
        rjson_no_ph = {k: v for k, v in rjson_fig1.items() if k != "pack_hash"}
        (sbatch_out / "fig1" / "result.json").write_text(json.dumps(rjson_no_ph))
        orig_fig1 = (self.pack_dir / "recipes" / "fig1.py").read_text()
        (self.pack_dir / "recipes" / "fig1.py").write_text(orig_fig1 + "\n# post-run edit\n")
        with self.assertRaises(SystemExit) as ctx_script:
            verify.record_run(self.pack(), sbatch_out / "fig1", where="hpc", env={})
        self.assertIn("recipes/fig1.py", str(ctx_script.exception))
        (self.pack_dir / "recipes" / "fig1.py").write_text(orig_fig1)

        # 3. Editing transitive helper `helper_leaf.py` after the run ALSO causes `record_run` to refuse!
        orig_leaf = (self.pack_dir / "recipes" / "helper_leaf.py").read_text()
        (self.pack_dir / "recipes" / "helper_leaf.py").write_text("SCALE = 1.0  # post-run helper edit\n")
        with self.assertRaises(SystemExit) as ctx_helper:
            verify.record_run(self.pack(), sbatch_out / "fig1", where="hpc", env={})
        self.assertIn("recipes/helper_leaf.py", str(ctx_helper.exception))
        (self.pack_dir / "recipes" / "helper_leaf.py").write_text(orig_leaf)

        # 4. Run produced with undocumented `RP_PSEUDOBULK_CACHE` records variable NAME only (never secret/path value) and is REFUSED by `--record`
        override_out = self.tmp / "override_out"
        secret_override_val = "/private/cluster/precomputed_secret_pseudobulk.h5ad"
        res_ov = recipes.run_recipe(
            self.pack(),
            "fig2",
            data.data_dir(TEST_DOI),
            override_out,
            ci=False,
            quiet=True,
            env={**clean_env, "RP_PSEUDOBULK_CACHE": secret_override_val},
        )
        self.assertEqual(res_ov["rp_env_overrides"], ["RP_PSEUDOBULK_CACHE"])
        raw_ov_json = (override_out / "fig2" / "result.json").read_text()
        self.assertIn("RP_PSEUDOBULK_CACHE", raw_ov_json)
        self.assertNotIn(secret_override_val, raw_ov_json)

        with self.assertRaises(SystemExit) as ctx_ov:
            verify.record_run(self.pack(), override_out / "fig2", where="hpc", env={})
        self.assertIn("RP_PSEUDOBULK_CACHE", str(ctx_ov.exception))

        # Also refuses if an unexpected `RP_*` override is active in the recorder's own environment
        with self.assertRaises(SystemExit) as ctx_rec_env:
            verify.record_run(
                self.pack(),
                sbatch_out / "fig1",
                where="hpc",
                env={"RP_CUSTOM_SWAP": "1"},
            )
        self.assertIn("RP_CUSTOM_SWAP", str(ctx_rec_env.exception))

        # 5. With `allow_env_override=True`, the override is recorded visibly and `verify` / `status` flags it (`runs: fail`, lint error)
        rec_flagged = verify.record_run(
            self.pack(),
            override_out / "fig2",
            where="hpc",
            keep_out=ops.l1_out(self.reg, self.pack()),
            allow_env_override=True,
            env={},
        )
        self.assertFalse(rec_flagged["pass"])
        self.assertEqual(rec_flagged["recipes"]["fig2"]["rp_env_overrides"], ["RP_PSEUDOBULK_CACHE"])
        self.assertNotIn(secret_override_val, (self.pack_dir / "verify" / "l1.json").read_text())
        st_flagged = verify.status(self.pack())
        self.assertEqual(st_flagged["badges"]["runs"], "fail")
        self.assertGreaterEqual(st_flagged["lint"]["errors"], 1)

        # Re-recording `fig2` cleanly (without overrides) clears the override flag and lint error
        clean_fig2_out = self.tmp / "clean_fig2_out"
        recipes.run_recipe(self.pack(), "fig2", data.data_dir(TEST_DOI), clean_fig2_out, ci=False, quiet=True, env=clean_env)
        rec_cleared = verify.record_run(
            self.pack(),
            clean_fig2_out / "fig2",
            where="hpc",
            keep_out=ops.l1_out(self.reg, self.pack()),
            env={},
        )
        self.assertEqual(rec_cleared["recipes"]["fig2"]["rp_env_overrides"], [])
        self.assertEqual(rec_cleared["lint"], [])
        self.assertFalse(any("RP_PSEUDOBULK_CACHE" in n for n in rec_cleared["notes"]))

    def test_selective_hpc_verification_invalidation_by_recipe_helper_data_and_target_hash(self):
        pk0 = self.pack()
        l1_dir = ops.l1_out(self.reg, pk0)

        # Run and record all three HPC recipes cleanly (`fig1`, `fig2`, `fig3_indep`), then run `run_l1`
        hpc_out = self.tmp / "hpc_clean"
        for rid in ("fig1", "fig2", "fig3_indep"):
            r = recipes.run_recipe(pk0, rid, data.data_dir(TEST_DOI), hpc_out, ci=False, quiet=True, env={**os.environ})
            self.assertTrue(r["pass"], r)
        verify.record_run(pk0, hpc_out, where="hpc", keep_out=l1_dir, env={})
        rec0 = verify.run_l1(pk0, ci=False, quiet=True, keep_out=l1_dir)
        self.assertTrue(rec0["pass"])
        self.assertEqual(verify.status(pk0)["badges"]["runs"], "pass")
        h0 = pk0.content_hash()

        # 1. Editing `SKILL.md` changes `pack.content_hash()`, re-runs `fig0_ci`, and reuses ALL THREE unchanged HPC recipes!
        (self.pack_dir / "SKILL.md").write_text((self.pack_dir / "SKILL.md").read_text() + "\nClarified QC note.\n")
        pk1 = self.pack()
        self.assertNotEqual(pk1.content_hash(), h0)
        self.assertEqual(verify.status(pk1)["badges"]["runs"], "stale")
        rec1 = verify.run_l1(pk1, ci=False, quiet=True, keep_out=l1_dir)
        self.assertTrue(rec1["pass"])
        for rid in ("fig1", "fig2", "fig3_indep"):
            self.assertEqual(rec1["recipes"][rid]["where"], "hpc")
            self.assertTrue(rec1["recipes"][rid]["pass"])
        self.assertEqual(verify.status(pk1)["badges"]["runs"], "pass")

        # 2. Modifying ONLY `recipes/fig2.py` invalidates ONLY `fig2` while keeping `fig1` and `fig3_indep` valid!
        (self.pack_dir / "recipes" / "fig2.py").write_text(
            (self.pack_dir / "recipes" / "fig2.py").read_text() + "\n# adjusted axis label\n"
        )
        pk2 = self.pack()
        rec2 = verify.run_l1(pk2, ci=False, quiet=True, keep_out=l1_dir)
        self.assertFalse(rec2["pass"])
        self.assertIn("fig1", rec2["recipes"])
        self.assertIn("fig3_indep", rec2["recipes"])
        self.assertNotIn("fig2", rec2["recipes"])
        self.assertTrue(rec2["recipes"]["fig1"]["pass"])
        self.assertTrue(rec2["recipes"]["fig3_indep"]["pass"])

        # Re-running and recording ONLY `fig2` restores full `runs: pass` without re-running `fig1` or `fig3_indep`!
        hpc_fig2_only = self.tmp / "hpc_fig2_only"
        recipes.run_recipe(pk2, "fig2", data.data_dir(TEST_DOI), hpc_fig2_only, ci=False, quiet=True, env={**os.environ})
        verify.record_run(pk2, hpc_fig2_only, where="hpc", keep_out=l1_dir, env={})
        rec2_restored = verify.run_l1(pk2, ci=False, quiet=True, keep_out=l1_dir)
        self.assertTrue(rec2_restored["pass"])

        # 3. Modifying shared helper `recipes/helper_leaf.py` invalidates `fig1` AND `fig2`, while keeping `fig3_indep` valid!
        (self.pack_dir / "recipes" / "helper_leaf.py").write_text("SCALE = 1.0  # shared helper update\n")
        pk3 = self.pack()
        rec3 = verify.run_l1(pk3, ci=False, quiet=True, keep_out=l1_dir)
        self.assertFalse(rec3["pass"])
        self.assertNotIn("fig1", rec3["recipes"])
        self.assertNotIn("fig2", rec3["recipes"])
        self.assertIn("fig3_indep", rec3["recipes"])
        self.assertTrue(rec3["recipes"]["fig3_indep"]["pass"])

        # Re-record `fig1` and `fig2` on updated helper
        hpc_12 = self.tmp / "hpc_12"
        for rid in ("fig1", "fig2"):
            recipes.run_recipe(pk3, rid, data.data_dir(TEST_DOI), hpc_12, ci=False, quiet=True, env={**os.environ})
        verify.record_run(pk3, hpc_12, where="hpc", keep_out=l1_dir, env={})
        self.assertTrue(verify.run_l1(pk3, ci=False, quiet=True, keep_out=l1_dir)["pass"])

        # 4. Modifying declared `[[data]]` checksum for `peaks` invalidates `fig2` and `fig3_indep`, while keeping `fig1` (`expr`) valid!
        alt_peaks = b"peak,score\np1,8.50\np2,3.50\n"
        (data.data_dir(TEST_DOI) / "peaks.csv").write_bytes(alt_peaks)
        self._write_pack_files(d2_md5=hashlib.md5(alt_peaks).hexdigest(), d2_size=len(alt_peaks))
        pk4 = self.pack()
        rec4 = verify.run_l1(pk4, ci=False, quiet=True, keep_out=l1_dir)
        self.assertFalse(rec4["pass"])
        self.assertIn("fig1", rec4["recipes"])
        self.assertNotIn("fig2", rec4["recipes"])
        self.assertNotIn("fig3_indep", rec4["recipes"])

        # 5. Modifying `targets.toml` for `fig1` invalidates `fig1`!
        self._write_pack_files(d2_md5=hashlib.md5(alt_peaks).hexdigest(), d2_size=len(alt_peaks), fig1_expected=6.001)
        pk5 = self.pack()
        rec5 = verify.run_l1(pk5, ci=False, quiet=True, keep_out=l1_dir)
        self.assertFalse(rec5["pass"])
        self.assertNotIn("fig1", rec5["recipes"])

    def test_existing_pack_without_recipe_hash_stays_runs_pass_on_matching_pack_hash(self):
        # 1. Synthetic legacy `verify/l1.json` without `recipe_hash` or `code_hashes` stays `runs: pass` while `pack_hash` matches
        pk = self.pack()
        h = pk.content_hash()
        legacy_l1 = {
            "level": "L1",
            "pack_hash": h,
            "version": pk.version,
            "at": "2026-11-25T12:00:00-05:00",
            "rp_version": "0.1.0",
            "platform": "Linux x86_64",
            "lint": [],
            "recipes": {
                r["id"]: {
                    "panel": r.get("panel", ""),
                    "status": "ok",
                    "seconds": 5.0,
                    "peak_rss_mb": 256,
                    "pass": True,
                    "checks": [{"metric": "m", "expected": 1, "observed": 1, "ok": True, "required": True}],
                    "figures": [f"{r['id']}.png"],
                    "where": "hpc" if not verify.fits_ci(pk, r) else "local",
                    "pack_hash": h,
                    "at": "2026-11-25T12:00:00-05:00",
                }
                for r in pk.recipes
            },
            "pass": True,
            "notes": [],
        }
        registry.write_json(pk.dir / "verify" / "l1.json", legacy_l1)
        st = verify.status(pk)
        self.assertEqual(st["badges"]["runs"], "pass")

        # Re-running `run_l1` on the SAME `pack_hash` also preserves legacy HPC entries cleanly
        rec_same = verify.run_l1(pk, ci=False, quiet=True, keep_out=ops.l1_out(self.reg, pk))
        self.assertTrue(rec_same["pass"])
        self.assertEqual(verify.status(pk)["badges"]["runs"], "pass")

        # 2. Verify the real committed packs in REPO_ROOT stay `runs: pass` (preserving backward compatibility)
        real_reg = registry.Registry(REPO_ROOT)
        for released_doi in ("10.1016/j.cell.2026.10.012", "10.1038/s41586-025-09997-7"):
            real_pk = real_reg.pack(released_doi)
            real_st = verify.status(real_pk)
            self.assertEqual(real_st["badges"]["runs"], "pass", released_doi)
            self.assertIn(real_st["stage"], ("runs", "checked", "reproduces", "agent-tested", "released"), released_doi)
            real_l1 = verify.record(real_pk, "l1") or {}
            for r_obj in real_pk.recipes:
                entry = (real_l1.get("recipes") or {}).get(r_obj["id"])
                if isinstance(entry, dict) and entry.get("where") == "hpc":
                    self.assertTrue(verify._can_reuse_hpc_entry(real_pk, r_obj, entry), f"{released_doi}:{r_obj['id']}")

        # Also verify `_can_reuse_hpc_entry` stays backward-compatible when an existing l1.json HPC entry omits `code_hashes`
        fig1_obj = pk.recipe("fig1")
        legacy_hpc_entry = {
            "where": "hpc",
            "pass": True,
            "status": "ok",
            "recipe_hash": recipes.recipe_hash(pk, fig1_obj),
        }
        self.assertTrue(verify._can_reuse_hpc_entry(pk, fig1_obj, legacy_hpc_entry))

    def test_rp_run_emits_code_hashes_and_record_requires_matching_runtime_code_hashes(self):
        import contextlib
        from runpapers import cli

        pk = self.pack()
        expected_ch = recipes.code_hashes(pk, "fig1")
        self.assertEqual(
            set(expected_ch),
            {"recipes/fig1.py", "recipes/helper_shared.py", "recipes/helper_leaf.py"},
        )

        # (a) `rp run <DOI> fig1` writes `code_hashes` into `<manual_out>/fig1/result.json` at execution time,
        #     and `rp verify <DOI> --record` succeeds when `code_hashes` matches the pack.
        out_buf = io.StringIO()
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx_run:
                cli.main(["run", "--json", TEST_DOI, "fig1"])
        self.assertEqual(ctx_run.exception.code, 0)
        manual_out = ops.l1_out(self.reg, pk).parent / (ops.l1_out(self.reg, pk).name + "-manual")
        run_rjson_path = manual_out / "fig1" / "result.json"
        self.assertTrue(run_rjson_path.is_file())
        run_rjson = json.loads(run_rjson_path.read_text())
        self.assertEqual(run_rjson["code_hashes"], expected_ch)

        rec_ok = verify.record_run(pk, manual_out / "fig1", where="hpc", keep_out=ops.l1_out(self.reg, pk), env={})
        self.assertTrue(rec_ok["recipes"]["fig1"]["pass"])
        self.assertEqual(rec_ok["recipes"]["fig1"]["code_hashes"], expected_ch)

        # Custom cluster wrapper emitting only `code_hashes` + `metrics.json` (no `pack_hash`/`recipe_hash`) also passes when exact:
        custom_out = self.tmp / "custom_cluster_out" / "fig1"
        custom_out.mkdir(parents=True)
        (custom_out / "metrics.json").write_text(json.dumps({"sum_expr": 6.0}))
        (custom_out / "fig1.png").write_bytes(b"\x89PNG fig1")
        (custom_out / "result.json").write_text(json.dumps({"code_hashes": expected_ch, "seconds": 12.4, "peak_rss_mb": 256}))
        rec_custom = verify.record_run(pk, custom_out, where="hpc", env={})
        self.assertTrue(rec_custom["recipes"]["fig1"]["pass"])

        # (b) A 1-byte comment edit between the cluster copy and local pack fails `--record` naming the mismatched file!
        orig_fig1 = (self.pack_dir / "recipes" / "fig1.py").read_text()
        (self.pack_dir / "recipes" / "fig1.py").write_text(orig_fig1 + "#")
        try:
            with self.assertRaises(SystemExit) as ctx_1byte:
                verify.record_run(self.pack(), custom_out, where="hpc", env={})
            self.assertIn("recipes/fig1.py", str(ctx_1byte.exception))
            self.assertIn("code provenance mismatch", str(ctx_1byte.exception))
        finally:
            (self.pack_dir / "recipes" / "fig1.py").write_text(orig_fig1)

        orig_helper = (self.pack_dir / "recipes" / "helper_leaf.py").read_text()
        (self.pack_dir / "recipes" / "helper_leaf.py").write_text(orig_helper + "#")
        try:
            with self.assertRaises(SystemExit) as ctx_1byte_helper:
                verify.record_run(self.pack(), custom_out, where="hpc", env={})
            self.assertIn("recipes/helper_leaf.py", str(ctx_1byte_helper.exception))
        finally:
            (self.pack_dir / "recipes" / "helper_leaf.py").write_text(orig_helper)

        # (c) Missing `result.json`, missing/null/empty `code_hashes`, or omitted helper in `code_hashes` all fail `--record` clearly!
        no_rjson_dir = self.tmp / "no_result_json" / "fig1"
        no_rjson_dir.mkdir(parents=True)
        (no_rjson_dir / "metrics.json").write_text(json.dumps({"sum_expr": 6.0}))
        with self.assertRaises(SystemExit) as ctx_no_rjson:
            verify.record_run(self.pack(), no_rjson_dir, where="hpc", env={})
        self.assertIn("code_hashes", str(ctx_no_rjson.exception))

        for bad_payload, expected_substr in (
            ({"seconds": 10.0, "peak_rss_mb": 128}, "missing runtime 'code_hashes'"),
            ({"code_hashes": None}, "missing runtime 'code_hashes'"),
            ({"code_hashes": {}}, "malformed 'code_hashes'"),
            ({"code_hashes": {"recipes/fig1.py": expected_ch["recipes/fig1.py"]}}, "recipes/helper_shared.py"),
        ):
            bad_dir = self.tmp / "bad_ch_case" / "fig1"
            shutil.rmtree(bad_dir, ignore_errors=True)
            bad_dir.mkdir(parents=True)
            (bad_dir / "metrics.json").write_text(json.dumps({"sum_expr": 6.0}))
            (bad_dir / "result.json").write_text(json.dumps(bad_payload))
            with self.assertRaises(SystemExit) as ctx_bad:
                verify.record_run(self.pack(), bad_dir, where="hpc", env={})
            self.assertIn(expected_substr, str(ctx_bad.exception), bad_payload)

    def test_relative_paths_and_same_directory_reruns_clear_stale_overrides_and_metrics(self):
        # 1. Relative `pack`, `out_dir`, and `data_dir` work cleanly in both `recipes.main(['exec', ...])` and `recipes.run(...)`
        work = self.tmp / "rel_ws"
        shutil.copytree(self.pack_dir, work / "pack")
        (work / "pack" / "data").mkdir(parents=True, exist_ok=True)
        shutil.copy2(data.data_dir(TEST_DOI) / "expr.csv", work / "pack" / "data" / "expr.csv")
        shutil.copy2(data.data_dir(TEST_DOI) / "peaks.csv", work / "pack" / "data" / "peaks.csv")

        prev_cwd = os.getcwd()
        try:
            os.chdir(work)
            buf = io.StringIO()
            rc = recipes.main(
                ["exec", "pack", "fig1", "rel_out/fig1", "--data-dir", "pack/data", "--json"],
                env={"PATH": os.environ.get("PATH", "")},
                out=buf,
            )
            self.assertEqual(rc, 0, buf.getvalue())
            exec_res = json.loads((work / "rel_out" / "fig1" / "result.json").read_text())
            self.assertTrue(exec_res["pass"])
            self.assertIsNotNone(exec_res["peak_rss_mb"])
            self.assertEqual(exec_res["log"], "run.log")

            rel_pk = registry.Pack(Path("pack"))
            run_res = recipes.run(rel_pk, "fig1", "pack/data", "rel_run_out", ci=False, quiet=True, env={"PATH": os.environ.get("PATH", "")})
            self.assertTrue(run_res["pass"])
            self.assertIsNotNone(run_res["peak_rss_mb"])
            disk_run = json.loads((work / "rel_run_out" / "fig1" / "result.json").read_text())
            self.assertEqual(disk_run["log"], "run.log")

            # 2. Same-folder re-run after an `RP_*` override clears `rp_env_overrides` / `env_overrides` while keeping Slurm logs
            slurm_log = work / "rel_out" / "fig1" / "slurm-12345.out"
            slurm_log.write_text("job log line\n")
            rc_ov = recipes.main(
                ["exec", "pack", "fig1", "rel_out/fig1", "--data-dir", "pack/data", "--json"],
                env={"PATH": os.environ.get("PATH", ""), "RP_SWAP_CACHE": "/tmp/swap"},
                out=io.StringIO(),
            )
            self.assertEqual(rc_ov, 0)
            ov_disk = json.loads((work / "rel_out" / "fig1" / "result.json").read_text())
            self.assertEqual(recipes.extract_recorded_overrides(ov_disk), ["RP_SWAP_CACHE"])

            # Re-run `exec` cleanly in the SAME `rel_out/fig1` directory -> override cleared and Slurm log preserved!
            rc_clean = recipes.main(
                ["exec", "pack", "fig1", "rel_out/fig1", "--data-dir", "pack/data", "--json"],
                env={"PATH": os.environ.get("PATH", "")},
                out=io.StringIO(),
            )
            self.assertEqual(rc_clean, 0)
            self.assertTrue(slurm_log.is_file())
            clean_disk = json.loads((work / "rel_out" / "fig1" / "result.json").read_text())
            self.assertEqual(recipes.extract_recorded_overrides(clean_disk), [])
            self.assertNotIn("env_overrides", clean_disk)

            # Also verify `provenance` in a previously overridden folder clears stale overrides and rejects missing `metrics.json`
            (work / "rel_out" / "fig1" / "result.json").write_text(json.dumps({
                **clean_disk,
                "rp_env": ["RP_OLD_FLAG"],
                "rp_env_overrides": ["RP_OLD_FLAG"],
                "env_overrides": ["RP_OLD_FLAG"],
            }))
            recipes.main(
                ["provenance", "pack", "fig1", "rel_out/fig1", "--json"],
                env={"PATH": os.environ.get("PATH", "")},
                out=io.StringIO(),
            )
            prov_clean = json.loads((work / "rel_out" / "fig1" / "result.json").read_text())
            self.assertEqual(recipes.extract_recorded_overrides(prov_clean), [])
            self.assertTrue(prov_clean["pass"])

            # If `metrics.json` is missing (or a re-run script exits 0 without writing `metrics.json`), `provenance` & `exec` fail cleanly
            (work / "rel_out" / "fig1" / "metrics.json").unlink()
            recipes.main(
                ["provenance", "pack", "fig1", "rel_out/fig1", "--json"],
                env={"PATH": os.environ.get("PATH", "")},
                out=io.StringIO(),
            )
            prov_missing = json.loads((work / "rel_out" / "fig1" / "result.json").read_text())
            self.assertEqual(prov_missing["status"], "no-metrics")
            self.assertFalse(prov_missing["pass"])

            # Restore `metrics.json` temporarily, then make `fig1.py` exit 0 without writing `metrics.json` -> `exec` must NOT read stale `metrics.json`
            (work / "rel_out" / "fig1" / "metrics.json").write_text(json.dumps({"sum_expr": 6.0}))
            (work / "pack" / "recipes" / "fig1.py").write_text("pass\n")
            rc_noop = recipes.main(
                ["exec", "pack", "fig1", "rel_out/fig1", "--data-dir", "pack/data", "--json"],
                env={"PATH": os.environ.get("PATH", "")},
                out=io.StringIO(),
            )
            self.assertEqual(rc_noop, 1)
            noop_disk = json.loads((work / "rel_out" / "fig1" / "result.json").read_text())
            self.assertEqual(noop_disk["status"], "no-metrics")
            self.assertFalse(noop_disk["pass"])
        finally:
            os.chdir(prev_cwd)


if __name__ == "__main__":
    unittest.main()
