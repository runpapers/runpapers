# RunPapers pack specification v0.2 (`spec = "runpapers/0.2"`)

A pack makes one published paper usable by any AI agent: it says where the paper's data are, how to reproduce every
reproducible main-figure panel from them, which of the paper's numbers each panel must hit, and how an agent should
(and should not) analyse the data. There is one pack per paper (no tiers). It never contains the data, and never
contains published figure images.

## Identity
- A paper's id is its **DOI**, lowercase (`10.1016/j.cell.2026.10.012`). PMID, PMCID and preprint DOIs are aliases.
  If only a preprint exists, its DOI is the id; when the journal version appears, the journal DOI becomes the id and
  the preprint DOI moves to `preprint_doi` (or `other_dois = [...]`): `rp resolve` resolves both IDs to the promoted
  pack, `/papers/<preprint-slug>/` writes a static HTML redirect to `/papers/<journal-slug>/`, and historical usage and
  status records carry over without double-counting or leaving an orphaned preprint request row.
- Folder and names: wherever a DOI can't be written as is (the pack folder `papers/<DOI as a name>/`, the website path
  `/papers/<DOI as a name>/`, local `build/` / `refs/` / cache folders, the user's workspace folder, the Hugging Face
  dataset, git tags, the Zenodo archive file name, and the skill name `runpapers-<DOI as a name>`), the DOI itself is
  turned into one name: lowercase, every run of other characters becomes one `-` (`10.1016/j.cell.2026.10.012` ->
  `10-1016-j-cell-2026-10-012`; `ids.doi_slug`, `rp resolve <id>`). Wherever the identifier appears as text (titles,
  descriptions, citations, `[paper] doi` in `pack.toml`, commit subjects, release titles, READMEs), write the real DOI.
- The canonical DOI always comes from `[paper] doi` in `pack.toml`, never parsed back from the folder name. `rp lint`
  errors if a pack folder's name is not `ids.doi_slug(doi)`, sits in a nested two-level folder, or collides with
  another paper's name. On the website, the legacy address `/doi/<prefix>/<encoded suffix>/` redirects to
  `/papers/<DOI as a name>/`.

## Files
```
pack.toml              metadata, data, recipes (required)
targets.toml           the paper's numbers each recipe must reproduce (required)
SKILL.md               instructions for agents, Agent Skills format (required)
CHANGELOG.md           plain-language version notes (required whenever [pack] version != "0.1.0"; shipped to users)
evals/questions.toml   held-out test questions with verified answers (required, >= 3; never shipped to users)
tags.toml              five-group tags from vocab/*.toml (outside the content hash, like verify/)
figures.toml           optional figure titles and non-reproduced panel inventory (outside the content hash)
recipes/*.py           one script per panel (+ shared helpers)
references/            optional longer docs the SKILL.md links to (loaded on demand)
verify/*.json          verification records, written by tools only (l1, review, signoff, usertest, endorsement, release)
```

## pack.toml
```toml
spec = "runpapers/0.2"

[paper]
doi = "10.1016/j.cell.2026.10.012"      # canonical, lowercase
pmid = "43020019"                       # optional aliases: pmcid, preprint_doi, other_dois = [...]
title = "..."
first_author = "..."
senior_author = "..."
journal = "Cell"
year = 2026
license = "CC-BY-NC-ND-4.0"             # the paper's license (decides whether published images may be shown)
collections = ["bican-2026"]

[pack]
version = "0.1.0"                       # semver; bump on every change that users would notice
summary = "One or two plain sentences."
license = "CC-BY-4.0"                   # pack content; code_license = "MIT"
maintainers = [{ name = "...", orcid = "0000-..." }]

[profile]                               # for search and agent meetings; use ontology terms (CL, UBERON, HGNC)
species = [...]; tissues = [...]; assays = [...]; cell_types = [...]; key_genes = [...]

[[data]]                                # one per file (no tier field)
id = "cells"
title = "..."
url = "https://..."                     # the ORIGINAL repository; https only
size = 448741495                        # bytes
md5 = "..."                             # or sha256 (or zip_sha256 for dynamic ZIPs)
source = "repository, release, version"
license = "..."
access = "open"                         # controlled: never downloaded by RunPapers; give access_note instead

[[recipes]]                             # one per reproducible main-figure (or optional Figure S<N> supplemental) panel
id = "fig2f"                            # [a-z0-9_-] (e.g. fig2f, figs2b)
title = "..."
panel = "Figure 2F"                     # or "Figure S2B", "Figure S1"
script = "recipes/fig2f.py"
data = ["cells"]                        # exact [[data]] ids this recipe reads
needs = { memory_gb = 6, gpu = false, minutes = 20 }   # builder estimate; measured values replace estimates after a run
```

## Getting, needs and running
- `rp get <DOI>` downloads only the pack files (instructions, recipes, targets) into `./<DOI as a name>/` — no data
  files are downloaded up front.
- `rp needs [<DOI>] [--json]` prints each recipe's `data_bytes`, `memory_gb`, `gpu`, and `minutes`, plus the pack
  totals (unique data bytes across recipes, peak `memory_gb`, whether any recipe needs a GPU, total `minutes`). Once
  a recipe has been run, measured `peak_rss_mb` and `seconds` replace the builder's estimates.
- `rp run [<DOI>] <recipe>` downloads and checksum-verifies only `<recipe>`'s `data` files into the shared cache, then
  runs `<recipe>`. `rp run --all` runs every recipe in the pack. When an upstream API packages a `.zip` download on the fly with fixed byte `size` and member contents but stamps request-time `ZipInfo` timestamps (so outer `md5`/`sha256` vary per request), declare `zip_sha256` (64 hex chars) instead. `rp` verifies `size` plus the SHA-256 over sorted regular-file members (`<name>\0<uncompressed_len>\0<payload>`), rejecting duplicate names or corrupt archives.

## Recipes
- Python with PEP 723 inline dependencies (`# /// script` block); run by `uv run --script` in a throwaway env.
- Read inputs from `$RP_DATA_DIR`; write into `$RP_OUT_DIR`: `metrics.json` (`{metric: value}`), the figure (PNG, plus optional vector `.pdf` or `.svg` which `rp figures` embeds as a vector),
  and any tables. `$RP_SEED` is 0; be deterministic.
- No network access, no writes outside `$RP_OUT_DIR`, no credentials, nothing hidden. Everything in the pack is
  security-scanned; a hit is an error that review cannot waive.

## targets.toml
```toml
[[target]]
recipe = "fig2f"
metric = "smyd2_pct_of_d2_pooled"
expected = 3.4                          # the PAPER's value, never ours
tolerance = { abs = 0.34 }              # exact = true | abs | rel | range = [lo, hi] | set = true
source = "main text p.7: '... 3.4% of classical STR D2 SPNs (Figure 2F)'"
kind = "figure"                         # tally | figure | discrepancy
required = true                         # false: a known discrepancy inside the paper; shown, can't fail the run
note = ""
```
Tolerance guide: counts exact; numbers printed in the text: half of the last printed digit (or 10% of the value);
values read off a figure: the reading precision (state it in `source`).

## evals/questions.toml
```toml
[[question]]
id = "q1"
ask = "..."                              # what a scientist would ask
answer = 3.49                            # verified twice: by a recipe and by independent code
tolerance = { abs = 0.05 }               # numbers; text answers use contains_any = ["..."]
kind = "number"                          # number | text
level = "reproduce"                      # reproduce | new (needs analysis beyond the recipes)
source = "how the answer was verified"
public = true                            # may be shown as an example on the paper's page
```

## SKILL.md
Agent Skills frontmatter (`name: runpapers-<DOI as a name>`, `description`) and these sections, in plain language:
`## What this paper did and found`, `## Data` (every file: what a row is, key columns, joins, quirks),
`## Recipes`, `## Guardrails` (replicate unit, confounders, renamed labels, known discrepancies, what the data can't
answer), `## Answering new questions` (supported vs unsupported, a worked example that runs).

## Semantic Versioning and `CHANGELOG.md`
`[pack] version` must be a clean `MAJOR.MINOR.PATCH` semantic version string:
- `0.1.0`: inaugural release of a pack (no `CHANGELOG.md` required).
- **Patch (`0.1.0 -> 0.1.1`)**: recipe bug fix, clearer `SKILL.md` guardrails, or an updated upstream URL with unchanged scientific targets and figure outputs.
- **Minor (`0.1.x -> 0.2.0`)**: newly added main-figure panels/recipes or target updates following a published paper correction or upstream dataset revision.
- **Major (`1.0.0+`)**: pack-format breaking change, or promoting an earlier preprint pack to its published journal DOI (`preprint_doi = "10.1101/..."`).
- `rp lint` fails if `[pack] version` matches an already-published version in `verify/release.json` with a different `content_hash()` (editing `tags.toml` or `figures.toml` stays outside `content_hash()` and never requires a version bump).
- Whenever `[pack] version != "0.1.0"`, `CHANGELOG.md` must exist in the pack directory, contain a `## <version> (YYYY-MM-DD)` (or `## v<version>`) section with non-empty plain-language change notes, and pass security/privacy/jargon checks (`rp lint`). `CHANGELOG.md` is part of `Pack.files()` and ships in user workspaces and release archives.

## tags.toml and `vocab/*.toml` (outside the content hash)
Every pack carries `tags.toml` with the five controlled tag groups only:
```toml
species = ["Human", "Macaque", "Marmoset"]
tissue_cell = ["Caudate nucleus", "Putamen", "Nucleus accumbens", "Globus pallidus", "Subthalamic nucleus", "Substantia nigra"]
data_type = ["Single-nucleus multiome", "Spatial transcriptomics", "Patch-seq"]
disease = ["None (healthy donors)"]
collection = ["BICAN basal ganglia 2026"]
```
- Allowed labels live in `vocab/{species,tissue_cell,data_type,disease,collection}.toml` at the repository root (each
  `[[terms]]` entry defines a unique `slug` and plain `label`, plus optional `scientific_name` on `species` and search
  `synonyms`; no ontology IDs or region roll-up hierarchies). Add new labels to `vocab/` in the same commit that uses them.
- `tags.toml` is excluded from `Pack.files()` and `Pack.content_hash()` (just like `verify/`), so adding or correcting
  tags never invalidates verification badges or forces a verified pack back through review.
- Planned papers in `collections/*.toml` may include an optional `[paper.tags]` table using the same five keys.
- `rp lint` validates `vocab/*.toml`, `tags.toml`, and (under `rp lint --all`) collection tags (`tags.group`,
  `tags.unknown`, `tags.missing`).

## figures.toml and reproduced-figures PDF (outside the content hash)
`papers/<DOI as a name>/figures.toml` records optional figure titles (`"1".."N"`, plus optional supplemental `"S1".."SM"`) and every main-figure (and included supplemental-figure) panel or sub-panel that is not reproduced from open data, with its reason:
```toml
[titles]
"1" = "Cross-species single-nucleus and spatial taxonomy"
"4" = "Conserved cis-regulatory architecture"
"S1" = "Supplemental validation assay"

[[not_reproduced]]
panels = "1A top artwork"
reason = "Schematic anatomical illustration"

[[not_reproduced]]
panels = "4A"
reason = "Schematic experimental workflow"

[[not_reproduced]]
panels = "S1"
reason = "Raw gel and smFISH micrographs not deposited"
```
- Like `tags.toml`, `figures.toml` sits **outside `Pack.files()` and `Pack.content_hash()`**, so adding or refining it does not invalidate verification badges or require a new sign-off.
- Canonical figure order everywhere (`figures.toml`, `rp figures` PDF and `--review` PDF, `rp gallery`, and `/papers/<DOI as a name>/`) lists all Main Figures (`1..N`) in ascending numeric order first, followed by any Supplemental Figures (`S1..SM`) in ascending numeric order.
- `rp lint` validates `figures.toml`: `[titles]` keys match `^S?[1-9]\d*$` (and `[[figure]] number` accepts positive integers or `"1"` / `"S1"`), every referenced figure must either exist in the pack's recipes or account for a wholly non-reproduced figure via unqualified whole-panel `[[not_reproduced]]` entries (`figures.unknown_figure`; contiguous validation applies separately to `1..N` and `S1..SM`, and trailing wholly non-reproduced figures must also be declared in `[titles]` or `[[figure]]`), every `[[not_reproduced]]` entry must carry a non-empty `reason` (`figures.reason`), and no unqualified whole panel may duplicate a reproduced recipe panel (`figures.overlap`; qualified sub-panel notes such as `"1A top artwork"`, `"S3B Channel 1 raw polyT micrograph"`, or `"the mouse columns of 6F"` are permitted on figures with reproduced recipes).
- `rp figures <DOI>` (and `rp release build <DOI>`) builds the deterministic, A4/US-Letter-printable PDF `runpapers-<DOI as a name>-v<version>-figures.pdf` from verified `build/l1/<DOI as a name>/` outputs on the current `content_hash()`, embedding subset brand fonts (`IBM Plex Sans` and `Source Serif 4`) and recording `figures_pdf`, `figures_pdf_sha256`, `figures_pdf_pages`, and `figures_pdf_bytes` in `verify/release.json` alongside the release `.zip`. The same PDF also sits inside the `.zip`, at the top of its folder next to `README.md`, so whoever opens the zip (or Zenodo's preview of it, which lists every file) finds it first.
- Published whole-figure pages are included before each reproduced figure page **only** when `[paper] license` is `CC BY` or `CC0`; otherwise each figure page links to the paper/PMC figure. Public files never read images from `refs/`.
- `rp figures <DOI> --review` writes a private side-by-side comparison copy `build/gallery/<DOI as a name>/review.pdf` placing each crop from `refs/<DOI as a name>/` next to its reproduced panel; `rp ops prepublish` blocks `review.pdf` and `refs/` images from ever being tracked or published.

## Verification (badges)
Every record in `verify/` carries the pack's content hash (sha256 over all files except `verify/`); a record whose
hash differs from the current content is **stale**, and the badge must be earned again.

| Badge | Earned by | Tool |
|---|---|---|
| runs | lint clean, and **every recipe** in the pack meets all required targets on the current content hash (recipes fitting 4 CPUs, <= 14 GB RAM, `gpu = false`, `< 60` min run in `rp verify`; heavier or GPU recipes run on HPC and are recorded with `rp verify <DOI> --record <out_dir> [--where hpc]`) | `rp verify` |
| checked | an independent reviewer (never the builder) compared every reproduced panel with the published one | `rp gallery`, `rp review` |
| reproduces | a named human signed off, after a passing review | `rp signoff` |
| agent-tested | passing naive-user runs from >= 2 agent families on this exact content | `rp usertest` |
| endorsed | an author of the paper (ORCID-matched) approved | `rp endorse` |

Stages: planned -> building -> ready -> runs -> checked -> reproduces -> agent-tested -> released.

## Migration from v0.1 (`spec = "runpapers/0.1"`)
Packs written in `runpapers/0.1` still load, get and run (`rp lint` emits a `tier.ignored` warning). To migrate a
pack to `runpapers/0.2`:
1. Set `spec = "runpapers/0.2"` at the top of `pack.toml`.
2. Remove `tier` from every `[[data]]` and `[[recipes]]` entry.
3. Ensure every `[[recipes]]` entry lists its explicit `data = ["<id>", ...]` and `needs = { memory_gb = ..., gpu = false, minutes = ... }` (replacing `max_mem_gb` and `max_minutes`).
4. Run `rp lint <DOI>` and `rp verify <DOI>` (plus `rp verify <DOI> --record <out_dir>` for any HPC recipes).
