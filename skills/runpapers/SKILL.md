---
name: runpapers
description: Use published papers' data through RunPapers packs - find a paper's pack by DOI, PMID or topic, reproduce its figures, and answer new questions with its data. Use when the user wants to explore, reproduce or reanalyse a published paper's data.
---

# RunPapers

`RP` below means `uvx runpapers` (or `rp` when `runpapers` is already installed; before PyPI release, `uvx --from git+https://github.com/runpapers/runpapers runpapers`). It requires `uv` (https://docs.astral.sh/uv/).

1. Find the paper: run `RP search "<topic, gene, cell type or title>"` or `RP resolve <PMID|DOI|URL>`, connect the local MCP server (`RP mcp`), or read `https://runpapers.com/index.json` (title, DOI, PMID, tags, cell types, genes, recipes, resources, and data terms). Every available paper has an `agent` URL: fetch that `AGENT.md` and follow it. If no pack is available yet, `RP request <id>` prints the link to request or vote for it.
2. Before downloading data, ask the user ONE message (unless their prompt already answers it): report the pack's data size, memory, GPU, and runtime (from `AGENT.md`, `index.json` `resources`, or `RP needs <DOI>`), ask whether to run on this computer or on their computing cluster (ask the `ssh` host and working folder if using a cluster), and ask their biological question if they gave none. Then work without further questions. Run `RP get <DOI>` to create a working folder with the latest published pack's instructions, recipes, and target numbers (no raw data is downloaded upfront; pass `<DOI>@<version>` or `--version <version>` to pin an earlier release). `cd` into the folder.
3. Read the folder's `SKILL.md` completely and follow every guardrail (replicate unit, confounders, normalization, and questions the dataset cannot support).
4. Reproduce first: run `RP recipes` (or `RP needs`) to inspect the recipes, then `RP run <recipe>` to fetch and checksum-verify only that recipe's data files and compare its outputs against the paper's numbers in `out/<recipe>/result.json`. Show the reproduced figure and the paper-versus-ours comparison table.
5. Answer the user's question: write scripts in `analyses/` reading `data/`. State the biological replicate unit (such as donor or animal rather than cell), what you computed, and how confident you are. Cite both the paper's DOI and the pack version (plus its archive DOI when listed on the paper's page).

Every pack listed as available on `runpapers.com` has passed automated reproduction checks, independent panel review, and human sign-off before release. Always inform the user of the source dataset's `data_terms` (shown on the paper's page, in `AGENT.md`, and in `pack.toml`) before commercial use or publication.
