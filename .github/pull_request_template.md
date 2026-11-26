## Summary

- **Paper DOI or issue:**
- **What this pull request changes:**

## AI-use disclosure (required)

- **AI agent(s) and model(s) used** (for example `Claude Code (Claude Sonnet 4.5)`, `Codex`, `Antigravity`, or `None — written by hand`):
- **How a human verified the outputs:**

## Human verification checklist (required)

- [ ] **AI disclosure complete:** Every AI coding agent and model used is named above (or `None` is stated), and a human personally verified the scientific numbers and data terms below.
- [ ] **Paper targets locked from the published paper:** Every expected value in `targets.toml` is a printed number from the paper with its exact page, figure, or table citation in `source`, locked before running recipes and never widened or replaced with script output to force a pass.
- [ ] **Source data terms verified:** Every `[[data]]` entry in `pack.toml` points to the original public archive over `https://` with exact byte size, MD5 or SHA-256 checksum, and the archive's actual license or terms of use (never assuming CC BY; controlled-access files use `access = "controlled"` with an `access_note` and are never bundled).
- [ ] **Local checks clean & no restricted files:** `rp lint <DOI>`, `rp verify <DOI>`, and `rp ops prepublish` pass; no files in `verify/` or `refs/`, no raw data or published figure images, no files over 2 MB under `papers/`, and no tokens, local paths, or personal e-mail addresses are included.
