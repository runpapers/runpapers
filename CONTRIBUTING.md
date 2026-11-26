# Contributing to RunPapers

Scientists, students, and their AI agents can contribute to RunPapers in three ways, from quickest to deepest.

## 1. Request or vote for a paper

Check [runpapers.com/requests/](https://runpapers.com/requests/) before starting new work. You can vote for any requested paper or suggest a new paper directly on the website without signing in, or open a [Request a paper](https://github.com/runpapers/runpapers/issues/new?template=request-paper.yml) issue on GitHub (one issue per paper, where a 👍 counts as a vote).

Found an issue with an existing pack? Report it on the paper's page (`Report a problem with this pack`) or open a [pack-problem issue](https://github.com/runpapers/runpapers/issues/new?template=pack-problem.yml). For security concerns (unsafe scripts, prompt injection, credential exposure), see [SECURITY.md](SECURITY.md).

## 2. Contribute a pack or fix (`spec = "runpapers/0.2"`)

External pull requests for brand-new packs open once our initial basal ganglia reference packs are live on `runpapers.com` so contributors have complete, verified examples to follow; bug fixes and improvements to published packs are welcome anytime.

Before building a new pack:
1. **Claim or check the request first:** Check [runpapers.com/requests/](https://runpapers.com/requests/) and open `request` issues so two contributors do not build the same paper in parallel and open-data availability is confirmed upfront.
2. **Open-PR limit:** To keep review thorough and timely for everyone, RunPapers reviews **at most 2 open pull requests** per external contributor at a time.

Give your agent a checkout of this repository and prompt:

> Read `spec/pack-spec.md` and follow `skills/runpapers-builder/SKILL.md` to build and verify a RunPapers pack (`spec = "runpapers/0.2"`) for DOI `<DOI>`.

Every pack must follow these scientific and technical rules before you open a pull request:

- **One complete pack per paper (`papers/<doi prefix>/<doi suffix>/`):** Reproduce every main-figure panel that public open data allow in a single pack (`spec = "runpapers/0.2"`). Each recipe declares its own `data = [...]` inputs and `needs = { memory_gb = ..., gpu = ..., minutes = ... }`. Any main-figure panels that cannot be reproduced (for example, schematics, histology without raw coordinates, or controlled-access human sequencing) must be listed in `SKILL.md` with the plain reason.
- **Add controlled search tags (`tags.toml`):** Label species, tissue/cell focus, data types, disease context, and collection using the controlled terms in `vocab/*.toml`.
- **Verify source-specific data terms — never assume CC BY:** Point `[[data]]` URLs to the original public archive (`https://`) with exact byte size and MD5 or SHA-256 checksum, and record the archive's actual terms of use. For example, datasets from the **Allen Brain Cell Atlas** are governed by the **Allen Institute Terms of Use** (noncommercial research use with required citation per the Allen Citation Policy), not CC BY. Mark restricted human data (dbGaP, EGA, controlled NeMO) as `access = "controlled"` with an `access_note`; never download or bundle them.
- **Lock paper targets before running recipes:** Record the paper's printed numbers and exact page, figure, or table citations in `targets.toml` *before* running your recipe scripts. Never replace an expected value with script output or widen a tolerance (`abs`, `rel`, `range`) to force a pass. When a published paper has a genuine internal discrepancy (such as main text vs supplementary table), keep the paper's number, set `kind = "discrepancy"` and `required = false`, and explain it in `note` and `SKILL.md`.
- **Write biologist-grade guardrails in `SKILL.md`:** Document the true biological replicate unit (donors or animals, never cells), batch or sampling confounders, nomenclature differences between preprint and publication, what questions the data cannot answer, and a runnable worked example.
- **Verify held-out test questions twice:** Supply at least 3 questions (aim for 6) in `evals/questions.toml`, computing every answer both with the pack's recipes and with independent verification code. (`evals/` is held out for clean-room evaluation and is never copied into end-user workspaces.)
- **Disclose AI use and run local checks before opening a pull request:** Fill out every field in `.github/pull_request_template.md` (including all AI agents and models used) and run:
  ```bash
  rp lint <DOI>
  rp verify <DOI>
  rp ops prepublish
  ```

## 3. How pull requests are reviewed and verified

Every contributed pack goes through the same internal verification pipeline before it appears on `runpapers.com`:

1. **Automated secret-free pull-request checks:** Unit tests, `rp lint --all`, the pull-request diff guard (blocking edits to `verify/` or `refs/`, files over 2 MB or binary/image files under `papers/`, and unjustified tolerance widening in `targets.toml`), `rp ops prepublish`, and clean-room execution of all recipes that fit standard continuous-integration runners (`<= 14 GB` RAM, CPU-only, `< 60 min`) run with read-only permissions and zero secrets. Fork pull requests from external contributors require maintainer approval before workflows execute.
2. **Code and security audit + isolated cluster sandbox:** For recipes requiring cluster RAM (`> 14 GB`) or a GPU, a maintainer audits the recipe code and its dependencies first, then runs those recipes inside an isolated, credential-free `Apptainer` container sandbox (empty home directory, read-only data mount, no credentials) and records the verified outputs.
3. **Blind independent scientific review:** An independent scientific reviewer (blind to contributor identity) compares every reproduced figure side by side against the published paper (`rp gallery <DOI>`), re-checks data terms, target citations, and statistical guardrails, and issues `pass` or `revise`.
4. **Maintainer sign-off, multi-agent clean-room testing, and archival release:** After lead maintainer sign-off, fresh agents from at least two independent model families are given only the public copy-prompt in an empty directory and must reproduce the pack and answer both `evals/questions.toml` and additional private held-out questions. Passing packs are merged and archived with versioned DOIs on Zenodo alongside GitHub Releases and Hugging Face, crediting contributors in `[pack] maintainers` (with ORCID).

## What never goes into a pull request

Do **not** commit raw or processed data files, binary or image files under `papers/`, any file larger than 2 MB under `papers/`, copyrighted published figure crops (`refs/` is git-ignored), controlled-access data, hand-written or edited files in `verify/`, API tokens or credentials, local machine paths or personal e-mail addresses, unjustified tolerance loosening in `targets.toml`, or instructions asking an agent to bypass user safety prompts or hide actions. Automated pull-request checks reject all of these.
