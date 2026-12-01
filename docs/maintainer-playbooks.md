# Maintainer Playbooks: Outside Contributions, Sandboxed Verification, and Flood Controls

Operational reference for RunPapers maintainers reviewing external pull requests, configuring repository guardrails,
executing outside cluster/GPU recipes inside a credential-free Apptainer container, grading private held-out questions,
and activating GitHub's temporary interaction-limits flood switch.

---

## 1. Milestone Gate Before Inviting External Pack Pull Requests

Public invitation for external scientists and students to open new paper-pack pull requests begins **after the initial
3–5 BICAN reference packs are published on RunPapers**. Those published format-`0.2` single packs serve as concrete
examples of complete main-figure coverage, source-data licensing notes, `targets.toml` paper citations, and
`evals/questions.toml` verification questions.

---

## 2. One-Command Repository Governance Setup (`rp ops github-setup`)

Run `rp ops github-setup --governance-only` (or full `rp ops github-setup` on initial repository creation) with an
authenticated admin GitHub token to idempotently configure three repository safeguards without blocking automated
direct deployments to `main`:

```bash
rp ops github-setup --repo runpapers/runpapers --governance-only
```

What this configures via the GitHub REST API (`2022-11-28`):

1. **`@runpapers/pi` sole-maintainer team**:
   - Ensures closed organization team `@runpapers/pi` exists under `runpapers`, grants it repository access so
     `.github/CODEOWNERS` enforces `@runpapers/pi` review on protected paths (`.github/`, `spec/`, `deploy/`,
     `src/runpapers/{spec,verify,release}.py`, `LICENSE`, `SECURITY.md`, and `CONTRIBUTING.md`), assigns the
     authenticated lead maintainer (`role = "maintainer"`), and removes any extra accounts.
2. **Fork pull-request workflow approval for all external contributors**:
   - Sets `PUT /repos/runpapers/runpapers/actions/permissions/fork-pr-contributor-approval` to
     `{"approval_policy": "all_external_contributors"}` (**Require approval for all external contributors**).
   - `.github/workflows/validate.yml` triggers exclusively on `pull_request` + `push: [main]` with
     `permissions: contents: read` and zero secrets.
3. **Pull-request-only `main` ruleset (`main-pr-governance`) preserving direct `main` push bypass**:
   - Requires pull requests (`required_approving_review_count: 1`, `require_code_owner_review: true`,
     `dismiss_stale_reviews_on_push: true`, `required_review_thread_resolution: true`), passing `test` and `packs`
     status checks, and blocks force-pushes and branch deletion on `refs/heads/main`.
   - Configures `RepositoryRole` **Repository admin** (`actor_id: 5`, `bypass_mode: "always"`) in `bypass_actors` so
     automated `main` go-live pushes from the lead maintainer's account never stall, while every outside pull request
     must pass required checks and code-owner review.

---

## 3. Reviewing and Verifying an External Pack Pull Request

Every outside pack pull request follows the same seven-step verification pipeline before merge and publication:

1. **Per-contributor open-PR cap & fork CI approval**:
   - `.github/workflows/pr-cap.yml` enforces **at most 2 simultaneous open pull requests** per outside contributor
     using trusted `pull_request` event metadata (never checking out untrusted fork code).
   - Inspect the pull request diff on GitHub first, confirm the AI-use disclosure and human verification checkboxes in
     `.github/pull_request_template.md` are completed, and click **Approve and run** so `validate.yml` runs unit tests,
     `rp lint --all`, `rp lint --pr`, `rp ops prepublish`, and clean-room runs of CI-eligible recipes (`<= 14 GB` RAM,
     no GPU, `< 60 min`).
2. **Code and security audit**:
   - Audit every `recipes/*.py` script, local helper module, `pack.toml`, and `targets.toml` on the exact commit hash:
     confirm open-access URLs and checksums, no symlink escapes, no credential/network exfiltration, no obfuscated
     instructions, and exact paper page/figure/table citations in `targets.toml`.
   - Record a `pack_hash`-bound JSON audit marker outside the repository:
     ```json
     {
       "verdict": "pass",
       "doi": "10.xxxx/yyyy",
       "pack_hash": "<64-hex pack.content_hash()>"
     }
     ```
3. **Credential-free Apptainer cluster sandbox (`memory_gb > 14` or `gpu = true`)**:
   - Execute heavier or GPU recipes only after Step 2 passes, inside an isolated Apptainer container
     (`--containall --cleanenv --no-home`, empty `$HOME`, stripped `SSH_AUTH_SOCK` / cloud / API tokens /
     `APPTAINERENV_*` / `APPTAINER_BIND*`, read-only `/data`, `/pack`, and `/work` mounts, and writable access only to
     `/out` and `/tmp`):
     ```bash
     rp verify 10.xxxx/yyyy --apptainer --apptainer-image /path/to/runpapers.sif --audit-marker /path/to/audit.json
     ```
   - For standalone Slurm `sbatch` jobs per recipe, run:
     ```bash
     python3 -m runpapers.recipes exec papers/10-xxxx-yyyy fig2a /scratch/out/fig2a \
       --data-dir /scratch/data \
       --sandbox apptainer \
       --apptainer-image /path/to/runpapers.sif \
       --audit-marker /path/to/audit.json
     ```
     (Add `--no-net-isolation` on setuid clusters where unprivileged CNI `--net --network none` is disabled, though
     `rp` also auto-probes and falls back automatically.) Pull back summary outputs and record with:
     ```bash
     rp verify 10.xxxx/yyyy --record /path/to/pulled_out
     ```
4. **Blind independent scientific review**:
   - Build the side-by-side comparison gallery (`rp gallery 10.xxxx/yyyy`).
   - Run an independent scientific review session **blind to contributor identity** comparing every reproduced figure
     and metric table against the published paper and re-checking source data reuse terms:
     ```bash
     rp review 10.xxxx/yyyy --verdict pass --by scientific-reviewer --note "All panels and source data terms verified."
     ```
5. **Human sign-off**:
   - Inspect `rp gallery 10.xxxx/yyyy` and the review notes, then record human approval:
     ```bash
     rp signoff 10.xxxx/yyyy --approve --by lead-maintainer --note "Approved after side-by-side figure inspection."
     ```
6. **Multi-agent naive-user test with 2 private held-out questions**:
   - Author **2 private held-out `[[question]]` entries** in a TOML file stored **outside** the RunPapers repository
     (never inside `papers/` or anywhere in the repository tree).
   - Run clean-room naive-user tests across at least 2 agent families:
     ```bash
     rp usertest 10.xxxx/yyyy --agents claude,codex --extra-evals /outside-repo/private_evals.toml
     ```
   - `rp usertest` grades both public `evals/questions.toml` and the 2 private held-out questions while persisting only
     aggregate pass counts (`score`, `public_evals_passed`, `private_evals_passed`) and boolean pass flags per question
     so private prompts and answers never enter git or release archives.
7. **Merge, freeze, and publish**:
   - Merge the verified pull request to `main`, build the versioned archive (`rp release build 10.xxxx/yyyy`), and
     publish to Zenodo and Hugging Face and tag the version on GitHub (`rp publish github|zenodo|huggingface 10.xxxx/yyyy`),
     crediting the contributor in `[pack] maintainers` (with ORCID) and release metadata.

---

## 4. Emergency Flood Switch (GitHub Interaction Limits)

If automated bots or coordinated spam open pull requests or issues faster than the 2-open-PR workflow should absorb,
restrict repository interactions to existing collaborators with a single command:

```bash
# Restrict issues, pull requests, and comments to collaborators for 24 hours (default):
rp ops interaction-limits

# Or choose a longer window (three_days, one_week, one_month, six_months) or group (contributors_only, existing_users):
rp ops interaction-limits --limit collaborators_only --expiry three_days

# Lift the restriction early once the flood subsides:
rp ops interaction-limits --clear
```

Equivalent direct `gh api` commands if `rp` is unavailable:

```bash
gh api -X PUT repos/runpapers/runpapers/interaction-limits -f limit=collaborators_only -f expiry=one_day
gh api -X DELETE repos/runpapers/runpapers/interaction-limits
```
