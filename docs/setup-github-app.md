# Setting up the `runpapers-bot` GitHub App

For the maintainer. One 10-minute browser setup to create the least-privilege `runpapers-bot` GitHub App under the
`runpapers` organization and store its credentials on the maintainer desktop.

Until these files are created, `runpapers.outbox` operates cleanly in Mode 1 (`drafts`), keeping queued and approved
drafts in the local outbox without making network writes.

---

## 1. Register `runpapers-bot` on GitHub (5 minutes)

1. Sign in to GitHub and open **Organization settings -> Developer settings -> GitHub Apps -> New GitHub App**:
   `https://github.com/organizations/runpapers/settings/apps/new`
2. Fill in the basic details:
   - **GitHub App name**: `runpapers-bot`
   - **Homepage URL**: `https://runpapers.com`
   - **Description**: `Automated status updates and screened website issue intake for RunPapers.`
3. **Webhook**:
   - Uncheck **Active** (RunPapers runs deterministic desktop outbox commands and receives no inbound webhooks).
4. **Repository permissions** (grant **only** these permissions; leave every other permission at `No access`):
   - **Issues**: `Read and write`
   - **Pull requests**: `Read and write`
   - **Metadata**: `Read-only` (selected automatically)
   - Verify **Contents**, **Workflows**, **Actions**, **Checks**, **Administration**, **Packages**, and **Environments**
     are all `No access`.
5. **Organization & Account permissions**:
   - Leave all permissions at `No access`.
6. **Where can this GitHub App be installed?**:
   - Select **Only on this account** (`runpapers`) -> click **Create GitHub App**.
7. Record the numeric **App ID** shown near the top of the new App's General settings page.

---

## 2. Generate the private key and install on `runpapers/runpapers` (3 minutes)

1. Scroll down the App's **General** page to **Private keys** -> click **Generate a private key**. GitHub downloads a
   `runpapers-bot.<date>.private-key.pem` file to your computer.
2. In the left sidebar of the App settings page, click **Install App** -> click **Install** next to `runpapers`.
3. Choose **Only select repositories**, select `runpapers/runpapers`, and click **Install**.
4. Copy the numeric **Installation ID** from the browser address bar:
   `https://github.com/organizations/runpapers/settings/installations/<INSTALLATION_ID>`

---

## 3. Store `0600` credentials on the desktop (2 minutes)

Store both files in `~/.config/runpapers/` with mode `0600` (never inside the repository and never in GitHub Actions
secrets). Only `python3 -m runpapers.outbox send` reads these files, minting a short-lived installation token in memory
after re-validating repository, action, leak, mention, template, and rate-limit rules:

```bash
mkdir -p ~/.config/runpapers && chmod 700 ~/.config/runpapers
mv ~/Downloads/runpapers-bot.*.private-key.pem ~/.config/runpapers/github_app.pem
chmod 600 ~/.config/runpapers/github_app.pem

cat > ~/.config/runpapers/github_app.json <<'EOF'
{
  "app_id": "<APP_ID>",
  "installation_id": "<INSTALLATION_ID>"
}
EOF
chmod 600 ~/.config/runpapers/github_app.json
```

---

## 4. Verify and operate

- Inspect queued drafts without touching GitHub:
  ```bash
  python3 -m runpapers.outbox list --status pending --json
  python3 -m runpapers.outbox validate --json
  ```
- Send a single approved draft (re-validates schema, leak/mention rules, `0600` key permissions, and 20/hour + 1/24h
  per-issue rate limits before posting as `runpapers-bot[bot]`):
  ```bash
  python3 -m runpapers.outbox send --id <draft-id> --json
  ```
- Emergency kill switch (drops every category back to Mode 1 `drafts` and blocks `--auto` sends immediately):
  ```bash
  python3 -m runpapers.outbox pause --reason "manual review"
  ```
