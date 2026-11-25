# Setting up PyPI Trusted Publishing and the MCP Registry DNS proof

For the maintainer. Two one-time browser steps (~5 minutes each) before publishing `runpapers 0.1.0`. Neither step
creates a long-lived API token in GitHub, and neither grants DNS editing rights to automated scripts.

---

## Part 1: PyPI Trusted Publisher (`pypi.org`, 5 minutes)

`.github/workflows/pypi.yml` publishes `runpapers` to PyPI using OpenID Connect (OIDC) Trusted Publishing whenever a
semver tool tag (`v0.1.0`, `v0.1.1`, ...) is pushed during a release. Automated go-live pushes `main` only and never
pushes git tags, and pack release tags (`pack/<doi-slug>/v*`) never trigger `pypi.yml`.

1. **Create the `pypi` environment on GitHub**:
   - Open `https://github.com/runpapers/runpapers/settings/environments` -> **New environment**.
   - Name: `pypi` -> **Configure environment**.
   - Optional hardening: under **Deployment branches and tags**, select **Selected branches and tags** and add tag
     pattern `v*` (and enable **Required reviewers** if you want a manual click on GitHub before each PyPI upload).
2. **Register the pending Trusted Publisher on PyPI**:
   - Sign in at `https://pypi.org` (enable 2FA if prompted) and open **Your account -> Publishing**
     (`https://pypi.org/manage/account/publishing/`).
   - Scroll to **Add a new pending publisher** and enter these exact values:
     - **PyPI Project Name**: `runpapers`
     - **Owner**: `runpapers`
     - **Repository name**: `runpapers`
     - **Workflow name**: `pypi.yml`
     - **Environment name**: `pypi`
   - Click **Add**.
3. **At launch**:
   - Pushing tag `v0.1.0` triggers `pypi.yml`, which verifies version alignment across `pyproject.toml`,
     `src/runpapers/__init__.py`, and `server.json`, runs all Python and Node tests, smoke-tests the built wheel in an
     isolated environment without `git`, and publishes `runpapers 0.1.0` to PyPI.
   - Once `https://pypi.org/pypi/runpapers/0.1.0/json` resolves, switch `[site] install_cmd` in `runpapers.toml` to
     `"uvx runpapers"` (`release.switch_install_cmd_to_pypi`).

---

## Part 2: Cloudflare DNS TXT record for the MCP Registry (`com.runpapers/runpapers`, 5 minutes)

The repository root carries `server.json` (`com.runpapers/runpapers`, invoking `uvx runpapers mcp` over `stdio`) and
`README.md` carries `<!-- mcp-name: com.runpapers/runpapers -->` for PyPI package ownership verification. Domain
ownership of `runpapers.com` is proved with a single Ed25519 public key in DNS while keeping the private key on the
maintainer desktop (`0600`).

1. **Generate the Ed25519 keypair once on the desktop**:
   ```bash
   mkdir -p ~/.config/runpapers && chmod 700 ~/.config/runpapers
   openssl genpkey -algorithm Ed25519 -out ~/.config/runpapers/mcp_registry_key
   chmod 600 ~/.config/runpapers/mcp_registry_key
   PUB=$(openssl pkey -in ~/.config/runpapers/mcp_registry_key -pubout -outform DER | tail -c 32 | base64 | tr -d '\n')
   echo "v=MCPv1; k=ed25519; p=$PUB"
   ```
2. **Add the apex `TXT` record in Cloudflare DNS**:
   - Sign in at `https://dash.cloudflare.com` -> **runpapers.com -> DNS -> Records -> Add record**:
     - **Type**: `TXT`
     - **Name**: `@` (`runpapers.com`)
     - **Content**: `"v=MCPv1; k=ed25519; p=<base64-pubkey>"` (the line printed in step 1)
     - **TTL**: Auto
   - Click **Save**, then confirm propagation from a terminal:
     ```bash
     dig +short TXT runpapers.com
     ```
3. **Publish `server.json` once PyPI `0.1.0` is live**:
   - MCP Registry versions are immutable, so always confirm `uvx runpapers==0.1.0 --version` works from PyPI first.
   - Authenticate with the desktop Ed25519 key and publish from the repository root:
     ```bash
     KEY_HEX=$(openssl pkey -in ~/.config/runpapers/mcp_registry_key -outform DER | tail -c 32 | od -An -tx1 | tr -d ' \n')
     mcp-publisher login dns --domain runpapers.com --private-key "$KEY_HEX"
     mcp-publisher publish
     ```
   - Verify the listing at `https://registry.modelcontextprotocol.io/v0/servers?search=com.runpapers/runpapers`.
