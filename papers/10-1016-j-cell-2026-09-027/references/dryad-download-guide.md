# Free Dryad Download Guide (`10.5061/dryad.gxd25483c`)

The nine processed human basal ganglia spatial transcriptomics AnnData matrices (`6` MERFISH+ sections totaling `4,691,940` cells and `3` Stereo-seq sections totaling `3,281,615` cells) plus `README.md` from Berackey et al. (*Cell* 2026, `10.1016/j.cell.2026.09.027`) are archived on the **Dryad Digital Repository** under the **CC0-1.0 Public Domain Dedication** (`https://datadryad.org/dataset/doi:10.5061/dryad.gxd25483c`, version `3` / internal version ID `468881`, `9,345,528,265` bytes total).

**Cost:** ORCID registration, Dryad login, Dryad API account creation, and all downloads of this CC0-1.0 dataset are **100% free** for every researcher worldwide.

**Why `pack.toml` marks these ten files `access = "controlled"`:** Dryad's REST API v2 (`/api/v2/files/<FILE_ID>/download`) requires an OAuth Bearer token (`HTTP 401` without authentication), enforces a rate limit of roughly three file downloads per short window (`HTTP 429`), and redirects authorized requests to short-lived signed Amazon S3 URLs, while browser download streams sit behind AWS WAF. Because unattended anonymous HTTP fetches cannot bypass Dryad's token check, you download the files once using your own free ORCID-linked Dryad account and place them flat inside `$RP_DATA_DIR`.

---

## Option 1 — Automated Free Dryad API Download (Recommended for Clusters and Workstations)

### Step 1: Sign in to Dryad with a Free ORCID iD
1. If you do not already have an ORCID iD, register for free at `https://orcid.org/register`.
2. Open `https://datadryad.org`, click **Login** (top right), and choose **Sign in with ORCID**.

### Step 2: Create a Free Dryad API Account (`client_id` and `client_secret`)
1. While logged in to `https://datadryad.org`, open **My account** -> **API accounts**.
2. Click **Create a Dryad API account** (free; no institutional fee or review required).
3. Copy your **Application ID** (`DRYAD_CLIENT_ID`) and **Secret** (`DRYAD_CLIENT_SECRET`). Treat both strings like a password and never commit them to version control.

### Step 3: Exchange Credentials for a 10-Hour OAuth Bearer Token
Export your credentials in your shell and request a short-lived Bearer token via `POST https://datadryad.org/oauth/token`:

```bash
export DRYAD_CLIENT_ID="your-application-id"
export DRYAD_CLIENT_SECRET="your-application-secret"
export RP_DATA_DIR="/path/to/your/flat_rp_data"
mkdir -p "$RP_DATA_DIR"

TOKEN=$(curl -fsS -X POST "https://datadryad.org/oauth/token" \
  -H "Content-Type: application/x-www-form-urlencoded;charset=UTF-8" \
  -d "client_id=${DRYAD_CLIENT_ID}&client_secret=${DRYAD_CLIENT_SECRET}&grant_type=client_credentials" \
  | python3 -c 'import json, sys; print(json.load(sys.stdin)["access_token"])')
```

### Step 4: Download All 10 Files with Rate-Limit Backoff and SHA-256 Verification
Dryad allows roughly three file downloads per window before returning `HTTP 429`. The loop below preserves Dryad's exact flat filenames (including Dryad's upstream `MERFSIH` typo and `Donor3_AP19_Stereoseq_adata.h5ad`), pauses automatically between files and on `HTTP 429`, and verifies every file's byte count and SHA-256 digest:

```bash
set -euo pipefail

declare -a FILES=(
  "5006074|Donor1_AP18_MERFSIH_adata.h5ad|1023810019|464eecc5a18d453b63f5b7b2663960b97c95f0369643576b8ee343ab5209ee36"
  "5006075|Donor1_AP18_Stereoseq_adata.h5ad|1290169249|d931f4a8dd55399045490de1787fe1e3f797f33b9bc9cba60aec226bf92d2953"
  "5006076|Donor3_AP18_MERFSIH_adata.h5ad|588631318|5e1bce65cb542b302195eb67216a9a26307a501ed57a32bed26873b1b247f4a7"
  "5006077|Donor2_AP21_Stereoseq_adata.h5ad|820955878|8e334cbd3a880f3bfff148b68cfba464b63f904098f355f6ac6cd84b6468f74f"
  "5006078|Donor1_AP34_MERFSIH_adata.h5ad|1522951859|53b1e015ab71026bab2a60ba6aac7fa26e29498a0e1f0ad89daa215c6a0b49eb"
  "5006079|Donor3_AP19_Stereoseq_adata.h5ad|1043994172|a9367a3c9e79426e5be800a4daa47518cf1b6991d03a0b6dc6c9a775a188867b"
  "5006080|Donor4_AP19_MERFSIH_adata.h5ad|649978613|52c541ed988748129846219728a41948c29b47becc6c1b17347048144691a431"
  "5006081|Donor3_AP34_MERFSIH_adata.h5ad|1014056081|ca5308a088b672df676e06e46e367f82e15852cb3c3e1be816f895f969807903"
  "5006082|Donor4_AP26_MERFSIH_adata.h5ad|1390975832|8f6f3e8cfaed67f4e904bfb7f6e6e4f894a45a5d1b98ba9c574ad6db1e28d9dd"
  "5006086|README.md|5244|e4cfa36841c57a091398609826e8cecd2e4562b6040a5e96fb7753c4e36c781d"
)

for entry in "${FILES[@]}"; do
  IFS="|" read -r fid fname expected_bytes expected_sha <<< "$entry"
  dest="${RP_DATA_DIR}/${fname}"

  if [ -f "$dest" ]; then
    got_sha=$(sha256sum "$dest" | awk '{print $1}')
    if [ "$got_sha" = "$expected_sha" ]; then
      echo "OK (cached): $fname"
      continue
    fi
    echo "Checksum mismatch on existing $fname; re-downloading..."
    rm -f "$dest"
  fi

  attempt=1
  while [ "$attempt" -le 8 ]; do
    echo "Downloading $fname (file ID $fid, attempt $attempt)..."
    http_code=$(curl -sS -L -w "%{http_code}" \
      -H "Authorization: Bearer ${TOKEN}" \
      -o "${dest}.part" \
      "https://datadryad.org/api/v2/files/${fid}/download")

    if [ "$http_code" = "200" ]; then
      mv "${dest}.part" "$dest"
      break
    fi

    rm -f "${dest}.part"
    if [ "$http_code" = "429" ]; then
      wait_s=$((attempt * 45))
      echo "Dryad rate limit (HTTP 429) on $fname; waiting ${wait_s}s..."
      sleep "$wait_s"
      attempt=$((attempt + 1))
    else
      echo "Unexpected HTTP $http_code for $fname (check token expiry or network)." >&2
      exit 1
    fi
  done

  got_bytes=$(wc -c < "$dest")
  got_sha=$(sha256sum "$dest" | awk '{print $1}')
  if [ "$got_bytes" -ne "$expected_bytes" ] || [ "$got_sha" != "$expected_sha" ]; then
    echo "Verification failed for $fname: bytes=$got_bytes sha256=$got_sha" >&2
    exit 1
  fi
  echo "Verified: $fname ($got_bytes bytes)"
  sleep 25
done
```

---

## Option 2 — Interactive Web Browser Download (Alternative)

1. Open `https://datadryad.org/dataset/doi:10.5061/dryad.gxd25483c` in a web browser (sign in with ORCID if prompted).
2. Click **Download dataset** (or download each of the 10 individual files listed in the table below).
3. Unzip the archive (if downloaded as a ZIP bundle) and place all 10 files directly in `$RP_DATA_DIR` with **flat filenames** (no subdirectories) matching the exact spellings in the table below.
4. Verify integrity locally with `sha256sum`:

```bash
cd "$RP_DATA_DIR"
sha256sum -c <<'EOF'
464eecc5a18d453b63f5b7b2663960b97c95f0369643576b8ee343ab5209ee36  Donor1_AP18_MERFSIH_adata.h5ad
d931f4a8dd55399045490de1787fe1e3f797f33b9bc9cba60aec226bf92d2953  Donor1_AP18_Stereoseq_adata.h5ad
5e1bce65cb542b302195eb67216a9a26307a501ed57a32bed26873b1b247f4a7  Donor3_AP18_MERFSIH_adata.h5ad
8e334cbd3a880f3bfff148b68cfba464b63f904098f355f6ac6cd84b6468f74f  Donor2_AP21_Stereoseq_adata.h5ad
53b1e015ab71026bab2a60ba6aac7fa26e29498a0e1f0ad89daa215c6a0b49eb  Donor1_AP34_MERFSIH_adata.h5ad
a9367a3c9e79426e5be800a4daa47518cf1b6991d03a0b6dc6c9a775a188867b  Donor3_AP19_Stereoseq_adata.h5ad
52c541ed988748129846219728a41948c29b47becc6c1b17347048144691a431  Donor4_AP19_MERFSIH_adata.h5ad
ca5308a088b672df676e06e46e367f82e15852cb3c3e1be816f895f969807903  Donor3_AP34_MERFSIH_adata.h5ad
8f6f3e8cfaed67f4e904bfb7f6e6e4f894a45a5d1b98ba9c574ad6db1e28d9dd  Donor4_AP26_MERFSIH_adata.h5ad
e4cfa36841c57a091398609826e8cecd2e4562b6040a5e96fb7753c4e36c781d  README.md
EOF
```

---

## Complete File Manifest & Critical Naming Guardrails

Do **not** rename any of the files below; the pack recipes expect Dryad's exact published filenames and handle all upstream naming quirks internally:

| Pack `data` ID | Dryad File ID | Exact Flat Filename | Exact Bytes | True Biological Donor & AP Level |
|---|---:|---|---:|---|
| `dryad-merfish-d1-ap18` | `5006074` | `Donor1_AP18_MERFSIH_adata.h5ad` | `1,023,810,019` | Donor #1 (Case 1311), AP18 (`MERFSIH` spelling preserved) |
| `dryad-stereoseq-d1-ap18` | `5006075` | `Donor1_AP18_Stereoseq_adata.h5ad` | `1,290,169,249` | Donor #1 (Case 1311), AP18 (`chip3` + `chip4`) |
| `dryad-merfish-d3-ap18` | `5006076` | `Donor3_AP18_MERFSIH_adata.h5ad` | `588,631,318` | **Donor #3 (Case 3924), AP18** (`obs['AP_level']` erroneously stores `'34a'`) |
| `dryad-stereoseq-d2-ap21` | `5006077` | `Donor2_AP21_Stereoseq_adata.h5ad` | `820,955,878` | Donor #2 (Case 5129), AP21 (`chip11`) |
| `dryad-merfish-d1-ap34` | `5006078` | `Donor1_AP34_MERFSIH_adata.h5ad` | `1,522,951,859` | Donor #1 (Case 1311), AP34 |
| `dryad-stereoseq-d4-ap19` | `5006079` | `Donor3_AP19_Stereoseq_adata.h5ad` | `1,043,994,172` | **Donor #4 (Case 2724), AP19** (filename says `Donor3` by mistake; internal `Donor_local_ID` is `Donor_2724_anterior`, `chip5`) |
| `dryad-merfish-d4-ap19` | `5006080` | `Donor4_AP19_MERFSIH_adata.h5ad` | `649,978,613` | Donor #4 (Case 2724), AP19 (`X` stored as `float32`, unlike `float64` in the other 5 MERFISH+ files) |
| `dryad-merfish-d3-ap34` | `5006081` | `Donor3_AP34_MERFSIH_adata.h5ad` | `1,014,056,081` | **Donor #3 (Case 3924), AP34** (`obs['AP_level']` erroneously stores `'18a'`) |
| `dryad-merfish-d4-ap26` | `5006082` | `Donor4_AP26_MERFSIH_adata.h5ad` | `1,390,975,832` | Donor #4 (Case 2724), AP26 |
| `dryad-readme` | `5006086` | `README.md` | `5,244` | Dryad archive documentation |
