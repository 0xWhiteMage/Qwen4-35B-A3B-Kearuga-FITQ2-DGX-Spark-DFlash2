#!/usr/bin/env bash
# Provision a fresh Lium GB10 pod for the TensorFold lever benchmark.
# Uses only public GitHub/Hugging Face artifacts; never copy credentials or tokens to the pod.
set -euo pipefail

BENCH_ROOT="${BENCH_ROOT:-/opt/bench}"
TF_REPO="${TF_REPO:-https://github.com/0xWhiteMage/TensorFold.git}"
TF_BRANCH="${TF_BRANCH:-serve/kearuga-qwen4-fitq2-dflash2}"
TF_SRC_DIR="${TF_SRC_DIR:-tf-src}"
RECIPE_REPO="${RECIPE_REPO:-https://github.com/0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-DGX-Spark-DFlash2.git}"
RECIPE_REF="${RECIPE_REF:-main}"
TARGET_REPO="${TARGET_REPO:-0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw}"
TARGET_DIR_NAME="${TARGET_DIR_NAME:-kearuga-fitq2}"
TARGET_REV="${TARGET_REV:-}"
if [ -z "$TARGET_REV" ]; then
  case "$TARGET_REPO" in
    0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw) TARGET_REV="5a176f10fa0fec3be70a9566789ceb372b9ba26f" ;;
    Qwen/Qwen4-35B-A3B-FP8) TARGET_REV="96ea0a8503cae69ab63ba4710bce595e50d2998e" ;;
    *) TARGET_REV="main" ;;
  esac
fi
DRAFTER_REPO="${DRAFTER_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}"
DRAFTER_REV="${DRAFTER_REV:-}"
if [ -z "$DRAFTER_REV" ]; then
  case "$DRAFTER_REPO" in
    RadixArk/Qwen4-35B-A3B-Dflash2) DRAFTER_REV="162f0a55c9d0649a91eaf7d4514df15f6c5c95c8" ;;
    *) DRAFTER_REV="main" ;;
  esac
fi
DRAFTER_SHA256="${DRAFTER_SHA256:-50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d}"
export TARGET_REPO TARGET_DIR_NAME TARGET_REV DRAFTER_REPO DRAFTER_REV
if [ "$TF_SRC_DIR" = "tf-src" ]; then
  RECEIPT_SUFFIX=""
else
  RECEIPT_SUFFIX="-$TF_SRC_DIR"
fi
LOG_DIR="$BENCH_ROOT/logs/$TF_SRC_DIR"
TARGET_CHECK_FILE="$BENCH_ROOT/target-sha256-check$RECEIPT_SUFFIX.txt"
DRAFTER_CHECK_FILE="$BENCH_ROOT/drafter-sha256-check$RECEIPT_SUFFIX.txt"
ZIG_URL="${ZIG_URL:-https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz}"
ZIG_DIR="${ZIG_DIR:-$BENCH_ROOT/zig-aarch64-linux-0.17.0}"

SUDO=""
if [ "$(id -u)" != 0 ]; then SUDO=sudo; fi

echo "=== pod setup start $(date -u +%FT%TZ) ==="
uname -a
nvidia-smi || true

export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq ca-certificates curl git xz-utils python3 python3-pip >/dev/null

$SUDO mkdir -p "$BENCH_ROOT"
$SUDO chown "$(id -u):$(id -g)" "$BENCH_ROOT"
cd "$BENCH_ROOT"

if [ ! -x "$ZIG_DIR/zig" ]; then
  echo "=== downloading Zig 0.17 aarch64 ==="
  curl -fL --retry 3 -o zig.tar.xz "$ZIG_URL"
  tar -xf zig.tar.xz
  rm zig.tar.xz
fi
"$ZIG_DIR/zig" version

NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
if [ ! -x "$NVCC" ]; then
  echo "nvcc missing at $NVCC" >&2
  exit 1
fi
"$NVCC" --version | tee nvcc-version.txt

if ! python3 - <<'PY'
import huggingface_hub
print('huggingface_hub', huggingface_hub.__version__)
PY
then
  python3 -m pip install --user -q huggingface_hub hf_xet
fi
python3 - <<'PY' >/dev/null 2>&1 || python3 -m pip install --user -q hf_xet >/dev/null 2>&1 || true
import hf_xet
PY

clone_if_missing() {
  local url="$1" dest="$2" branch="${3:-}"
  if [ ! -d "$dest/.git" ]; then
    if [ -n "$branch" ]; then
      git clone --depth 1 --branch "$branch" "$url" "$dest"
    else
      git clone --depth 1 "$url" "$dest"
    fi
  fi
}

echo "=== cloning sources ==="
clone_if_missing "$TF_REPO" "$TF_SRC_DIR" "$TF_BRANCH"
clone_if_missing "$RECIPE_REPO" recipe ""
git -C "$TF_SRC_DIR" fetch --depth 1 origin "$TF_BRANCH" || true
git -C "$TF_SRC_DIR" checkout FETCH_HEAD 2>/dev/null || git -C "$TF_SRC_DIR" checkout "$TF_BRANCH"
if [ "$RECIPE_REF" != "main" ]; then
  git -C recipe fetch --depth 1 origin "$RECIPE_REF"
  git -C recipe checkout FETCH_HEAD
fi

TF_COMMIT_FILE="tf-commit.txt"
if [ "$TF_SRC_DIR" != "tf-src" ]; then TF_COMMIT_FILE="tf-commit-$TF_SRC_DIR.txt"; fi
git -C "$TF_SRC_DIR" rev-parse HEAD | tee "$TF_COMMIT_FILE"
git -C recipe rev-parse HEAD | tee recipe-commit.txt

download_target() {
  python3 - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    __import__('os').environ.get('TARGET_REPO', '0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw'),
    revision=__import__('os').environ.get('TARGET_REV') or None,
    local_dir='/opt/bench/models/' + __import__('os').environ.get('TARGET_DIR_NAME', 'kearuga-fitq2'),
    max_workers=8,
)
PY
  cd "/opt/bench/models/$TARGET_DIR_NAME"
  if [ -f SHA256SUMS ]; then
    grep -v '^[[:space:]]*$' SHA256SUMS | sha256sum -c - > "$TARGET_CHECK_FILE"
    echo TARGET_SHA256_OK
  else
    python3 - <<'PY'
import concurrent.futures, hashlib, json, os, urllib.request
repo = os.environ['TARGET_REPO']
rev = os.environ.get('TARGET_REV') or 'main'
root = '/opt/bench/models/' + os.environ.get('TARGET_DIR_NAME', 'kearuga-fitq2')
url = 'https://huggingface.co/api/models/' + repo + '/revision/' + rev + '?blobs=true'
meta = json.load(urllib.request.urlopen(url, timeout=60))
entries = []
for f in meta.get('siblings', []):
    lfs = f.get('lfs') or {}
    if lfs.get('sha256'):
        entries.append((f['rfilename'], lfs['sha256'], f.get('size') or 0))
if not entries:
    raise SystemExit('no LFS sha256 entries in target metadata')
def one(item):
    name, want, size = item
    path = os.path.join(root, name)
    if not os.path.exists(path):
        raise RuntimeError('missing ' + name)
    if size and os.path.getsize(path) != size:
        raise RuntimeError('size mismatch ' + name)
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(16 * 1024 * 1024), b''):
            h.update(chunk)
    got = h.hexdigest()
    if got != want:
        raise RuntimeError('sha256 mismatch ' + name)
    return name + '  ' + got
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    lines = list(ex.map(one, entries))
with open(os.environ.get('TARGET_CHECK_FILE', '/opt/bench/target-sha256-check.txt'), 'w') as out:
    out.write('target_repo=' + repo + '\nrevision=' + rev + '\n' + '\n'.join(lines) + '\n')
print('TARGET_LFS_SHA256_OK files=' + str(len(entries)))
PY
  fi
}

download_drafter() {
  python3 - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    __import__('os').environ.get('DRAFTER_REPO', 'RadixArk/Qwen4-35B-A3B-Dflash2'),
    revision=__import__('os').environ.get('DRAFTER_REV') or None,
    local_dir='/opt/bench/models/dflash2-radixark-bf16',
    max_workers=4,
)
PY
  cd /opt/bench/models/dflash2-radixark-bf16
  echo "$DRAFTER_SHA256  model.safetensors" | sha256sum -c - > "$DRAFTER_CHECK_FILE"
  echo DRAFTER_SHA256_OK
}

download_tokenizers() {
  local dest="/opt/bench/$TF_SRC_DIR/zig-out/native/share/tensorfold/tokenizers/qwen4-ultra"
  mkdir -p "$dest"
  curl -fL --retry 3 -o "$dest/tokenizer.json" \
    https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/tokenizer-compat/tokenizer.json
  curl -fL --retry 3 -o "$dest/chat_template.jinja" \
    https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/tokenizer-compat/chat_template.jinja
  (
    cd "$dest"
    echo 'acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e  tokenizer.json' | sha256sum -c -
    echo '33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0  chat_template.jinja' | sha256sum -c -
  )
  echo TOKENIZERS_SHA256_OK
}

build_tensorfold() {
  cd "/opt/bench/$TF_SRC_DIR"
  /opt/bench/zig-aarch64-linux-0.17.0/zig build -Dgpu=spark -Dnvcc="$NVCC"
  "/opt/bench/$TF_SRC_DIR/zig-out/native/bin/tensorfold-native" --version
  echo TENSORFOLD_BUILD_OK
}

echo "=== parallel build/downloads ==="
mkdir -p models "$LOG_DIR"
export TARGET_CHECK_FILE
download_target > "$LOG_DIR/download-target.log" 2>&1 & pid_target=$!
download_drafter > "$LOG_DIR/download-drafter.log" 2>&1 & pid_drafter=$!
build_tensorfold > "$LOG_DIR/build-tensorfold.log" 2>&1 & pid_build=$!

status=0
wait "$pid_target" || status=1
wait "$pid_drafter" || status=1
wait "$pid_build" || status=1
if [ "$status" = 0 ]; then
  download_tokenizers > "$LOG_DIR/download-tokenizers.log" 2>&1 || status=1
fi
if [ "$status" != 0 ]; then
  echo "=== setup failed; tails ===" >&2
  for f in "$LOG_DIR/download-target.log" "$LOG_DIR/download-drafter.log" "$LOG_DIR/download-tokenizers.log" "$LOG_DIR/build-tensorfold.log"; do
    echo "--- $f ---" >&2
    tail -80 "$f" >&2 || true
  done
  exit 1
fi

cp "$TARGET_CHECK_FILE" "$DRAFTER_CHECK_FILE" "$LOG_DIR/" 2>/dev/null || true
{
  echo "date_utc=$(date -u +%FT%TZ)"
  echo "tf_src_dir=$TF_SRC_DIR"
  echo "tf_commit=$(cat "$TF_COMMIT_FILE")"
  echo "recipe_commit=$(cat recipe-commit.txt)"
  echo "zig=$("$ZIG_DIR/zig" version)"
  echo "nvcc_path=$NVCC"
  echo "target_repo=$TARGET_REPO"
  echo "target_rev=$TARGET_REV"
  echo "target_dir_name=$TARGET_DIR_NAME"
  echo "drafter_repo=$DRAFTER_REPO"
  echo "drafter_rev=$DRAFTER_REV"
  echo "drafter_sha256=$DRAFTER_SHA256"
  nvidia-smi || true
} > "setup-receipt$RECEIPT_SUFFIX.txt"

test -x "/opt/bench/$TF_SRC_DIR/zig-out/native/bin/tensorfold-native"
test -f "/opt/bench/models/$TARGET_DIR_NAME/config.json"
test -f /opt/bench/models/dflash2-radixark-bf16/model.safetensors
test -f /opt/bench/recipe/scripts/tf_lever_abba.sh
touch "POD_SETUP_OK$RECEIPT_SUFFIX"
echo "POD_SETUP_OK root=$BENCH_ROOT id=$TF_SRC_DIR"
