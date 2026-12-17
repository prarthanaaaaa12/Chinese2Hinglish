#!/usr/bin/env bash
set -euo pipefail

REPO="${GITHUB_REPO:-prarthanaaaaa12/Chinese2Hinglish}"
TAG="${RELEASE_TAG:-v1.0-models}"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DL_DIR="${ROOT_DIR}/.release_cache/${TAG}"
WITH_APK=0

for arg in "$@"; do
  case "$arg" in
    --with-apk) WITH_APK=1 ;;
    *)
      echo "Usage: $0 [--with-apk]" >&2
      exit 1
      ;;
  esac
done

mkdir -p "$DL_DIR"
cd "$DL_DIR"

ASSETS=(
  "SHA256SUMS.txt"
  "android-onnx-models.tar"
  "laptop-opus-mt-zh-en-snyptr.tar"
  "laptop-nllb-bo-en-snyptr-v3.tar.part_aa"
  "laptop-nllb-bo-en-snyptr-v3.tar.part_ab"
)
if [[ "$WITH_APK" -eq 1 ]]; then
  ASSETS+=("SNYPTR-Translator-debug.apk")
fi

download_asset() {
  local name="$1"
  if [[ -f "$name" ]]; then
    echo "Already downloaded: $name"
    return 0
  fi
  if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
    echo "Downloading via gh: $name"
    gh release download "$TAG" --repo "$REPO" --pattern "$name" --dir "$DL_DIR"
  else
    echo "Downloading via curl: $name"
    curl -fL "https://github.com/${REPO}/releases/download/${TAG}/${name}" -o "${name}.tmp"
    mv "${name}.tmp" "$name"
  fi
}

for asset in "${ASSETS[@]}"; do
  download_asset "$asset"
done

verify_sha256() {
  local file="$1"
  local expected
  expected="$(grep "  ${file}$" SHA256SUMS.txt | awk '{print $1}')"
  if [[ -z "$expected" ]]; then
    echo "Missing checksum entry for $file" >&2
    return 1
  fi
  local actual
  if command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  else
    actual="$(sha256sum "$file" | awk '{print $1}')"
  fi
  if [[ "$actual" != "$expected" ]]; then
    echo "Checksum mismatch for $file: expected $expected, got $actual" >&2
    return 1
  fi
  echo "Verified SHA-256: $file"
}

for asset in "${ASSETS[@]}"; do
  if [[ "$asset" != "SHA256SUMS.txt" ]]; then
    verify_sha256 "$asset"
  fi
done

echo "Extracting Android ONNX models into android-app/app/src/main/assets/models/ ..."
mkdir -p "${ROOT_DIR}/android-app/app/src/main/assets/models"
tar -xf "${DL_DIR}/android-onnx-models.tar" -C "${ROOT_DIR}/android-app/app/src/main/assets/models"

echo "Extracting laptop checkpoints into laptop-studio/checkpoints/ ..."
mkdir -p "${ROOT_DIR}/laptop-studio/checkpoints"
tar -xf "${DL_DIR}/laptop-opus-mt-zh-en-snyptr.tar" -C "${ROOT_DIR}/laptop-studio/checkpoints"
cat "${DL_DIR}"/laptop-nllb-bo-en-snyptr-v3.tar.part_* | tar -xf - -C "${ROOT_DIR}/laptop-studio/checkpoints"

if [[ "$WITH_APK" -eq 1 ]]; then
  cp "${DL_DIR}/SNYPTR-Translator-debug.apk" "${ROOT_DIR}/SNYPTR-Translator-debug.apk"
  echo "APK saved to ${ROOT_DIR}/SNYPTR-Translator-debug.apk"
fi

echo "Done! All models restored."
