#!/usr/bin/env bash
# Fetch pretrained baseline assets (SelaVPR, MixVPR, official DINOv2 SALAD).
# CricaVPR is downloaded by torch.hub on first use. Idempotent.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${REPO_ROOT}/env/bin/python"
if [ ! -x "${PYTHON}" ]; then
    PYTHON="$(command -v python3)"
fi
WEIGHTS="${REPO_ROOT}/weights"
mkdir -p "${WEIGHTS}" "${REPO_ROOT}/third_party"

download_gdrive() {
    local id="$1" dest="$2" label="$3"
    if [ -s "${dest}" ]; then
        echo "${label} already present ($(du -h "${dest}" | cut -f1))"
        return
    fi
    echo "Downloading ${label} to ${dest}"
    "${PYTHON}" -m gdown "${id}" -O "${dest}"
}

download_url() {
    local url="$1" dest="$2" label="$3"
    if [ -s "${dest}" ]; then
        echo "${label} already present ($(du -h "${dest}" | cut -f1))"
        return
    fi
    echo "Downloading ${label} to ${dest}"
    curl -L --fail --retry 3 -o "${dest}" "${url}"
}

SELAVPR_DIR="${REPO_ROOT}/third_party/SelaVPR"
if [ -d "${SELAVPR_DIR}/.git" ]; then
    echo "SelaVPR source already present at ${SELAVPR_DIR}"
else
    echo "Cloning SelaVPR into ${SELAVPR_DIR}"
    git clone --depth 1 https://github.com/Lu-Feng/SelaVPR.git "${SELAVPR_DIR}"
fi

download_gdrive "1vy05l0JTEgr6n8iSoz_P_yjWfEzFPAkV" \
    "${WEIGHTS}/SelaVPR_msls.pth" "SelaVPR MSLS checkpoint"
download_gdrive "1khiTUNzZhfV2UUupZoIsPIbsMRBYVDqj" \
    "${WEIGHTS}/mixvpr_512.ckpt" "MixVPR-512"
download_gdrive "1vuz3PvnR7vxnDDLQrdHJaOA04SQrtk5L" \
    "${WEIGHTS}/mixvpr_4096.ckpt" "MixVPR-4096"
download_url \
    "https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt" \
    "${WEIGHTS}/dino_salad.ckpt" "DINOv2 SALAD"

echo
echo "Assets ready under ${WEIGHTS}"
ls -la "${SELAVPR_DIR}/network.py" \
    "${WEIGHTS}/SelaVPR_msls.pth" \
    "${WEIGHTS}/mixvpr_512.ckpt" \
    "${WEIGHTS}/mixvpr_4096.ckpt" \
    "${WEIGHTS}/dino_salad.ckpt"
