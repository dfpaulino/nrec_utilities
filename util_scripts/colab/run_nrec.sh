#!/usr/bin/env bash
# Set up nrec_utilities on a Colab VM, build an occluded dataset and save it to Drive.
#
# Prerequisites, in a notebook cell before running this script:
#   from google.colab import drive
#   drive.mount('/content/drive')
#
# Usage:
#   !bash run_nrec.sh
#   !COPY_FACTOR=0.2 OCC_FACTOR=0.3 OUT_NAME=occluded2 bash run_nrec.sh
set -euo pipefail

# ---- Configuration (override any of these with environment variables) -------
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/AgriImages/NREC}"
WORK_DIR="${WORK_DIR:-/content/nrec}"
REPO_DIR="${REPO_DIR:-/content/nrec_utilities}"
REPO_URL="https://github.com/dfpaulino/nrec_utilities.git"

COPY_FACTOR="${COPY_FACTOR:-0.1}"
OCC_FACTOR="${OCC_FACTOR:-0.1}"
OUT_NAME="${OUT_NAME:-occluded1}"

SOURCE_ZIP="$DRIVE_ROOT/selected_apples/selected.zip"
DRIVE_OUT_DIR="$DRIVE_ROOT/occlusions"
SOURCE_DIR="$WORK_DIR/selected"
DEST_DIR="$WORK_DIR/$OUT_NAME"

log() { echo "[$(date '+%H:%M:%S')] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

# ---- Steps -------------------------------------------------------------------
check_drive() {
    [[ -d "$DRIVE_ROOT" ]] || die "$DRIVE_ROOT not found. Mount Google Drive first."
    [[ -f "$SOURCE_ZIP" ]] || die "Source archive $SOURCE_ZIP not found."
}

fetch_images() {
    if [[ -d "$SOURCE_DIR" ]]; then
        log "Images already in $SOURCE_DIR, skipping download"
        return
    fi
    log "Copying and extracting $SOURCE_ZIP"
    mkdir -p "$WORK_DIR"
    cp "$SOURCE_ZIP" "$WORK_DIR/"
    unzip -q "$WORK_DIR/selected.zip" -d "$WORK_DIR"
    rm -f "$WORK_DIR/selected.zip"
}

install_utils() {
    if [[ -d "$REPO_DIR/.git" ]]; then
        log "Updating $REPO_DIR"
        git -C "$REPO_DIR" pull --ff-only
    else
        log "Cloning nrec_utilities"
        git clone "$REPO_URL" "$REPO_DIR"
    fi
    pip install -q -e "$REPO_DIR"
}

create_occlusions() {
    log "Creating occlusions in $DEST_DIR (copy-factor=$COPY_FACTOR, occ-factor=$OCC_FACTOR)"
    mkdir -p "$DEST_DIR"
    python -m nrec_utils.create_occluded_set \
        --source "$SOURCE_DIR" \
        --dest "$DEST_DIR" \
        --copy-factor "$COPY_FACTOR" \
        --occ-factor "$OCC_FACTOR"
    log "Occlusions finished"
}

save_to_drive() {
    log "Zipping $OUT_NAME and copying it to $DRIVE_OUT_DIR"
    (cd "$WORK_DIR" && zip -qr "$OUT_NAME.zip" "$OUT_NAME")
    mkdir -p "$DRIVE_OUT_DIR"
    cp "$WORK_DIR/$OUT_NAME.zip" "$DRIVE_OUT_DIR/"
    log "Saved $DRIVE_OUT_DIR/$OUT_NAME.zip"
}

main() {
    check_drive
    fetch_images
    install_utils
    create_occlusions
    save_to_drive
}

main "$@"
