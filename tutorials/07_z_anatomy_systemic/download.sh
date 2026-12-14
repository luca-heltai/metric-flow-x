#!/bin/sh
set -eu

destination=${1:-$(CDPATH='' cd "$(dirname "$0")" && pwd)}
archive=$(mktemp)
trap 'rm -f "$archive"' EXIT

curl -fLsS --retry 3 -o "$archive" \
  https://github.com/luca-heltai/metric-flow-x/releases/download/datasets-final-version-v1/z_anatomy_systemic_normal_pressure_v1.zip
mkdir -p "$destination"
unzip -nq "$archive" -d "$destination"
