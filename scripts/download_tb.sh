#!/usr/bin/env bash
# Downloads the Montgomery County chest X-ray set (138 images, lung masks, TB labels; ~600 MB) into data/montgomery.
# Source: U.S. National Library of Medicine. No registration needed. NLM's single zip is gone, so files are fetched
# one by one; rerunning skips the files that are already complete.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/montgomery/MontgomerySet
cd data/montgomery/MontgomerySet
export BASE="https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet"

fetch() {  # fetch <relative path>
  [ -s "$1" ] && return 0
  curl -fsSL --retry 10 --retry-delay 5 -o "$1.part" "$BASE/$1"
  mv "$1.part" "$1"
}
export -f fetch

for dir in CXR_png ClinicalReadings ManualMask/leftMask ManualMask/rightMask; do
  mkdir -p "$dir"
  curl -fsSL --retry 10 --retry-delay 5 "$BASE/$dir/index.html" |
    grep -oE "MCUCXR_[0-9]{4}_[01]\.(png|txt)" | sort -u |
    sed "s|^|$dir/|" | xargs -P 6 -I{} bash -c 'fetch "$1"' _ {}
done
fetch NLM-MontgomeryCXRSet-ReadMe.pdf

echo "X-rays: $(ls CXR_png/*.png | wc -l)  (expected 138)"
echo "masks:  $(ls ManualMask/*/*.png | wc -l)  (expected 276)"
