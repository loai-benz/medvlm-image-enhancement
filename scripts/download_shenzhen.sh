#!/usr/bin/env bash
# Downloads the Shenzhen Hospital chest X-ray set (662 images: 326 normal, 336 TB; ~3.8 GB zip) into data/shenzhen.
# External test set only. It ships without lung masks. Source: U.S. National Library of Medicine, no registration.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/shenzhen
cd data/shenzhen
zip=ChinaSet_AllFiles.zip
if [ ! -f "$zip" ]; then  # an interrupted download resumes from the .part file
  curl -fL -C - --retry 10 --retry-delay 5 -o "$zip.part" "https://openi.nlm.nih.gov/imgs/collections/$zip"
  mv "$zip.part" "$zip"
fi
[ "${1:-}" = "--no-unzip" ] && exit 0
unzip -q -o "$zip"
echo "X-rays: $(find ChinaSet_AllFiles/CXR_png -name '*.png' | wc -l)  (expected 662)"
