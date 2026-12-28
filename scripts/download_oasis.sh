#!/usr/bin/env bash
# Downloads the OASIS-1 clinical metadata (Washington University in St. Louis) and the public 2D axial MRI slice
# release from Kaggle (ninadaithal/imagesoasis, ~1.23 GB) into data/oasis/.
# Rerunning safely resumes partial downloads and skips files that are already extracted.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
mkdir -p data/oasis

CLINICAL_URL="https://sites.wustl.edu/oasisbrains/files/2024/04/oasis_cross-sectional-5708aa0a98d82080.xlsx"
KAGGLE_URL="https://www.kaggle.com/api/v1/datasets/download/ninadaithal/imagesoasis"

if [ ! -s data/oasis/oasis_cross-sectional.csv ] && ! python3 -m zipfile -t data/oasis/oasis_cross-sectional.xlsx >/dev/null 2>&1; then
  curl -fL --retry 5 --retry-delay 5 -o data/oasis/oasis_cross-sectional.xlsx.part "$CLINICAL_URL"
  python3 -m zipfile -t data/oasis/oasis_cross-sectional.xlsx.part
  mv data/oasis/oasis_cross-sectional.xlsx.part data/oasis/oasis_cross-sectional.xlsx
fi

if [ ! -s data/oasis/oasis_cross-sectional.csv ]; then
  uv run --frozen python -c "
import csv, zipfile, xml.etree.ElementTree as ET
from pathlib import Path
ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
with zipfile.ZipFile('data/oasis/oasis_cross-sectional.xlsx') as z:
    sst = [''.join(t.text or '' for t in si.findall('.//m:t', ns))
           for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si', ns)]
    sheet = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
    rows = []
    for r in sheet.findall('.//m:sheetData/m:row', ns):
        vals = {}
        for c in r.findall('m:c', ns):
            ref = ''.join(ch for ch in c.attrib['r'] if ch.isalpha())
            col = 0
            for ch in ref: col = col * 26 + (ord(ch) - 64)
            v = c.find('m:v', ns)
            if v is None: continue
            vals[col - 1] = sst[int(v.text)] if c.attrib.get('t') == 's' else v.text
        if vals:
            rows.append([vals.get(i, '') for i in range(max(vals) + 1)])
width = len(rows[0])
with open('data/oasis/oasis_cross-sectional.csv.part', 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(rows[0])
    for row in rows[1:]:
        w.writerow(row + [''] * (width - len(row)))
"
  mv data/oasis/oasis_cross-sectional.csv.part data/oasis/oasis_cross-sectional.csv
fi

if ! python3 -m zipfile -l data/oasis/imagesoasis.zip >/dev/null 2>&1; then
  curl -fL -C - --retry 5 --retry-delay 5 -o data/oasis/imagesoasis.zip "$KAGGLE_URL"
fi
uv run --frozen python -m scripts.mri_download

echo "Clinical CSV rows: $(($(wc -l < data/oasis/oasis_cross-sectional.csv) - 1))  (expected 436)"
echo "JPG slices found:  $(find data/oasis/images -name '*.jpg' | wc -l)"
