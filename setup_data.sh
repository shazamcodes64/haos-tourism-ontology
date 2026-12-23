#!/bin/sh
# Unpacks the data into code/, where the scripts look for it. Run once from the repository root.
set -e
cd "$(dirname "$0")"
gunzip -c data/nyc.csv.gz > code/nyc.csv
gunzip -c data/tky.csv.gz > code/tky.csv
mkdir -p code/cf_mab-master/data
cp data/category_hierarchy.json code/cf_mab-master/data/
(cd code && sha256sum -c ../data/SHA256SUMS)
