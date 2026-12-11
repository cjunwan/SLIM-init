#!/bin/bash
# Fetch EuRoC MAV sequences (ASL format) into ${1:-./datasets}/EuRoC/<SEQ>/mav0/...
#   docker/demo/fetch_euroc.sh /path/datasets [SEQ ...]      (default: V1_01_easy V1_02_medium, 1.15 GB + 0.67 GB)
# The original ETH server (robotics.ethz.ch/~asl-datasets) is gone; EuRoC now lives in the ETH
# Research Collection (DOI 10.3929/ethz-b-000690084) as one 6 GB vicon_room1.zip. remote_zip.py extracts
# just the inner per-sequence ASL zip with HTTP range requests. Only vicon_room1 sequences (V1_0x) are supported.
set -e
OUT=${1:-datasets}/EuRoC; shift || true
SEQS=${*:-V1_01_easy V1_02_medium}
URL="https://www.research-collection.ethz.ch/server/api/core/bitstreams/02ecda9a-298f-498b-970c-b7c44334d880/content"
SIZE=6042263426
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT"
for S in $SEQS; do
  if [ -s "$OUT/$S/mav0/state_groundtruth_estimate0/data.csv" ]; then echo "already present: $OUT/$S"; continue; fi
  if [ ! -s "$OUT/$S.zip" ]; then
    python3 -I "$HERE/remote_zip.py" "$URL" $SIZE "vicon_room1/$S/$S.zip" "$OUT/$S.zip.part"
    mv "$OUT/$S.zip.part" "$OUT/$S.zip"
  fi
  mkdir -p "$OUT/$S"
  python3 -I -c "import zipfile,sys; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$OUT/$S.zip" "$OUT/$S"
  rm -rf "$OUT/$S/__MACOSX" "$OUT/$S.zip"
  ls "$OUT/$S/mav0"
done
