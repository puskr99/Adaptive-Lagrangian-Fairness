#!/usr/bin/env bash
# Download the three benchmark datasets into the folders the scripts expect.
#   MovieLens-100K -> MovieLens100K/ml-100k/
#   MovieLens-1M   -> MovieLens1M/ml-1m/
#   Yelp2018 (KGAT release, incl. knowledge graph) -> Yelp/yelp2018/
# Usage (from the repository root):  bash scripts/download_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."

fetch() {  # fetch URL OUTFILE
  if command -v curl >/dev/null 2>&1; then curl -fL --retry 3 -o "$2" "$1"
  else wget -O "$2" "$1"; fi
}

if [ ! -f MovieLens100K/ml-100k/u.data ]; then
  echo "[ML-100K] downloading"
  fetch https://files.grouplens.org/datasets/movielens/ml-100k.zip /tmp/ml-100k.zip
  unzip -q -o /tmp/ml-100k.zip -d MovieLens100K/ && rm /tmp/ml-100k.zip
fi

if [ ! -f MovieLens1M/ml-1m/ratings.dat ]; then
  echo "[ML-1M] downloading"
  fetch https://files.grouplens.org/datasets/movielens/ml-1m.zip /tmp/ml-1m.zip
  unzip -q -o /tmp/ml-1m.zip -d MovieLens1M/ && rm /tmp/ml-1m.zip
fi

KGAT=https://raw.githubusercontent.com/xiangwang1223/knowledge_graph_attention_network/master/Data/yelp2018
mkdir -p Yelp/yelp2018
for f in train.txt test.txt relation_list.txt entity_list.txt item_list.txt user_list.txt kg_final.txt.zip; do
  if [ ! -f "Yelp/yelp2018/$f" ]; then
    echo "[Yelp2018] $f"
    fetch "$KGAT/$f" "Yelp/yelp2018/$f"
  fi
done
[ -f Yelp/yelp2018/kg_final.txt ] || unzip -q -o Yelp/yelp2018/kg_final.txt.zip -d Yelp/yelp2018/

echo "Done. Expected sizes: ml-1m/ratings.dat 24,594,131 B; yelp2018/train.txt 5,313,524 B; yelp2018/kg_final.txt 26,858,426 B"
