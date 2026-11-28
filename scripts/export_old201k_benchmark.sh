#!/usr/bin/env bash
# Export the benchmark inputs from an already running local Neo4j container.
set -euo pipefail
cd "$(dirname "$0")/.."

container="${1:-old201k}"
out="${2:-data/benchmarks/old201k/export}"
mkdir -p "$out"
docker exec "$container" cypher-shell 'RETURN 1' >/dev/null

export_csv() {
  local query="$1" filename="$2" tmp
  tmp=$(mktemp "$out/$filename.XXXXXX")
  if docker exec "$container" cypher-shell --format plain "$query" | sed 's/, /,/g' > "$tmp"; then
    mv "$tmp" "$out/$filename"
  else
    rm -f "$tmp"
    return 1
  fi
}

export_csv 'MATCH (c:Case)-[:HEARING]->(k:Court) RETURN c.caseID AS node, toString(c.date) AS date, k.courtID AS court, c.type AS kind ORDER BY node' cases.csv
export_csv 'MATCH (l:Law) RETURN l.lawID AS node, l.code AS book ORDER BY node' laws.csv
export_csv 'MATCH (k:Court) RETURN k.courtID AS node, k.type AS type, k.state AS state, k.jurisdicton AS jurisdiction, k.levelOfAppeal AS level ORDER BY node' courts.csv
export_csv 'MATCH (a:Case)-[r:REF]->(b:Case) RETURN a.caseID AS src, b.caseID AS dst, r.count AS count' cc.csv
export_csv 'MATCH (a:Case)-[r:REF]->(b:Law) RETURN a.caseID AS src, b.lawID AS dst, r.count AS count' cl.csv
wc -l "$out"/{cases,cc,cl,courts,laws}.csv
shasum -a 256 "$out"/{cases,cc,cl,courts,laws}.csv > "$out/SHA256SUMS"
