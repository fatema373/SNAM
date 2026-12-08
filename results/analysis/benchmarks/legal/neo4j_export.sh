#!/bin/zsh
# Export the OLD201k graph from the local Neo4j (container old201k) to CSV edge and node lists for
# src/legal_citation_benchmark.py. No decision or law texts are exported.
set -e
cd "$(dirname "$0")/../../../.."
OUT=data/benchmarks/old201k/export
mkdir -p $OUT
q() { docker exec old201k cypher-shell --format plain "$1" | sed 's/, /,/g' > "$OUT/$2.tmp" && mv "$OUT/$2.tmp" "$OUT/$2"; }
q "MATCH (c:Case)-[:HEARING]->(k:Court) RETURN c.caseID AS node, toString(c.date) AS date, k.courtID AS court, c.type AS kind ORDER BY node" cases.csv
q "MATCH (l:Law) RETURN l.lawID AS node, l.code AS book ORDER BY node" laws.csv
q "MATCH (k:Court) RETURN k.courtID AS node, k.type AS type, k.state AS state, k.jurisdicton AS jurisdiction, k.levelOfAppeal AS level ORDER BY node" courts.csv
q "MATCH (a:Case)-[r:REF]->(b:Case) RETURN a.caseID AS src, b.caseID AS dst, r.count AS count" cc.csv
q "MATCH (a:Case)-[r:REF]->(b:Law) RETURN a.caseID AS src, b.lawID AS dst, r.count AS count" cl.csv
wc -l $OUT/*.csv
shasum -a 256 $OUT/*.csv > $OUT/SHA256SUMS
