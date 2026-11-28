#!/bin/zsh
# Print the loaded OLD201k graph's labels, relationship types, property keys, counts and a few sample records.
set -e
q() { docker exec old201k cypher-shell --format plain "$1"; }
q "CALL db.labels()"
q "CALL db.relationshipTypes()"
q "CALL db.schema.nodeTypeProperties()"
q "CALL db.schema.relTypeProperties()"
q "MATCH (n) RETURN labels(n) AS label, count(*) AS n"
q "MATCH (a)-[r]->(b) RETURN labels(a) AS src, type(r) AS rel, labels(b) AS dst, count(*) AS n"
q "MATCH (n:Case) WITH n LIMIT 2 UNWIND keys(n) AS k RETURN k, left(toString(n[k]), 80) AS value"
q "MATCH (n:Law) WITH n LIMIT 2 UNWIND keys(n) AS k RETURN k, left(toString(n[k]), 80) AS value"
q "MATCH (n:Court) WITH n LIMIT 2 UNWIND keys(n) AS k RETURN k, left(toString(n[k]), 80) AS value"
