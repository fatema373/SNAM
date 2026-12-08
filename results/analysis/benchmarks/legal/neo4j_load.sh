#!/bin/zsh
# Load the Wendlinger et al. (2025) Open Legal Data dump (OSF 8d2v4, 2021-07-26.dump) into a local Neo4j 4.4 and
# start it on 127.0.0.1 only, with authentication off (a throw-away local copy; nothing is exposed).
set -e
cd "$(dirname "$0")/../../../.."
D="$PWD/data/benchmarks/old201k"
mkdir -p "$D/neo4j_data"
echo "972b988c2b7f2c3deda8f9feaaba087546c74757e95c6352285fecc242badbe1  $D/2021-07-26.dump" | shasum -a 256 -c -
docker run --rm -v "$D":/dumps -v "$D/neo4j_data":/data neo4j:4.4-community \
  neo4j-admin load --from=/dumps/2021-07-26.dump --database=neo4j --force
docker rm -f old201k 2>/dev/null || true
docker run -d --name old201k -p 127.0.0.1:7474:7474 -p 127.0.0.1:7687:7687 -v "$D/neo4j_data":/data \
  -e NEO4J_AUTH=none -e NEO4J_dbms_allow__upgrade=true \
  -e NEO4J_dbms_memory_heap_max__size=3G -e NEO4J_dbms_memory_pagecache_size=2G neo4j:4.4-community
until docker exec old201k cypher-shell "RETURN 1" >/dev/null 2>&1; do sleep 5; done
echo "Neo4j ready"
