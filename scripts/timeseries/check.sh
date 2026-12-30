#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

go test -mod=readonly -run='^$' -bench='^BenchmarkPrometheus$' -count=5

jars=$(mktemp -d)
trap 'rm -rf -- "$jars"' EXIT

fetch() {
    local url="https://repo.maven.apache.org/maven2/$1.jar" dest="$jars/${1##*/}.jar"
    curl --fail --silent --show-error "$url" -o "$dest"
    printf '%s  %s\n' "$2" "$dest" | sha256sum --check --quiet
}

fetch org/apache/tsfile/tsfile/2.2.1/tsfile-2.2.1 \
    6aaf894d17c76dd63698fb0822da28ed8ae4cc71e4ef0f291efe19cab30a0a30
fetch org/apache/tsfile/common/2.2.1/common-2.2.1 \
    6341fdc20abd3c81aff9b67e6567b8cb36599607ba14e1cf47896abb1997b406
fetch org/slf4j/slf4j-api/2.0.17/slf4j-api-2.0.17 \
    7b751d952061954d5abfed7181c1f645d336091b679891591d63329c622eb832

CLASSPATH="$jars/*" go test -mod=readonly -count=1 -v
