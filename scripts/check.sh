#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PATH="$PWD/.check-tools/bin:$PATH"

run() {
    printf '\n+ %s\n' "$*" >&2
    "$@"
}

run cargo fmt --all -- --check
run cargo metadata --locked --format-version 1 >/dev/null
run cargo depgraph-check check

fallow_status=0
fallow_report=$(run cargo fallow check --locked --fail-on-issues --format json --quiet --explain) || fallow_status=$?
if ! jq -es --argjson status "$fallow_status" '
    if length == 1 then .[0] else error("expected one Fallow JSON document") end
    | if .kind == "check" and (.findings | type) == "array" then
        if .findings == [] then {total_issues}
        else {total_issues, findings, gate_outcomes, _meta}
        end
      elif .error == true and $status != 0 then .
      else error("unexpected Fallow JSON document")
      end
' <<< "$fallow_report"; then
    printf 'Could not read the Fallow JSON report (Fallow exit status: %s).\n' "$fallow_status" >&2
    exit 2
fi
if (( fallow_status != 0 )); then
    printf 'Fallow exited with status %s.\n' "$fallow_status" >&2
    exit "$fallow_status"
fi

run cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
run cargo nextest run --locked --workspace --all-features --no-tests fail
run cargo test --locked --workspace --all-features --doc
