#!/usr/bin/env bash
# Measures the engines of this checkout, on one processor, and writes
# everything into one directory:
#
#   report.json, report.txt     the harness, every workload, until quiet
#   reference.json, .txt        with --nf: the machine beside Tromp's nf
#   before-<commit>.json        with --before: this checkout's harness,
#                               built against the engines of <commit>
#   comparison-<commit>.txt     that report against report.json
#   conditions.txt              commit, toolchain, system, processor
#
# Usage:
#   scripts/measure.sh [options] <output directory>
#
# Options:
#   --nf <path>         set the machine beside Tromp's nf, compiled from
#                       nf.c at the root of https://github.com/tromp/AIT
#                       (not part of this repository): gcc -O3 -o nf nf.c
#   --before <commit>   also measure the engines of <commit>; repeatable
#   --harness <commit>  measure them with the harness of <commit> rather
#                       than with this checkout's (see below)
#   --processor <n>     the processor to pin every measurement to
#                       (default: the last one)
#   --quick             every workload once at its quick size: a check
#                       that the script runs, not a measurement
#
# Needs a checkout of this repository, the Rust toolchain, and taskset
# (util-linux); --before also needs git. Run it on a machine that is
# doing nothing else.
#
# The before side: the harness first exists at e704800, so an older
# state is measured with a newer harness. The tree of <commit> is
# unpacked into the output directory with `git archive`, its crates/bench
# is replaced by this checkout's (or that of the --harness commit), and
# lambda-bench is built there: the old engines, library and syntax,
# measured and reported the way the newer harness measures and reports.
# A harness builds against every commit whose engines have the interface
# it calls. The harness that came with this script builds against every
# commit from 0b46fbe on (the commit before 920f9c4, the baseline of the
# machine work); a82f236 is the state before the stepper and
# free-variable work. When the engines' interface changes, the commit
# that last had the old one is the --harness for the commits before it.
# Reports of different harnesses compare: counts that only one of them
# has are listed as moved.
set -euo pipefail

usage() {
    sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
    exit 2
}

nf=""
befores=()
harness_from=""
processor=""
quick=false
output=""
while [ $# -gt 0 ]; do
    case "$1" in
        --nf) nf="$(realpath "$2")"; shift 2 ;;
        --before) befores+=("$2"); shift 2 ;;
        --harness) harness_from="$2"; shift 2 ;;
        --processor) processor="$2"; shift 2 ;;
        --quick) quick=true; shift ;;
        -h|--help) usage ;;
        -*) echo "measure.sh: unknown option $1" >&2; usage ;;
        *) [ -z "$output" ] || usage; output="$1"; shift ;;
    esac
done
[ -n "$output" ] || usage
root="$(cd "$(dirname "$0")/.." && pwd)"
if git -C "$root" rev-parse --verify --quiet HEAD > /dev/null 2>&1; then
    commit="$(git -C "$root" rev-parse HEAD)"
    git -C "$root" diff --quiet HEAD || commit+=" (with changes)"
else
    commit="unknown: not a git checkout"
    if [ ${#befores[@]} -gt 0 ]; then
        echo "measure.sh: --before needs git and a git checkout" >&2
        exit 2
    fi
fi
mkdir -p "$output"
output="$(cd "$output" && pwd)"
if [ -z "$processor" ]; then
    processor=$(( $(nproc --all) - 1 ))
fi
pin=(taskset -c "$processor")
if $quick; then
    measuring=(--quick)
else
    measuring=(--quiet 7 --maximum-time 60)
fi
log() { echo "measure.sh: $*" >&2; }

# Runs a harness, which exits with 5 when a workload failed: that is in its
# report, and the rest is still worth measuring. Anything else stops. The
# harness of a commit before this rule said 1, and only the before side
# can run one (with --harness): there 1 means the same, since a harness
# that measures exits with 1 for nothing else.
failed=false
harness() {
    local failing=$1 status=0
    shift
    "$@" || status=$?
    case "$status" in
        0) ;;
        "$failing" | 5) failed=true; log "a workload failed; see the report" ;;
        *) exit "$status" ;;
    esac
}

{
    echo "commit: $commit"
    echo "toolchain: $(rustc -V)"
    echo "system: $(uname -srm)"
    echo "processor: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//')"
    echo "logical processors: $(nproc --all); measurements pinned to processor $processor"
    lscpu 2>/dev/null | grep -E '^(Thread|Core|Socket)' || true
    if [ ${#befores[@]} -gt 0 ]; then
        echo "before: ${befores[*]}, with the harness of ${harness_from:-this checkout}"
    fi
    echo "load before: $(cut -d' ' -f1-3 /proc/loadavg)"
} > "$output/conditions.txt"

log "building this checkout"
cargo build --release --quiet -p lambda-bench --manifest-path "$root/Cargo.toml" \
    --target-dir "$output/target"
bench="$output/target/release/lambda-bench"

log "measuring this checkout"
harness 5 "${pin[@]}" "$bench" "${measuring[@]}" --json "$output/report.json" > "$output/report.txt"

if [ -n "$nf" ]; then
    log "setting the machine beside $nf"
    # The closed workloads on the machine that compute something: Church
    # and Scott arithmetic, the read-back of a large normal form, a loop.
    harness 5 "${pin[@]}" "$bench" --reference "$nf" "${measuring[@]}" \
        --filter loop/ --filter church/ --filter scott/ --filter read-back/ \
        --json "$output/reference.json" > "$output/reference.txt"
fi

for commit in "${befores[@]}"; do
    name="$(git -C "$root" rev-parse --short "$commit")"
    tree="$output/tree-$name"
    rm -rf "$tree"
    mkdir -p "$tree"
    git -C "$root" archive "$commit" | tar -x -C "$tree"
    rm -rf "$tree/crates/bench"
    if [ -n "$harness_from" ]; then
        log "building the engines of $name with the harness of $harness_from"
        git -C "$root" archive "$harness_from" crates/bench | tar -x -C "$tree"
    else
        log "building the engines of $name with this checkout's harness"
        cp -r "$root/crates/bench" "$tree/crates/bench"
    fi
    cargo build --release --quiet -p lambda-bench --manifest-path "$tree/Cargo.toml" \
        --target-dir "$output/target-before"
    log "measuring $name"
    harness 1 "${pin[@]}" "$output/target-before/release/lambda-bench" "${measuring[@]}" \
        --json "$output/before-$name.json" > "$output/before-$name.txt"
    "$bench" --before "$output/before-$name.json" --after "$output/report.json" \
        --markdown "$output/comparison-$name.md" > "$output/comparison-$name.txt"
done

echo "load after: $(cut -d' ' -f1-3 /proc/loadavg)" >> "$output/conditions.txt"
log "done: $output"
if $failed; then exit 5; fi
