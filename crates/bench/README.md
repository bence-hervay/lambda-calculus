# lambda-bench

How fast the engines run: workloads that are terms of a chosen size with a
known result, measured on one thread with the result checked every time,
and reports that compare two builds. It sits at the top of the workspace and
measures the engines of `lambda-reduce`, the store of `lambda-term`, the
layout of `lambda-diagram` and the models of `lambda-emulate`, with the
library's components as workloads. Performance claims in this repository
come from it, on one core.

```console
$ cargo run --release -p lambda-bench -- --list --filter church/
workload          engine   size  quick  the size is   what it does
church/fibonacci  machine    18      6  the argument  fib n on Church numerals by double recursion through a fixed-point combinator
church/factorial  machine     8      4  the argument  fact n on Church numerals: products of numerals, read back as one long numeral
```

## Example

```rust
use lambda_bench::measure::{Counter, MeasureOptions, measure_with};
use lambda_bench::workload::{self, Engine};

// Every workload is a term of a chosen size with a known result,
// for one engine.
let workloads = workload::all();
let factorial = workloads.iter().find(|workload| workload.name == "church/factorial").unwrap();
assert_eq!(factorial.engine, Engine::Machine);

// Measured once at its quick size: a check that it builds, runs and gives
// the right result, not a speed.
let entry = measure_with(factorial, MeasureOptions::quick());
let measurement = entry.outcome.expect("the normal form is the one expected");
assert_eq!(measurement.times.samples().len(), 1);
assert!(measurement.counts.get(Counter::BetaSteps).is_some_and(|steps| steps > 0));
```

To see what a change did, measure before it and after it, pinned to one
core, and compare:

```sh
taskset -c 0 cargo run --release -p lambda-bench -- --json before.json
taskset -c 0 cargo run --release -p lambda-bench -- --json after.json
cargo run --release -p lambda-bench -- --before before.json --after after.json
```

## What is inside

| path               | holds |
|--------------------|-------|
| `src/workload/`    | the workloads, a directory per family, and the results they are checked against |
| `src/measure/`     | repetitions, times, counters, and whether anything else ran while they did |
| `src/report/`      | the report as a table, as Markdown and as JSON |
| `src/compare/`     | two sets of reports side by side: faster, slower, or inside the noise |
| `src/reference/`   | the machine beside John Tromp's `nf` on the same terms |
| `src/json/`        | writing JSON, and reading it back for a comparison |
| `src/command/`     | the command line, read with clap |
| `src/error.rs`     | the errors of the command as a whole |
| `src/main.rs`      | the `lambda-bench` program |
| `tests/`           | every workload at its quick size, the command as its users meet it, and its exit statuses held to those of `lambda` |

## See also

- `cargo doc -p lambda-bench --open`: the reference, with what is measured
  and how to read a spread.
- `cargo run --release -p lambda-bench -- --help` and `--list`.
- `scripts/measure.sh`, which runs all of it on one processor and keeps the
  results.
- [The workspace README](../../README.md).
