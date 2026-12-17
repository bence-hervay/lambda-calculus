//! Throughput of reduction, store, diagrams and models: checked workloads
//! and reports.
//!
//! The crate is a library of [workloads](workload), a way of [measuring
//! them](measure) and of [writing the measurements out](report), and the
//! `lambda-bench` [command] on top:
//!
//! ```sh
//! cargo run --release -p lambda-bench                      # everything, as a table
//! cargo run --release -p lambda-bench -- --list            # what there is
//! cargo run --release -p lambda-bench -- --filter church/  # some of it
//! cargo run --release -p lambda-bench -- --quick           # does it all still work?
//! cargo run --release -p lambda-bench -- --quiet 5 --json before.json   # on a shared machine
//! cargo run --release -p lambda-bench -- --before before.json --after after.json
//! cargo run --release -p lambda-bench -- --reference /path/to/nf --filter church/
//! ```
//!
//! `scripts/measure.sh` runs all of it on one processor and keeps the
//! results: the report, the machine beside Tromp's `nf`, and the engines of
//! older commits measured by this harness.
//!
//! | module        | what it holds                                                   |
//! |---------------|-----------------------------------------------------------------|
//! | [`workload`]  | the workloads, a directory per family, and how they are checked |
//! | [`measure`]   | repetitions, times, counters, and the conditions they ran under |
//! | [`report`]    | the table, Markdown and JSON                                    |
//! | [`compare`]   | two sets of reports side by side: what a change did             |
//! | [`reference`] | the machine beside Tromp's `nf`, on the same terms              |
//! | [`json`]      | writing JSON, and reading it back for a comparison              |
//! | [`command`]   | the command line                                                |
//!
//! [`reference`]: mod@reference
//!
//! # What is measured
//!
//! A workload is a term of a chosen size with a known result. A measurement
//! reduces it on one engine, on one thread, several times over, and checks
//! the result every time: a workload that computes the wrong thing fails
//! and has no speed. The clock runs while the engine does, from a term that
//! is already in a store to its normal form in the same store. For the
//! machine that covers compiling the term, evaluating it, reading the
//! normal form back and freeing the heap. Building the term, copying the
//! store for the next repetition and checking the result are outside.
//!
//! By default every run is made on a new machine, which is what one
//! normalisation costs. `--machine-memory kept` makes one machine for all
//! the runs of a workload instead, as a program that normalises term after
//! term keeps its [`Normalizer`](lambda_reduce::Normalizer): from the
//! second run on, the heap is in memory the process already has and is not
//! freed inside the time. The report's conditions say which of the two
//! ran.
//!
//! Each repetition gives one time. The report has the smallest, which is
//! the run that was disturbed least and the best estimate of what the work
//! costs; the median, which is what a run usually took; and the spread
//! between the smallest and the largest. A time without its spread is not a
//! result: on a machine that is doing other things the same binary varies
//! by tens of percent from one run to the next.
//!
//! The report therefore also says how many of the repetitions were *quiet*:
//! the thread was not kept waiting for a processor, and nothing else on the
//! machine was running to speak of. The second matters most where two
//! processors are one core, or share a cache: the thread is never kept
//! waiting and runs a third slower all the same. If no repetition was
//! quiet, even the smallest time is too long, and the workload is to be
//! measured again.
//!
//! On a machine that others use, a fixed number of repetitions may have no
//! quiet one among them. `--quiet <n>` repeats each workload until `n`
//! repetitions ran quiet, for at most `--maximum-time` seconds.
//!
//! # What a change did
//!
//! Measure before the change and after it, each into a JSON report, and
//! give both to `--before` and `--after`: the [comparison](compare) sets
//! the shortest quiet times against each other and says for each workload
//! whether it became faster or slower, or whether the two sides overlap
//! and the difference is [inside the noise](compare::Verdict). Either
//! option may be repeated: the repetitions of a side are pooled over its
//! reports, so that two binaries can be run in turn, several times each,
//! and share whatever else the machine was doing.
//!
//! # Which number means something
//!
//! **Time on a fixed term with a checked result** is the only number that
//! compares two engines, or this project with another system. Everything
//! else is a count of one engine's own unit of work, and no two engines
//! have the same unit.
//!
//! **Beta-steps per second** is the natural rate for a reducer, and it is
//! what the reports lead with, but a beta-step is not one thing:
//!
//! * A beta-step of the stepper is the textbook step. It rewrites the term
//!   and copies the argument to every occurrence of the variable, so its
//!   cost grows with the term, and the number of
//!   [substitutions](measure::Counter::Substitutions) says how much was
//!   copied.
//! * A beta-step of the machine binds the argument once, as a shared
//!   suspended computation, and costs a constant. One such step can stand
//!   for any number of the stepper's: the reduction corpus has a term
//!   (`forty duplications`) that the machine finishes at once and normal
//!   order never will, because written out as a tree its normal form has
//!   2^41 - 1 abstractions.
//!
//! So beta-steps per second compares runs of *one* engine on *one*
//! workload, before and after a change, and only while the change leaves
//! the number of steps alone. The count is printed next to the rate for
//! that reason: it is deterministic, so a change that moves it has changed
//! what the engine does, not how fast it does it. Across workloads the rate
//! says little even on one engine, because a step comes with a different
//! amount of other work each time: looking up variables, forcing suspended
//! arguments, and above all building the normal form.
//! `library/successor/church` at its full size is three beta-steps followed
//! by a numeral of four thousand applications to read back, and
//! `read-back/power-of-two` spends its time interning a million nodes in
//! the term store; next to a loop that does nothing but beta-steps, the
//! first is thousands of times "slower" per step and the second ten times,
//! on the same machine doing its work equally well.
//!
//! **Instructions per second** is the speed of the machine's interpreter
//! loop: every instruction of the compiled term it executes while
//! evaluating. A beta-step is one instruction in two or three where terms
//! compute, and almost none where they only build data. The rate is
//! steadier across workloads than beta-steps per second, and it is the
//! number to watch when the loop, the heap or the collector is being tuned.
//! It does not see the read-back, and like every count of an engine's own
//! operations it can be raised by splitting the work into more, smaller
//! instructions without the term being normalised any sooner.
//!
//! **Nodes per second** is the rate of the `store` family, which builds a
//! term node by node with no engine at all: what the store's table of
//! nodes by their contents costs, which every read-back pays for each node
//! it makes. Its workloads are larger than any cache, so that how evenly
//! the hashes of nodes spread over the table decides the time.
//!
//! **Page faults** are not a measure of speed but explain a good deal of
//! it. An engine that takes new memory from the system, rather than using
//! again what it already has, waits for every page to be cleared first;
//! one page costs about as much as a hundred beta-steps. The count is of
//! one pass, taken before the timed ones. Like the times, and unlike the
//! engine's own counts, it depends on the allocator and on what ran
//! before, so it is a symptom to look into and not a number to pin.
//!
//! # What others report
//!
//! * Interaction-net evaluators (HVM and its relatives) report
//!   *interactions per second*. An interaction is one local graph rewrite
//!   of constant cost, and most of them are bookkeeping, duplication and
//!   erasure rather than beta-steps: the number corresponds to
//!   instructions per second here, and more interactions for the same term
//!   is not faster.
//! * John Tromp's binary-lambda-calculus interpreter prints *steps per
//!   second*, where a step is one turn of the main loop of its graph
//!   reducer: again the interpreter's own unit.
//! * Benchmarks of normalisation by evaluation, which compare evaluators
//!   written in different languages and styles, report *wall-clock time on
//!   fixed Church-encoded terms* (numerals in the millions, trees of
//!   millions of nodes), because nothing else is common to the systems
//!   compared.
//!
//! All three agree with the rule above: a rate in the engine's own unit to
//! compare the engine with itself, and time on a stated term to compare it
//! with anything else.

pub mod command;
pub mod compare;
pub mod error;
pub mod json;
pub mod measure;
pub mod reference;
pub mod report;
pub mod workload;

pub use error::Error;

/// The README's examples, compiled and run as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
