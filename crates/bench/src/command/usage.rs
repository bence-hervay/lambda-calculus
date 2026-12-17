//! What the help says beside the options, which clap lists.

use crate::workload::Family;

/// What the command is for: the first line of the help.
pub(super) const ABOUT: &str = "Measures how fast the reduction engines, the store, diagrams \
                                and models run, on a set of checked workloads.";

/// What the help says after the options: the families of workloads, how
/// to measure, an example, and the exit statuses.
pub(super) fn after_help() -> String {
    let families: Vec<&str> = Family::ALL.iter().map(|family| family.name()).collect();
    format!(
        "Families of workloads: {}.\n\n\
         Build with --release, and run on a machine that is doing nothing else, pinned to one\n\
         core: the report says how far the repetitions were apart, and a spread of more than a\n\
         few percent means the times were disturbed. Where the machine is shared, --quiet waits\n\
         for repetitions that were not. To see what a change did, write a JSON report before it\n\
         and one after it, and compare them with --before and --after. --reference sets the\n\
         machine beside John Tromp's nf, which is not part of this repository: give it the path\n\
         of a compiled one.\n\n\
         Example:\n  \
         $ taskset -c 0 lambda-bench --filter church/ --json before.json\n\n\
         Exit status, as for lambda: 0 done, 1 a file holds no report or nf is not nf, 2 a\n\
         wrong command line or a filter that selects nothing, 4 a file that cannot be read or\n\
         written or an nf that does not run, 5 a workload that gave the wrong result or a normal\n\
         form nf disagrees with.",
        families.join(", ")
    )
}
