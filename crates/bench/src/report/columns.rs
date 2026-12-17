//! The columns the formats for people share.

use super::number::{grouped, millions, milliseconds, percent, units};
use crate::measure::{Counter, Entry, Measurement};

/// Above this spread the repetitions disagree too much for the rates of a
/// row to be quoted without the spread next to them.
pub(super) const NOISY_SPREAD: f64 = 0.10;

/// The mark put after the spread of a row that is [noisy](NOISY_SPREAD).
pub(super) const NOISY_MARK: &str = " !";

/// How the cells of a column line up.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Alignment {
    Left,
    Right,
}

/// One column: its heading, and the cell of a workload that was measured.
pub(super) struct Column {
    pub(super) heading: &'static str,
    pub(super) alignment: Alignment,
    pub(super) cell: fn(&Entry, &Measurement) -> String,
}

/// What stands in a cell when the engine does not keep the number.
const NOTHING: &str = "-";

fn count(measurement: &Measurement, counter: Counter) -> String {
    measurement.counts.get(counter).map_or_else(|| NOTHING.to_owned(), grouped)
}

fn rate(measurement: &Measurement, counter: Counter) -> String {
    measurement.per_second(counter).map_or_else(|| NOTHING.to_owned(), millions)
}

fn rate_in_units(measurement: &Measurement, counter: Counter) -> String {
    measurement.per_second(counter).map_or_else(|| NOTHING.to_owned(), units)
}

const WORKLOAD: Column =
    Column { heading: "workload", alignment: Alignment::Left, cell: |entry, _| entry.name.clone() };

const SIZE: Column = Column {
    heading: "size",
    alignment: Alignment::Right,
    cell: |entry, _| entry.size.to_string(),
};

/// What the workloads took: times, their spread, and the rates.
pub(super) const TIMES: [Column; 13] = [
    WORKLOAD,
    SIZE,
    Column {
        heading: "rounds",
        alignment: Alignment::Right,
        cell: |_, measurement| grouped(u64::from(measurement.rounds)),
    },
    Column {
        heading: "min ms",
        alignment: Alignment::Right,
        cell: |_, measurement| milliseconds(measurement.times.minimum()),
    },
    Column {
        heading: "median ms",
        alignment: Alignment::Right,
        cell: |_, measurement| milliseconds(measurement.times.median()),
    },
    Column {
        heading: "spread",
        alignment: Alignment::Right,
        cell: |_, measurement| {
            let spread = measurement.times.spread();
            let mark = if spread > NOISY_SPREAD { NOISY_MARK } else { "" };
            format!("{}{mark}", percent(spread))
        },
    },
    Column {
        heading: "quiet",
        alignment: Alignment::Right,
        cell: |_, measurement| {
            let repetitions = measurement.disturbances.len();
            measurement
                .quiet_repetitions()
                .map_or_else(|| NOTHING.to_owned(), |quiet| format!("{quiet}/{repetitions}"))
        },
    },
    Column {
        heading: "M beta/s",
        alignment: Alignment::Right,
        cell: |_, measurement| rate(measurement, Counter::BetaSteps),
    },
    Column {
        heading: "M instr/s",
        alignment: Alignment::Right,
        cell: |_, measurement| rate(measurement, Counter::Instructions),
    },
    Column {
        heading: "frames/s",
        alignment: Alignment::Right,
        cell: |_, measurement| rate_in_units(measurement, Counter::Frames),
    },
    Column {
        heading: "M pixels/s",
        alignment: Alignment::Right,
        cell: |_, measurement| rate(measurement, Counter::Pixels),
    },
    Column {
        heading: "M seg/s",
        alignment: Alignment::Right,
        cell: |_, measurement| rate(measurement, Counter::Segments),
    },
    Column {
        heading: "M nodes/s",
        alignment: Alignment::Right,
        cell: |_, measurement| rate(measurement, Counter::NodesCreated),
    },
];

/// What one run of each workload did, in the engine's own units, and the
/// new memory it took.
pub(super) const WORK: [Column; 12] = [
    WORKLOAD,
    SIZE,
    Column {
        heading: "terms",
        alignment: Alignment::Right,
        cell: |_, measurement| grouped(measurement.terms as u64),
    },
    Column {
        heading: "beta-steps",
        alignment: Alignment::Right,
        cell: |_, measurement| count(measurement, Counter::BetaSteps),
    },
    Column {
        heading: "instructions",
        alignment: Alignment::Right,
        cell: |_, measurement| count(measurement, Counter::Instructions),
    },
    Column {
        heading: "read-back",
        alignment: Alignment::Right,
        cell: |_, measurement| count(measurement, Counter::ReadBackSteps),
    },
    Column {
        heading: "thunks",
        alignment: Alignment::Right,
        cell: |_, measurement| count(measurement, Counter::ThunksCreated),
    },
    Column {
        heading: "collections",
        alignment: Alignment::Right,
        cell: |_, measurement| count(measurement, Counter::Collections),
    },
    Column {
        heading: "survivors",
        alignment: Alignment::Right,
        cell: |_, measurement| count(measurement, Counter::PeakSurvivors),
    },
    Column {
        heading: "substitutions",
        alignment: Alignment::Right,
        cell: |_, measurement| count(measurement, Counter::Substitutions),
    },
    Column {
        heading: "nodes created",
        alignment: Alignment::Right,
        cell: |_, measurement| count(measurement, Counter::NodesCreated),
    },
    Column {
        heading: "page faults",
        alignment: Alignment::Right,
        cell: |_, measurement| measurement.page_faults.map_or_else(|| NOTHING.to_owned(), grouped),
    },
];

/// The lines under the tables that say how to read them.
pub(super) const LEGEND: [&str; 9] = [
    "Every workload runs on the machine, except those named normal-order, which run on the \
     stepper, those of the diagram family, which draw frames, and those of the store family, \
     which build a term in the store with no engine.",
    "A frame is timed from the machine's run to it to its coverage worked out: running the \
     paused machine on, reading back its shared form, laying it out, locating its regions and \
     covering 1920x1080 pixels with its arguments marked. `segments` are those of the diagrams \
     drawn; the beta-steps are those between the first frame and the last.",
    "Timed: the engine's run on a term that is already in a store. For the machine that is \
     compiling the term, evaluating it, reading the normal form back and, if its memory is \
     fresh, freeing the heap. Building the term, copying the store and checking the result \
     are not timed.",
    "A repetition makes `rounds` passes over the workload's terms and its time is their mean. \
     `min` and `median` are over the repetitions, `spread` is (max - min) / min, and `!` marks \
     a spread above 10%: quote such a row with its spread or measure it again.",
    "`quiet` is how many of the repetitions ran undisturbed: the thread waited for a \
     processor for at most 2% of the repetition, everything else on the machine used at most \
     5% of one processor meanwhile, and no other thread was ready to run when it started or \
     when it ended. With none, even `min` is longer than the work takes.",
    "Rates are counts per second of the fastest repetition, in millions. They compare runs of \
     one engine on one workload. Across engines, or across systems, compare times.",
    "A beta-step of the machine binds an argument once and shares it; a beta-step of the \
     stepper rewrites the term and copies the argument to every occurrence. They are not \
     the same unit.",
    "Counts are per pass and are the same for every pass. `read-back` is the machine's steps \
     of reading normal forms back, each of which builds at most one node of the store. \
     `survivors` is the most objects that survived one collection, so it is zero when \
     nothing was collected.",
    "`page faults` is the number of memory pages the engine touched in one pass that the \
     process did not have yet, counted in the last pass before the timed ones. Each is cleared \
     by the system first, at the price of many beta-steps: a large count is time spent on \
     new memory rather than on the term.",
];
