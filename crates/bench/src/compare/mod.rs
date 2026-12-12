//! Two measurements of the same workloads, side by side.
//!
//! A change to an engine is judged by measuring the workloads before it and
//! after it and setting the times against each other. [`compare`] does the
//! second half: it takes the reports of each side, as they were written in
//! JSON and [read back](Record::read), and gives a [`Comparison`] with one
//! [`Row`] per workload, which [`crate::report::comparison`] writes out.
//!
//! On a machine that others use, how the reports are taken matters as much
//! as how they are compared:
//!
//! * A side is judged by its *quiet* repetitions alone, wherever it has
//!   any. Measuring with `--quiet` makes sure that it has.
//! * A side may be several reports, and their repetitions are pooled. Two
//!   binaries run in turn, each several times, see the same weather; one
//!   run of each, a minute apart, may not.
//! * A difference counts only if the two sides do not overlap: every quiet
//!   repetition of one is shorter than every quiet repetition of the
//!   other. Anything less is [inside the noise](Verdict::InsideTheNoise),
//!   whatever the ratio of the shortest times says.

mod record;

use std::fmt;
use std::time::Duration;

pub use self::record::{Condition, Record, RecordError, Recorded, RecordedWorkload, Sample};
use crate::measure::{Counter, Times};

/// A report and what to call it: the path it was read from.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Source {
    /// The name of the report in the comparison.
    pub label: String,
    /// The report.
    pub record: Record,
}

/// Two sides, workload by workload.
#[derive(Clone, PartialEq, Debug)]
pub struct Comparison {
    /// The labels of the reports of the side before.
    pub before: Vec<String>,
    /// The labels of the reports of the side after.
    pub after: Vec<String>,
    /// The conditions that are not the same in every report of both
    /// sides, in the order the reports have them.
    pub conditions: Vec<ConditionDifference>,
    /// One row per workload that any report has, in the order they are
    /// first seen: the reports of the side before, then those of the side
    /// after.
    pub rows: Vec<Row>,
}

/// A condition that the reports of a comparison do not agree on.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ConditionDifference {
    /// What the condition is called in the reports.
    pub name: String,
    /// Its values in the reports of the side before, each value once, in
    /// the order of the reports. A report without the condition counts as
    /// `-`.
    pub before: Vec<String>,
    /// Its values in the reports of the side after.
    pub after: Vec<String>,
}

/// One workload on both sides.
#[derive(Clone, PartialEq, Debug)]
pub struct Row {
    /// The name of the workload.
    pub name: String,
    /// How it stands before.
    pub before: Standing,
    /// How it stands after.
    pub after: Standing,
}

/// What the reports of one side say about a workload.
#[derive(Clone, PartialEq, Debug)]
pub enum Standing {
    /// It was measured, and the reports agree on what it did.
    Measured(Pooled),
    /// It failed in one of the reports, for this reason.
    Failed(String),
    /// The reports of the side do not agree on what the workload is: on
    /// its size, or on a count. They are not measurements of one thing.
    Unsteady(String),
    /// No report of the side has it.
    Absent,
}

/// The measurements of one workload in all the reports of a side.
#[derive(Clone, PartialEq, Debug)]
pub struct Pooled {
    /// The size the workload ran at.
    pub size: u64,
    /// The times the side is judged by: those of its quiet repetitions,
    /// or of all its repetitions if none ran quiet.
    pub times: Times,
    /// Whether [`times`](Self::times) are the quiet repetitions.
    pub quiet: bool,
    /// How many repetitions were timed, quiet or not.
    pub repetitions: usize,
    /// What one pass counted, by the name of the counter.
    pub counts: Vec<(String, u64)>,
    /// The fewest page faults of a pass in any of the reports.
    pub page_faults: Option<u64>,
}

impl Pooled {
    /// What one pass counted on the counter of this name, if the engine
    /// keeps it.
    #[must_use]
    pub fn count(&self, counter: &str) -> Option<u64> {
        self.counts.iter().find(|(name, _)| name == counter).map(|&(_, count)| count)
    }

    /// Beta-steps per second in the shortest of the [`times`](Self::times).
    #[must_use]
    pub fn beta_steps_per_second(&self) -> Option<f64> {
        let seconds = self.times.minimum().as_secs_f64();
        let steps = self.count(Counter::BetaSteps.name())?;
        (seconds > 0.0).then(|| steps as f64 / seconds)
    }
}

/// What a row says about the change.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Verdict {
    /// Every repetition after is shorter than every repetition before.
    Faster,
    /// Every repetition after is longer than every repetition before.
    Slower,
    /// The repetitions of the two sides overlap: the difference, if there
    /// is one, is smaller than what the measurement can tell apart.
    InsideTheNoise,
    /// A side has no quiet repetition. The ratio is of disturbed times and
    /// says nothing: measure again.
    Disturbed,
    /// The workload was not measured at the same size on both sides.
    NoComparison,
}

impl Verdict {
    /// Every verdict.
    pub const ALL: [Self; 5] =
        [Self::Faster, Self::Slower, Self::InsideTheNoise, Self::Disturbed, Self::NoComparison];

    /// The verdict in a word or two, as the reports print it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Faster => "faster",
            Self::Slower => "slower",
            Self::InsideTheNoise => "inside the noise",
            Self::Disturbed => "disturbed",
            Self::NoComparison => "no comparison",
        }
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.pad(self.name())
    }
}

impl Row {
    /// Both sides, if both were measured at the same size.
    #[must_use]
    pub fn sides(&self) -> Option<(&Pooled, &Pooled)> {
        match (&self.before, &self.after) {
            (Standing::Measured(before), Standing::Measured(after))
                if before.size == after.size =>
            {
                Some((before, after))
            }
            _ => None,
        }
    }

    /// The shortest time after as a fraction of the shortest time before:
    /// below one, the workload has become faster. `None` without two
    /// [sides](Self::sides), or if the time before is too short to measure.
    #[must_use]
    pub fn ratio(&self) -> Option<f64> {
        let (before, after) = self.sides()?;
        let before = before.times.minimum().as_secs_f64();
        (before > 0.0).then(|| after.times.minimum().as_secs_f64() / before)
    }

    /// What the row says about the change.
    #[must_use]
    pub fn verdict(&self) -> Verdict {
        let Some((before, after)) = self.sides() else {
            return Verdict::NoComparison;
        };
        if !(before.quiet && after.quiet) {
            Verdict::Disturbed
        } else if after.times.maximum() < before.times.minimum() {
            Verdict::Faster
        } else if after.times.minimum() > before.times.maximum() {
            Verdict::Slower
        } else {
            Verdict::InsideTheNoise
        }
    }

    /// The counters on which one pass before and one pass after disagree,
    /// with the count of each side: a change that moves one has changed
    /// what the engine does, not only how fast. Empty without two
    /// [sides](Self::sides).
    #[must_use]
    pub fn moved_counts(&self) -> Vec<(String, Option<u64>, Option<u64>)> {
        let Some((before, after)) = self.sides() else {
            return Vec::new();
        };
        let mut names: Vec<&String> = before.counts.iter().map(|(name, _)| name).collect();
        for (name, _) in &after.counts {
            if !names.contains(&name) {
                names.push(name);
            }
        }
        names
            .into_iter()
            .map(|name| (name.clone(), before.count(name), after.count(name)))
            .filter(|(_, before, after)| before != after)
            .collect()
    }
}

impl Comparison {
    /// The geometric mean of the [ratios](Row::ratio) of the rows with the
    /// given verdicts, and how many rows that is. `None` if there is none.
    #[must_use]
    pub fn mean_ratio(&self, verdicts: &[Verdict]) -> Option<(f64, usize)> {
        let ratios: Vec<f64> = self
            .rows
            .iter()
            .filter(|row| verdicts.contains(&row.verdict()))
            .filter_map(Row::ratio)
            .filter(|ratio| *ratio > 0.0)
            .collect();
        let logarithms: f64 = ratios.iter().map(|ratio| ratio.ln()).sum();
        (!ratios.is_empty()).then(|| ((logarithms / ratios.len() as f64).exp(), ratios.len()))
    }

    /// How many rows have the given verdict.
    #[must_use]
    pub fn count(&self, verdict: Verdict) -> usize {
        self.rows.iter().filter(|row| row.verdict() == verdict).count()
    }
}

/// Sets the reports of the side before a change against those of the side
/// after it.
#[must_use]
pub fn compare(before: &[Source], after: &[Source]) -> Comparison {
    let mut names: Vec<&str> = Vec::new();
    for source in before.iter().chain(after) {
        for workload in &source.record.workloads {
            if !names.contains(&workload.name.as_str()) {
                names.push(&workload.name);
            }
        }
    }
    let rows = names
        .into_iter()
        .map(|name| Row {
            name: name.to_owned(),
            before: standing(before, name),
            after: standing(after, name),
        })
        .collect();
    let labels = |sources: &[Source]| sources.iter().map(|source| source.label.clone()).collect();
    Comparison {
        before: labels(before),
        after: labels(after),
        conditions: condition_differences(before, after),
        rows,
    }
}

/// What the reports of one side say about the workload called `name`.
fn standing(sources: &[Source], name: &str) -> Standing {
    let mut found = sources
        .iter()
        .flat_map(|source| &source.record.workloads)
        .filter(|workload| workload.name == name)
        .peekable();
    let Some(first) = found.peek().copied() else {
        return Standing::Absent;
    };
    let mut samples: Vec<Sample> = Vec::new();
    let mut counts: Option<&[(String, u64)]> = None;
    let mut page_faults: Option<u64> = None;
    for workload in found {
        let recorded = match &workload.outcome {
            Ok(recorded) => recorded,
            Err(failure) => return Standing::Failed(failure.clone()),
        };
        if workload.size != first.size {
            return Standing::Unsteady(format!(
                "its reports have it at sizes {} and {}",
                first.size, workload.size
            ));
        }
        match counts {
            None => counts = Some(&recorded.counts),
            Some(counts) if counts == recorded.counts => {}
            Some(_) => return Standing::Unsteady("its reports disagree on the counts".to_owned()),
        }
        samples.extend(&recorded.samples);
        page_faults = match (page_faults, recorded.page_faults) {
            (Some(fewest), Some(faults)) => Some(fewest.min(faults)),
            (fewest, faults) => fewest.or(faults),
        };
    }
    let times = |samples: &mut dyn Iterator<Item = Duration>| Times::new(samples.collect());
    let quiet = times(
        &mut samples.iter().filter(|sample| sample.quiet == Some(true)).map(|sample| sample.time),
    );
    let all = times(&mut samples.iter().map(|sample| sample.time));
    let (times, quiet) = match (quiet, all) {
        (Some(quiet), _) => (quiet, true),
        (None, Some(all)) => (all, false),
        // A record has at least one sample per measured workload.
        (None, None) => return Standing::Unsteady("its reports have no times".to_owned()),
    };
    Standing::Measured(Pooled {
        size: first.size,
        times,
        quiet,
        repetitions: samples.len(),
        counts: counts.unwrap_or_default().to_vec(),
        page_faults,
    })
}

/// The conditions that are not the same in every report.
fn condition_differences(before: &[Source], after: &[Source]) -> Vec<ConditionDifference> {
    let mut names: Vec<&str> = Vec::new();
    for source in before.iter().chain(after) {
        for condition in &source.record.conditions {
            if !names.contains(&condition.name.as_str()) {
                names.push(&condition.name);
            }
        }
    }
    let values = |sources: &[Source], name: &str| {
        let mut values: Vec<String> = Vec::new();
        for source in sources {
            let conditions = &source.record.conditions;
            let value = conditions.iter().find(|condition| condition.name == name);
            let value = value.map_or("-", |condition| condition.value.as_str());
            if !values.iter().any(|known| known == value) {
                values.push(value.to_owned());
            }
        }
        values
    };
    names
        .into_iter()
        .map(|name| ConditionDifference {
            name: name.to_owned(),
            before: values(before, name),
            after: values(after, name),
        })
        .filter(|difference| {
            difference.before != difference.after
                || difference.before.len() > 1
                || difference.after.len() > 1
        })
        .collect()
}

#[cfg(test)]
pub(crate) mod tests;
