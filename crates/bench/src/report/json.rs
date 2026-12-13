//! Reports as JSON.
//!
//! One object with two members: `conditions`, and `workloads`, an array
//! with an object per workload. The conditions say how the repetitions
//! were counted: `repetitions` is their fixed number, or `null` where they
//! went on until `quiet_repetitions` of them had run undisturbed or
//! `maximum_seconds` had passed. A workload that was measured has
//! `"status": "measured"` and:
//!
//! * `seconds`: the `minimum`, `median` and `maximum` of the repetitions,
//!   their `spread`, every one of the `samples` in the order they were
//!   taken, and for each sample whether it ran `quiet`;
//! * `quiet_repetitions`, how many did, and the time all repetitions took
//!   (`elapsed_seconds`), the thread waited for a processor
//!   (`waited_seconds`) and the rest of the machine was busy
//!   (`others_seconds`);
//! * `page_faults`, of one pass;
//! * `counts`, what one pass counted, by counter name, and `per_second`,
//!   the rates of the fastest repetition.
//!
//! One that was not measured has `"status": "failed"` and the reason as
//! `failure`. Numbers that the system does not provide are `null`; counters
//! that the engine does not keep are left out.
//!
//! [`crate::compare::Record`] reads such a report back, as far as a
//! comparison of two of them needs it.

use std::io::{self, Write};

use crate::json::write::{array, decimal, indented, null, object, seconds, string};
use crate::measure::{
    Conditions, Counter, Entry, LoadAverage, Measurement, Repetitions, Report, SizeChoice,
};

/// Writes `report` as JSON, indented, with a final line break.
///
/// # Errors
///
/// Fails if the writer does.
pub fn write(report: &Report, writer: &mut impl Write) -> io::Result<()> {
    let workloads: Vec<String> = report.entries.iter().map(entry).collect();
    let document =
        object(&[("conditions", conditions(&report.conditions)), ("workloads", array(&workloads))]);
    writeln!(writer, "{}", indented(&document))
}

pub(super) fn conditions(conditions: &Conditions) -> String {
    let Conditions { profile, options, processor, logical_processors, load_before, load_after } =
        conditions;
    let size = match options.size {
        SizeChoice::Full => string("full"),
        SizeChoice::Quick => string("quick"),
        SizeChoice::Fixed(size) => size.get().to_string(),
    };
    let load = |load: &Option<LoadAverage>| {
        load.map_or_else(null, |load| {
            let averages = [load.one_minute, load.five_minutes, load.fifteen_minutes];
            array(&averages.map(|average| decimal(average, 2)))
        })
    };
    let (repetitions, quiet_repetitions, maximum_seconds) = match options.repetitions {
        Repetitions::Count(count) => (count.max(1).to_string(), null(), null()),
        Repetitions::UntilQuiet { quiet, maximum_time } => {
            (null(), quiet.max(1).to_string(), seconds(maximum_time))
        }
    };
    object(&[
        ("profile", string(profile.name())),
        ("threads", 1.to_string()),
        ("size", size),
        ("warm_up", options.warm_up.to_string()),
        ("repetitions", repetitions),
        ("quiet_repetitions", quiet_repetitions),
        ("maximum_seconds", maximum_seconds),
        ("minimum_seconds", seconds(options.minimum_time)),
        (
            "machine",
            object(&[
                ("share_closed_subterms", options.machine.share_closed_subterms.to_string()),
                (
                    "collection_minimum_objects",
                    options.machine.collection.minimum_objects.to_string(),
                ),
                ("collection_growth_factor", options.machine.collection.growth_factor.to_string()),
                (
                    "collection_young_objects",
                    match options.machine.collection.young_objects {
                        usize::MAX => null(),
                        young => young.to_string(),
                    },
                ),
                ("memory", string(options.machine_memory.name())),
            ]),
        ),
        ("processor", processor.as_deref().map_or_else(null, string)),
        ("logical_processors", logical_processors.map_or_else(null, |count| count.to_string())),
        ("load_average_before", load(load_before)),
        ("load_average_after", load(load_after)),
        (
            "timed",
            string(
                "the engine's run on a term already in a store; building the term, copying \
                 the store and checking the result are not timed",
            ),
        ),
    ])
}

fn entry(entry: &Entry) -> String {
    let mut members = vec![
        ("name", string(&entry.name)),
        ("family", string(entry.family.name())),
        ("engine", string(entry.engine.name())),
        ("size", entry.size.get().to_string()),
        ("size_unit", string(entry.size_unit)),
    ];
    match &entry.outcome {
        Ok(measurement) => {
            members.push(("status", string("measured")));
            members.extend(measured(measurement));
        }
        Err(failure) => {
            members.push(("status", string("failed")));
            members.push(("failure", string(&failure.to_string())));
        }
    }
    object(&members)
}

fn measured(measurement: &Measurement) -> Vec<(&'static str, String)> {
    let Measurement { times, rounds, first_pass: _, terms, counts, disturbances, page_faults } =
        measurement;
    let quiet: Vec<String> = disturbances
        .iter()
        .map(|disturbance| disturbance.is_quiet().map_or_else(null, |quiet| quiet.to_string()))
        .collect();
    let samples: Vec<String> = times.samples().iter().map(|&time| seconds(time)).collect();
    let counted: Vec<(&str, String)> = Counter::ALL
        .into_iter()
        .filter_map(|counter| Some((counter.name(), counts.get(counter)?.to_string())))
        .collect();
    let rates: Vec<(&str, String)> = Counter::ALL
        .into_iter()
        .filter_map(|counter| Some((counter.name(), decimal(measurement.per_second(counter)?, 1))))
        .collect();
    vec![
        ("terms", terms.to_string()),
        ("rounds", rounds.to_string()),
        (
            "seconds",
            object(&[
                ("minimum", seconds(times.minimum())),
                ("median", seconds(times.median())),
                ("maximum", seconds(times.maximum())),
                ("spread", decimal(times.spread(), 6)),
                ("samples", array(&samples)),
                ("quiet", array(&quiet)),
            ]),
        ),
        ("quiet_repetitions", measurement.quiet_repetitions().map_or_else(null, |n| n.to_string())),
        ("elapsed_seconds", seconds(measurement.elapsed())),
        ("waited_seconds", measurement.waited().map_or_else(null, seconds)),
        ("others_seconds", measurement.others().map_or_else(null, seconds)),
        ("page_faults", page_faults.map_or_else(null, |faults| faults.to_string())),
        ("counts", object(&counted)),
        ("per_second", object(&rates)),
    ]
}
