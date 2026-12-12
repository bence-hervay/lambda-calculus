//! Reports as JSON.
//!
//! One object with two members: `conditions`, and `workloads`, an array
//! with an object per workload. A workload that was measured has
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

use std::io::{self, Write};
use std::time::Duration;

use crate::measure::{Conditions, Counter, Entry, LoadAverage, Measurement, Report, SizeChoice};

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

fn conditions(conditions: &Conditions) -> String {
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
    object(&[
        ("profile", string(profile.name())),
        ("threads", 1.to_string()),
        ("size", size),
        ("warm_up", options.warm_up.to_string()),
        ("repetitions", options.repetitions.max(1).to_string()),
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
    let Measurement { times, rounds, terms, counts, disturbances, page_faults } = measurement;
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

fn null() -> String {
    "null".to_owned()
}

/// A time in seconds, to the nanosecond.
fn seconds(time: Duration) -> String {
    format!("{}.{:09}", time.as_secs(), time.subsec_nanos())
}

/// A number with a fixed count of decimal places. JSON has no infinities
/// and no NaN; they become `null`.
fn decimal(value: f64, places: usize) -> String {
    if value.is_finite() { format!("{value:.places$}") } else { null() }
}

/// A string, with everything escaped that JSON requires.
fn string(text: &str) -> String {
    let mut quoted = String::with_capacity(text.len() + 2);
    quoted.push('"');
    for character in text.chars() {
        match character {
            '"' => quoted.push_str("\\\""),
            '\\' => quoted.push_str("\\\\"),
            '\n' => quoted.push_str("\\n"),
            '\r' => quoted.push_str("\\r"),
            '\t' => quoted.push_str("\\t"),
            control if control < ' ' => quoted.push_str(&format!("\\u{:04x}", control as u32)),
            other => quoted.push(other),
        }
    }
    quoted.push('"');
    quoted
}

/// An array of values that are JSON already.
fn array(values: &[String]) -> String {
    format!("[{}]", values.join(","))
}

/// An object whose values are JSON already.
fn object(members: &[(&str, String)]) -> String {
    let members: Vec<String> =
        members.iter().map(|(key, value)| format!("{}:{value}", string(key))).collect();
    format!("{{{}}}", members.join(","))
}

/// Compact JSON with line breaks and two spaces per level. Arrays of
/// numbers stay on one line.
fn indented(compact: &str) -> String {
    let mut text = String::with_capacity(compact.len() * 2);
    let mut depth = 0_usize;
    let mut in_string = false;
    let mut escaped = false;
    // For each open bracket, whether its contents are broken over lines.
    let mut broken: Vec<bool> = Vec::new();
    let characters: Vec<char> = compact.chars().collect();
    let line = |text: &mut String, depth: usize| {
        text.push('\n');
        text.push_str(&"  ".repeat(depth));
    };
    for (position, &character) in characters.iter().enumerate() {
        if in_string {
            text.push(character);
            match character {
                _ if escaped => escaped = false,
                '\\' => escaped = true,
                '"' => in_string = false,
                _ => {}
            }
            continue;
        }
        match character {
            '"' => {
                in_string = true;
                text.push(character);
            }
            '{' | '[' => {
                // An object is always broken; an array only if it holds
                // objects or strings.
                let next = characters.get(position + 1).copied();
                let closes_at_once = matches!(next, Some('}' | ']'));
                let breaks =
                    !closes_at_once && (character == '{' || matches!(next, Some('{' | '"')));
                broken.push(breaks);
                text.push(character);
                if breaks {
                    depth += 1;
                    line(&mut text, depth);
                }
            }
            '}' | ']' => {
                if broken.pop() == Some(true) {
                    depth -= 1;
                    line(&mut text, depth);
                }
                text.push(character);
            }
            ',' => {
                text.push(character);
                if broken.last() == Some(&true) {
                    line(&mut text, depth);
                } else {
                    text.push(' ');
                }
            }
            ':' => text.push_str(": "),
            other => text.push(other),
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strings_are_escaped() {
        assert_eq!(string("plain λ"), "\"plain λ\"");
        assert_eq!(string("a \"quoted\" \\ word"), "\"a \\\"quoted\\\" \\\\ word\"");
        assert_eq!(string("line\nbreak\ttab\r"), "\"line\\nbreak\\ttab\\r\"");
        assert_eq!(string("\u{1}"), "\"\\u0001\"");
    }

    #[test]
    fn numbers_are_plain_decimals_or_null() {
        assert_eq!(decimal(0.25, 2), "0.25");
        assert_eq!(decimal(0.125, 2), "0.12");
        assert_eq!(decimal(3.0, 1), "3.0");
        assert_eq!(decimal(0.039_999_999_999_999_93, 6), "0.040000");
        assert_eq!(decimal(f64::INFINITY, 1), "null");
        assert_eq!(decimal(f64::NAN, 1), "null");
        assert_eq!(seconds(Duration::from_nanos(1_234_567_890)), "1.234567890");
        assert_eq!(seconds(Duration::from_nanos(42)), "0.000000042");
    }

    #[test]
    fn objects_are_broken_over_lines_and_arrays_of_numbers_are_not() {
        let document = object(&[
            ("name", string("a, {b}: [c]")),
            ("samples", array(&["1.5".to_owned(), "2.5".to_owned()])),
            ("empty", object(&[])),
            ("none", array(&[])),
            ("list", array(&[object(&[("x", "1".to_owned())]), object(&[])])),
        ]);
        let expected = "{\n  \"name\": \"a, {b}: [c]\",\n  \"samples\": [1.5, 2.5],\n  \
                        \"empty\": {},\n  \"none\": [],\n  \"list\": [\n    {\n      \"x\": 1\n    \
                        },\n    {}\n  ]\n}";
        assert_eq!(indented(&document), expected);
    }
}
