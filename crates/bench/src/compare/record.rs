//! A report read back from its JSON.

use std::fmt;
use std::time::Duration;

use crate::json::{self, Json, JsonError};

/// A report as [`crate::report::json`] wrote it, as far as a comparison
/// needs it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Record {
    /// The conditions the report was taken under, one entry per value, in
    /// the order they are written. A value inside an object is named by the
    /// path to it, `machine.collection_growth_factor`; the numbers of an
    /// array stand together, `0.50, 0.25, 0.12`.
    pub conditions: Vec<Condition>,
    /// The workloads, in the order they ran.
    pub workloads: Vec<RecordedWorkload>,
}

/// One of the conditions of a report, as text.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Condition {
    /// What the condition is called in the report.
    pub name: String,
    /// What it was. Text stands as it is; anything else as it is written
    /// in JSON.
    pub value: String,
}

/// What a report says of one workload.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RecordedWorkload {
    /// The name of the workload.
    pub name: String,
    /// The size it ran at.
    pub size: u64,
    /// What was measured, or why nothing was, in the words of the report.
    pub outcome: Result<Recorded, String>,
}

/// The measurement of one workload, as a report records it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Recorded {
    /// The time of each timed repetition, in the order they were run.
    pub samples: Vec<Sample>,
    /// What one pass counted, by the name of the counter, in the order of
    /// the report.
    pub counts: Vec<(String, u64)>,
    /// The page faults of one pass, where the system said.
    pub page_faults: Option<u64>,
}

/// One timed repetition.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Sample {
    /// How long it took.
    pub time: Duration,
    /// Whether it ran undisturbed, where the system said.
    pub quiet: Option<bool>,
}

/// Text that is not a report.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum RecordError {
    /// It is not JSON.
    Json(JsonError),
    /// It is JSON, and a value in it is not what a report has in that
    /// place.
    Shape {
        /// The path to the value, as in `workloads[2].seconds.samples`.
        place: String,
        /// What a report has there.
        expected: &'static str,
        /// What was found: the kind of value, or `nothing`.
        found: &'static str,
    },
}

impl fmt::Display for RecordError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(error) => write!(formatter, "it is not JSON: {error}"),
            Self::Shape { place, expected, found } => {
                write!(formatter, "it is not a report: `{place}` is {found}, not {expected}")
            }
        }
    }
}

impl std::error::Error for RecordError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(error) => Some(error),
            Self::Shape { .. } => None,
        }
    }
}

impl From<JsonError> for RecordError {
    fn from(error: JsonError) -> Self {
        Self::Json(error)
    }
}

impl Record {
    /// Reads a report from the JSON it was written as.
    ///
    /// # Errors
    ///
    /// Fails if `text` is not JSON, or not the JSON of a report: the error
    /// names the first value that is missing or of the wrong kind. Members
    /// that a report does not have are passed over, so that a report
    /// written by a later version can still be read.
    pub fn read(text: &str) -> Result<Self, RecordError> {
        let document = json::parse(text)?;
        let root = Place { path: String::new(), value: Some(&document) };
        let mut conditions = Vec::new();
        for (name, value) in root.member("conditions").members()? {
            flatten(name, value, &mut conditions);
        }
        let workloads = root.member("workloads").items()?;
        let workloads = workloads.iter().map(workload).collect::<Result<_, _>>()?;
        Ok(Self { conditions, workloads })
    }
}

/// Adds the values under `value` to `conditions`, each under its path.
fn flatten(name: &str, value: &Json, conditions: &mut Vec<Condition>) {
    match value {
        Json::Object(members) => {
            for (member, value) in members {
                flatten(&format!("{name}.{member}"), value, conditions);
            }
        }
        other => conditions.push(Condition { name: name.to_owned(), value: plain(other) }),
    }
}

/// A value on one line: text as it is, numbers as they are written, the
/// items of an array after one another.
fn plain(value: &Json) -> String {
    match value {
        Json::Null => "-".to_owned(),
        Json::Boolean(boolean) => boolean.to_string(),
        Json::Number(number) => number.clone(),
        Json::String(text) => text.clone(),
        Json::Array(items) => {
            let items: Vec<String> = items.iter().map(plain).collect();
            items.join(", ")
        }
        Json::Object(members) => {
            let members: Vec<String> =
                members.iter().map(|(name, value)| format!("{name}: {}", plain(value))).collect();
            format!("{{{}}}", members.join(", "))
        }
    }
}

fn workload(place: &Place<'_>) -> Result<RecordedWorkload, RecordError> {
    let name = place.member("name").text()?.to_owned();
    let size = place.member("size").count()?;
    let status = place.member("status");
    let outcome = match status.text()? {
        "measured" => Ok(recorded(place)?),
        "failed" => Err(place.member("failure").text()?.to_owned()),
        _ => return Err(status.is_not("`measured` or `failed`")),
    };
    Ok(RecordedWorkload { name, size, outcome })
}

fn recorded(place: &Place<'_>) -> Result<Recorded, RecordError> {
    let seconds = place.member("seconds");
    let times = seconds.member("samples");
    let quiet = seconds.member("quiet");
    let (time_items, quiet_items) = (times.items()?, quiet.items()?);
    if time_items.is_empty() {
        return Err(times.is_not("at least one time"));
    }
    if time_items.len() != quiet_items.len() {
        return Err(quiet.is_not("one entry for each of the samples"));
    }
    let samples = time_items
        .iter()
        .zip(&quiet_items)
        .map(|(time, quiet)| Ok(Sample { time: time.seconds()?, quiet: quiet.optional_boolean()? }))
        .collect::<Result<_, RecordError>>()?;
    let counts = place.member("counts");
    let counts = counts
        .members()?
        .iter()
        .map(|(name, _)| Ok((name.clone(), counts.member(name).count()?)))
        .collect::<Result<_, RecordError>>()?;
    let page_faults = place.member("page_faults").optional_count()?;
    Ok(Recorded { samples, counts, page_faults })
}

/// A place in a document: the path to it, and the value there if there is
/// one.
struct Place<'json> {
    path: String,
    value: Option<&'json Json>,
}

impl<'json> Place<'json> {
    fn member(&self, name: &str) -> Place<'json> {
        let path =
            if self.path.is_empty() { name.to_owned() } else { format!("{}.{name}", self.path) };
        Place { path, value: self.value.and_then(|value| value.member(name)) }
    }

    /// The error for a value that is not `expected`.
    fn is_not(&self, expected: &'static str) -> RecordError {
        let place =
            if self.path.is_empty() { "the document".to_owned() } else { self.path.clone() };
        RecordError::Shape { place, expected, found: self.value.map_or("nothing", Json::kind) }
    }

    fn text(&self) -> Result<&'json str, RecordError> {
        match self.value {
            Some(Json::String(text)) => Ok(text),
            _ => Err(self.is_not("a string")),
        }
    }

    fn count(&self) -> Result<u64, RecordError> {
        let expected = "a whole number";
        match self.value {
            Some(Json::Number(number)) => number.parse().map_err(|_| self.is_not(expected)),
            _ => Err(self.is_not(expected)),
        }
    }

    fn optional_count(&self) -> Result<Option<u64>, RecordError> {
        match self.value {
            Some(Json::Null) => Ok(None),
            _ => self.count().map(Some).map_err(|_| self.is_not("a whole number or null")),
        }
    }

    fn optional_boolean(&self) -> Result<Option<bool>, RecordError> {
        match self.value {
            Some(Json::Null) => Ok(None),
            Some(Json::Boolean(boolean)) => Ok(Some(*boolean)),
            _ => Err(self.is_not("true, false or null")),
        }
    }

    fn seconds(&self) -> Result<Duration, RecordError> {
        let expected = "a time in seconds";
        match self.value {
            Some(Json::Number(number)) => seconds(number).ok_or_else(|| self.is_not(expected)),
            _ => Err(self.is_not(expected)),
        }
    }

    fn items(&self) -> Result<Vec<Place<'json>>, RecordError> {
        match self.value {
            Some(Json::Array(items)) => Ok(items
                .iter()
                .enumerate()
                .map(|(position, item)| Place {
                    path: format!("{}[{position}]", self.path),
                    value: Some(item),
                })
                .collect()),
            _ => Err(self.is_not("an array")),
        }
    }

    fn members(&self) -> Result<&'json [(String, Json)], RecordError> {
        match self.value {
            Some(Json::Object(members)) => Ok(members),
            _ => Err(self.is_not("an object")),
        }
    }
}

/// A time from a number of seconds. A plain decimal, which is what the
/// reports have, is read digit by digit and comes back to the nanosecond;
/// anything else goes through floating point.
fn seconds(number: &str) -> Option<Duration> {
    let (whole, fraction) = number.split_once('.').unwrap_or((number, ""));
    let digits = |text: &str| text.bytes().all(|byte| byte.is_ascii_digit());
    if !whole.is_empty() && digits(whole) && digits(fraction) {
        let nanoseconds: String = fraction.chars().chain(std::iter::repeat('0')).take(9).collect();
        return Some(Duration::new(whole.parse().ok()?, nanoseconds.parse().ok()?));
    }
    Duration::try_from_secs_f64(number.parse().ok()?).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_decimals_come_back_to_the_nanosecond() {
        assert_eq!(seconds("0.000000042"), Some(Duration::from_nanos(42)));
        assert_eq!(seconds("1.234567890"), Some(Duration::from_nanos(1_234_567_890)));
        assert_eq!(seconds("3"), Some(Duration::from_secs(3)));
        assert_eq!(seconds("0.5"), Some(Duration::from_millis(500)));
        assert_eq!(seconds("0.0000000019"), Some(Duration::from_nanos(1)), "cut, not rounded");
        assert_eq!(seconds("25e-3"), Some(Duration::from_millis(25)));
        assert_eq!(seconds("-1"), None);
        assert_eq!(seconds("1e400"), None);
        assert_eq!(seconds("99999999999999999999999"), None);
    }

    const SMALL: &str = r#"{
      "conditions": {"profile": "release", "machine": {"growth": 3, "share": true},
                     "load_average_before": [0.50, 0.25], "processor": null},
      "workloads": [
        {"name": "a", "size": 3, "status": "measured", "later": [1],
         "seconds": {"samples": [0.002000000, 0.001000000], "quiet": [true, null]},
         "page_faults": null, "counts": {"beta-steps": 18446744073709551615, "thunks": 0}},
        {"name": "b", "size": 4, "status": "failed", "failure": "it has the wrong result"}
      ]
    }"#;

    #[test]
    fn a_report_is_read_back_with_what_a_comparison_needs() {
        let record = Record::read(SMALL).unwrap();
        let condition =
            |name: &str, value: &str| Condition { name: name.to_owned(), value: value.to_owned() };
        assert_eq!(
            record.conditions,
            [
                condition("profile", "release"),
                condition("machine.growth", "3"),
                condition("machine.share", "true"),
                condition("load_average_before", "0.50, 0.25"),
                condition("processor", "-"),
            ]
        );
        let sample =
            |milliseconds, quiet| Sample { time: Duration::from_millis(milliseconds), quiet };
        assert_eq!(
            record.workloads,
            [
                RecordedWorkload {
                    name: "a".to_owned(),
                    size: 3,
                    outcome: Ok(Recorded {
                        samples: vec![sample(2, Some(true)), sample(1, None)],
                        counts: vec![("beta-steps".to_owned(), u64::MAX), ("thunks".to_owned(), 0)],
                        page_faults: None,
                    }),
                },
                RecordedWorkload {
                    name: "b".to_owned(),
                    size: 4,
                    outcome: Err("it has the wrong result".to_owned()),
                },
            ]
        );
    }

    /// `SMALL` with one piece of text replaced by another.
    fn broken(from: &str, to: &str) -> RecordError {
        assert!(SMALL.contains(from), "{from}");
        Record::read(&SMALL.replacen(from, to, 1)).unwrap_err()
    }

    #[test]
    fn a_value_of_the_wrong_kind_is_named_by_its_path() {
        let shape = |place: &str, expected, found| RecordError::Shape {
            place: place.to_owned(),
            expected,
            found,
        };
        assert_eq!(
            broken("\"conditions\"", "\"terms\""),
            shape("conditions", "an object", "nothing")
        );
        assert_eq!(
            broken("\"workloads\": [", "\"workloads\": 3, \"other\": ["),
            shape("workloads", "an array", "a number")
        );
        assert_eq!(
            broken("\"name\": \"b\"", "\"name\": 7"),
            shape("workloads[1].name", "a string", "a number")
        );
        assert_eq!(
            broken("\"size\": 3", "\"size\": 3.5"),
            shape("workloads[0].size", "a whole number", "a number")
        );
        assert_eq!(
            broken("\"size\": 4", "\"size\": -4"),
            shape("workloads[1].size", "a whole number", "a number")
        );
        assert_eq!(
            broken("\"status\": \"failed\"", "\"status\": \"skipped\""),
            shape("workloads[1].status", "`measured` or `failed`", "a string")
        );
        assert_eq!(
            broken(", \"failure\": \"it has the wrong result\"", ""),
            shape("workloads[1].failure", "a string", "nothing")
        );
        assert_eq!(
            broken("[0.002000000, 0.001000000]", "[]"),
            shape("workloads[0].seconds.samples", "at least one time", "an array")
        );
        assert_eq!(
            broken("0.001000000]", "\"fast\"]"),
            shape("workloads[0].seconds.samples[1]", "a time in seconds", "a string")
        );
        assert_eq!(
            broken("[true, null]", "[true]"),
            shape("workloads[0].seconds.quiet", "one entry for each of the samples", "an array")
        );
        assert_eq!(
            broken("[true, null]", "[true, 1]"),
            shape("workloads[0].seconds.quiet[1]", "true, false or null", "a number")
        );
        assert_eq!(
            broken("\"thunks\": 0", "\"thunks\": null"),
            shape("workloads[0].counts.thunks", "a whole number", "null")
        );
        assert_eq!(
            broken("\"page_faults\": null", "\"page_faults\": \"few\""),
            shape("workloads[0].page_faults", "a whole number or null", "a string")
        );
        assert_eq!(Record::read("[]").unwrap_err(), shape("conditions", "an object", "nothing"));
    }

    #[test]
    fn text_that_is_no_report_says_so_in_a_sentence() {
        let error = Record::read("{\"conditions\": {}, \"workloads\": [{}]}").unwrap_err();
        assert_eq!(
            error.to_string(),
            "it is not a report: `workloads[0].name` is nothing, not a string"
        );
        let error = Record::read("{\"conditions\": {},").unwrap_err();
        assert_eq!(
            error.to_string(),
            "it is not JSON: line 1, column 19: the text ends where the name of a member was \
             expected"
        );
        assert!(std::error::Error::source(&error).is_some());
    }
}
