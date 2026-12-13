//! A ledger written to a file and read back, so that evidence gathered by
//! one run counts in the next.
//!
//! The file is text: the line `lambda-emulate ledger 1`, then a line a
//! component, its fields separated by tabs: the name of its definition,
//! the digest of its term in 32 hexadecimal digits, the applications, the
//! agreements, the agreements at later positions, the positions of the
//! comparisons (numbers separated by commas, or `-` for none), at how
//! many positions of a run it is applied (`unknown`, `one` or
//! `several`), the disagreements, the applications reduced, their beta-steps and
//! instructions, the applications computed natively and their time in
//! nanoseconds, and the first disagreement (`-`, or its position, a colon
//! and what the two sides gave, with `\`, a tab and a line break written
//! `\\`, `\t` and `\n`).

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::collections::hash_map::Entry;
use std::fmt;
use std::io::{self, Write};
use std::time::Duration;

use lambda_term::TermDigest;

use super::ledger::{Evidence, KnownComponent, Ledger, PositionsInARun};
use crate::model::Position;

/// The first line of a ledger's file.
const HEADER: &str = "lambda-emulate ledger 1";

/// The fields of a component's line.
const FIELDS: usize = 14;

/// What is wrong with a line of a ledger's file.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum LedgerProblem {
    /// The first line is not a ledger's.
    NotALedger,
    /// A line has another number of fields.
    FieldCount {
        /// The fields it has.
        found: usize,
    },
    /// A component has no name.
    EmptyName,
    /// A digest is not 32 hexadecimal digits.
    Digest {
        /// The text.
        text: String,
    },
    /// A count is not a number that fits.
    Number {
        /// The field.
        field: &'static str,
        /// The text.
        text: String,
    },
    /// A text has a `\` before something it does not escape.
    Escape {
        /// The text.
        text: String,
    },
    /// The positions in a run are not one of their words.
    PositionsInARun {
        /// The text.
        text: String,
    },
    /// A first disagreement is not a position, a colon and a text.
    Disagreement {
        /// The text.
        text: String,
    },
    /// The same component has a line before.
    Repeated {
        /// The component.
        component: String,
    },
}

/// A ledger's file that cannot be read, and the line it fails at, from 1.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LedgerFileError {
    /// The line.
    pub line: usize,
    /// What is wrong with it.
    pub problem: LedgerProblem,
}

impl fmt::Display for LedgerFileError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "line {} of the ledger: ", self.line)?;
        match &self.problem {
            LedgerProblem::NotALedger => write!(formatter, "the first line is not `{HEADER}`"),
            LedgerProblem::FieldCount { found } => {
                write!(formatter, "{found} fields where a component has {FIELDS}")
            }
            LedgerProblem::EmptyName => formatter.write_str("a component without a name"),
            LedgerProblem::Digest { text } => {
                write!(formatter, "`{text}` is not 32 hexadecimal digits")
            }
            LedgerProblem::Number { field, text } => {
                write!(formatter, "the {field} `{text}` is not a count")
            }
            LedgerProblem::Escape { text } => {
                write!(formatter, "`{text}` has a `\\` before what it does not escape")
            }
            LedgerProblem::PositionsInARun { text } => {
                write!(
                    formatter,
                    "`{text}` is not `unknown`, `one` or `several` positions in a run"
                )
            }
            LedgerProblem::Disagreement { text } => {
                write!(formatter, "`{text}` is not a position, a colon and a text")
            }
            LedgerProblem::Repeated { component } => {
                write!(formatter, "{component} has a line before")
            }
        }
    }
}

impl std::error::Error for LedgerFileError {}

/// `text` with `\`, tabs and line breaks escaped.
fn escape(text: &str) -> String {
    text.replace('\\', "\\\\").replace('\t', "\\t").replace('\n', "\\n")
}

/// `text` with its escapes undone, if every `\` escapes something.
fn unescape(text: &str) -> Option<String> {
    let mut plain = String::with_capacity(text.len());
    let mut characters = text.chars();
    while let Some(character) = characters.next() {
        if character == '\\' {
            plain.push(match characters.next()? {
                '\\' => '\\',
                't' => '\t',
                'n' => '\n',
                _ => return None,
            });
        } else {
            plain.push(character);
        }
    }
    Some(plain)
}

impl Ledger {
    /// Writes every component's evidence onto `writer`, in the order of
    /// [`components`](Self::components), as the [module](super) says.
    ///
    /// # Errors
    ///
    /// Fails where `writer` does.
    pub fn write(&self, mut writer: impl Write) -> io::Result<()> {
        writeln!(writer, "{HEADER}")?;
        for (component, evidence) in self.components() {
            let positions = if evidence.positions.is_empty() {
                "-".to_owned()
            } else {
                let numbers: Vec<String> =
                    evidence.positions.iter().map(|position| position.0.to_string()).collect();
                numbers.join(",")
            };
            let first = evidence.first_disagreement.as_ref().map_or_else(
                || "-".to_owned(),
                |(position, text)| format!("{}:{}", position.0, escape(text)),
            );
            let nanoseconds = u64::try_from(evidence.native_time.as_nanos()).unwrap_or(u64::MAX);
            writeln!(
                writer,
                "{}\t{}\t{}\t{}\t{}\t{positions}\t{}\t{}\t{}\t{}\t{}\t{}\t{nanoseconds}\t{first}",
                escape(&component.name),
                component.digest,
                evidence.applications,
                evidence.agreements,
                evidence.later_agreements,
                evidence.positions_in_a_run,
                evidence.disagreements,
                evidence.reduced,
                evidence.beta_steps,
                evidence.instructions,
                evidence.native,
            )?;
        }
        Ok(())
    }

    /// The ledger written in `text`, at the first position.
    ///
    /// # Errors
    ///
    /// Fails at the first line that is not as the [module](super) says, or
    /// that repeats a component.
    pub fn read(text: &str) -> Result<Self, LedgerFileError> {
        let mut lines = text.lines().enumerate().map(|(index, line)| (index + 1, line));
        if lines.next().map(|(_, line)| line) != Some(HEADER) {
            return Err(LedgerFileError { line: 1, problem: LedgerProblem::NotALedger });
        }
        let mut ledger = Self::new();
        for (line, text) in lines {
            let fail = |problem| LedgerFileError { line, problem };
            let (component, evidence) = read_line(text).map_err(fail)?;
            match ledger.evidence.entry(component) {
                Entry::Occupied(occupied) => {
                    let component = occupied.key().to_string();
                    return Err(fail(LedgerProblem::Repeated { component }));
                }
                Entry::Vacant(vacant) => {
                    vacant.insert(evidence);
                }
            }
        }
        Ok(ledger)
    }
}

/// The component and evidence of a line.
fn read_line(text: &str) -> Result<(KnownComponent, Evidence), LedgerProblem> {
    let fields: Vec<&str> = text.split('\t').collect();
    let [
        name,
        digest,
        applications,
        agreements,
        later,
        positions,
        in_a_run,
        disagreements,
        reduced,
        beta,
        instructions,
        native,
        nanoseconds,
        first,
    ] = fields[..]
    else {
        return Err(LedgerProblem::FieldCount { found: fields.len() });
    };
    let escaped =
        |text: &str| unescape(text).ok_or_else(|| LedgerProblem::Escape { text: text.to_owned() });
    let name = escaped(name)?;
    if name.is_empty() {
        return Err(LedgerProblem::EmptyName);
    }
    let bad_digest = || LedgerProblem::Digest { text: digest.to_owned() };
    if digest.len() != 32 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(bad_digest());
    }
    let digest = TermDigest::new(u128::from_str_radix(digest, 16).map_err(|_| bad_digest())?);
    let count = |field: &'static str, text: &str| {
        text.parse::<u64>().map_err(|_| LedgerProblem::Number { field, text: text.to_owned() })
    };
    let positions = if positions == "-" {
        BTreeSet::new()
    } else {
        positions
            .split(',')
            .map(|number| {
                number.parse().map(Position).map_err(|_| LedgerProblem::Number {
                    field: "position",
                    text: number.to_owned(),
                })
            })
            .collect::<Result<_, _>>()?
    };
    let positions_in_a_run = PositionsInARun::ALL
        .into_iter()
        .find(|value| value.name() == in_a_run)
        .ok_or_else(|| LedgerProblem::PositionsInARun { text: in_a_run.to_owned() })?;
    let first_disagreement = if first == "-" {
        None
    } else {
        let bad = || LedgerProblem::Disagreement { text: first.to_owned() };
        let (position, shown) = first.split_once(':').ok_or_else(bad)?;
        let position = Position(position.parse().map_err(|_| bad())?);
        Some((position, escaped(shown)?))
    };
    let evidence = Evidence {
        applications: count("applications", applications)?,
        agreements: count("agreements", agreements)?,
        later_agreements: count("later agreements", later)?,
        positions,
        positions_in_a_run,
        disagreements: count("disagreements", disagreements)?,
        first_disagreement,
        reduced: count("reduced applications", reduced)?,
        beta_steps: count("beta-steps", beta)?,
        instructions: count("instructions", instructions)?,
        native: count("native applications", native)?,
        native_time: Duration::from_nanos(count("nanoseconds", nanoseconds)?),
    };
    Ok((KnownComponent { name: Cow::Owned(name), digest }, evidence))
}
