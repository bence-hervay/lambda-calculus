//! Running `nf` on one term.

use std::fmt;
use std::io::{self, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// What one run of `nf` gave.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ReferenceRun {
    /// From starting the process to its end, as this process saw it.
    pub wall: Duration,
    /// The time `nf` reports for itself, if it did: processor time from
    /// the start of the reduction to the end of printing, in whole
    /// milliseconds.
    pub own: Option<Duration>,
    /// The steps of its combinator machine, as it reports them.
    pub steps: Option<u64>,
    /// The first line it printed, without the line break: the normal form.
    pub normal_form: Vec<u8>,
}

/// Why a run of `nf` gave no normal form.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ReferenceFailure {
    /// The process could not be started, or fed, or waited for.
    Start(String),
    /// It ended unsuccessfully.
    Ended {
        /// How it ended, as the system says: an exit status or a signal.
        status: String,
        /// The last line of its standard error, if it wrote one.
        message: Option<String>,
    },
}

impl fmt::Display for ReferenceFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Start(error) => write!(formatter, "cannot run it: {error}"),
            Self::Ended { status, message: None } => write!(formatter, "it ended with {status}"),
            Self::Ended { status, message: Some(message) } => {
                write!(formatter, "it ended with {status}: {message}")
            }
        }
    }
}

/// Runs `nf` at `path` on `bits`, the term in binary lambda calculus as the
/// characters `0` and `1`.
///
/// `nf` recurses on the host stack over the term it prints, so it is run
/// through `sh` with the stack limit raised as far as the system allows.
/// That shell is part of the wall time, and not of the time `nf` reports.
pub fn run(path: &Path, bits: &[u8]) -> Result<ReferenceRun, ReferenceFailure> {
    let start = |error: io::Error| ReferenceFailure::Start(error.to_string());
    let started = Instant::now();
    let mut child = Command::new("sh")
        .arg("-c")
        .arg(r#"ulimit -s "$(ulimit -H -s)" 2>/dev/null; exec "$0" -b"#)
        .arg(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(start)?;
    // `nf` reads the whole term before it writes anything, so the input
    // can be written in full before the output is read.
    let mut input = child.stdin.take().expect("the input was asked to be piped");
    let written = input.write_all(bits);
    drop(input);
    let output = child.wait_with_output().map_err(start)?;
    let wall = started.elapsed();
    let errors = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        let message = errors.lines().rev().find(|line| !line.trim().is_empty());
        return Err(ReferenceFailure::Ended {
            status: output.status.to_string(),
            message: message.map(|line| line.trim().to_owned()),
        });
    }
    written.map_err(start)?;
    let (steps, own) = summary(&errors);
    let line_end = output.stdout.iter().position(|&byte| byte == b'\n');
    let normal_form = output.stdout[..line_end.unwrap_or(output.stdout.len())].to_vec();
    Ok(ReferenceRun { wall, own, steps, normal_form })
}

/// Reads the steps and the time out of the line `nf` ends its standard
/// error with: `steps 10802334 time 79ms steps/s 136M #GC 9 HP 521714`.
fn summary(errors: &str) -> (Option<u64>, Option<Duration>) {
    for line in errors.lines().rev() {
        let fields: Vec<&str> = line.split_ascii_whitespace().collect();
        if let ["steps", steps, "time", time, ..] = fields.as_slice() {
            let own = time.strip_suffix("ms").and_then(|time| time.parse().ok());
            return (steps.parse().ok(), own.map(Duration::from_millis));
        }
    }
    (None, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_steps_and_the_time_are_read_from_the_last_summary() {
        let errors = "memsize 1048576 GC 936488 -> 373716\n\
                      steps 10802334 time 79ms steps/s 136M #GC 9 HP 521714\n";
        assert_eq!(summary(errors), (Some(10_802_334), Some(Duration::from_millis(79))));
    }

    #[test]
    fn without_a_summary_there_are_no_steps_and_no_time() {
        assert_eq!(summary(""), (None, None));
        assert_eq!(summary("steps 12\n"), (None, None));
        assert_eq!(summary("steps many time 5ms\n"), (None, Some(Duration::from_millis(5))));
        assert_eq!(summary("steps 12 time soon\n"), (Some(12), None));
    }

    #[test]
    fn a_failure_says_how_the_process_ended() {
        let failure =
            ReferenceFailure::Ended { status: "exit status: 3".to_owned(), message: None };
        assert_eq!(failure.to_string(), "it ended with exit status: 3");
        let failure = ReferenceFailure::Ended {
            status: "signal: 11 (SIGSEGV)".to_owned(),
            message: Some("error: out of memory".to_owned()),
        };
        assert_eq!(failure.to_string(), "it ended with signal: 11 (SIGSEGV): error: out of memory");
    }
}
