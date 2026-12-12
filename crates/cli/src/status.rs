//! The exit statuses of the command.

use std::fmt::Write as _;
use std::process::ExitCode;

/// How a run of the command ended, as the process reports it to its caller.
///
/// The statuses are few and each has one meaning, so a script can tell a
/// term that was refused from a reduction that merely ran out of fuel.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ExitStatus {
    /// The command did what was asked.
    Success,
    /// The input was refused: a malformed term, an unknown name, or a
    /// result larger than a limit allows.
    Refused,
    /// The command line itself was wrong.
    Usage,
    /// A reduction stopped before it finished: it ran out of fuel, or the
    /// term outgrew the specification.
    Unfinished,
    /// A file or stream could not be read or written.
    InputOutput,
    /// A self-test found a case that does not hold.
    CheckFailed,
}

impl ExitStatus {
    /// Every status, in the order of their codes.
    pub const ALL: [Self; 6] = [
        Self::Success,
        Self::Refused,
        Self::Usage,
        Self::Unfinished,
        Self::InputOutput,
        Self::CheckFailed,
    ];

    /// The number the process exits with.
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::Success => 0,
            Self::Refused => 1,
            // The code clap and most command-line tools use for this.
            Self::Usage => 2,
            Self::Unfinished => 3,
            Self::InputOutput => 4,
            Self::CheckFailed => 5,
        }
    }

    /// What the status means, in a few words for the help text.
    #[must_use]
    pub const fn meaning(self) -> &'static str {
        match self {
            Self::Success => "success",
            Self::Refused => {
                "the input was refused: a malformed term, an unknown name, or a result over a limit"
            }
            Self::Usage => "the command line was wrong",
            Self::Unfinished => "a reduction stopped before it finished",
            Self::InputOutput => "a file or stream could not be read or written",
            Self::CheckFailed => {
                "a self-test failed: a corpus case, a library measurement, or a program whose \
                 two runs disagree"
            }
        }
    }

    /// The table of statuses that the help of the command ends with.
    #[must_use]
    pub fn help() -> String {
        let mut help = String::from("Exit status:\n");
        for status in Self::ALL {
            // Writing to a `String` cannot fail.
            let _ = writeln!(help, "  {}  {}", status.code(), status.meaning());
        }
        help.truncate(help.trim_end().len());
        help
    }
}

impl From<ExitStatus> for ExitCode {
    fn from(status: ExitStatus) -> Self {
        Self::from(status.code())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn every_status_has_a_code_of_its_own() {
        let codes: HashSet<u8> = ExitStatus::ALL.into_iter().map(ExitStatus::code).collect();
        assert_eq!(codes.len(), ExitStatus::ALL.len());
        for status in ExitStatus::ALL {
            // A new variant that is missing from `ALL` breaks this match first.
            match status {
                ExitStatus::Success
                | ExitStatus::Refused
                | ExitStatus::Usage
                | ExitStatus::Unfinished
                | ExitStatus::InputOutput
                | ExitStatus::CheckFailed => {}
            }
        }
        assert_eq!(ExitStatus::Success.code(), 0);
        assert_eq!(ExitStatus::Usage.code(), 2, "the code clap uses for a wrong command line");
    }

    #[test]
    fn the_help_lists_every_status_with_its_code() {
        let help = ExitStatus::help();
        let lines: Vec<&str> = help.lines().collect();
        assert_eq!(lines[0], "Exit status:");
        assert_eq!(lines.len(), ExitStatus::ALL.len() + 1);
        assert_eq!(lines[1], "  0  success");
        assert_eq!(lines[4], "  3  a reduction stopped before it finished");
        assert!(lines[6].ends_with(", or a program whose two runs disagree"), "{}", lines[6]);
        assert!(lines.iter().all(|line| line.chars().count() <= 100), "{help}");
        assert!(!help.ends_with('\n'));
    }
}
