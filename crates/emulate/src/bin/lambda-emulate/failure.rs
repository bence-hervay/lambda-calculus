//! Why a command failed, and the status the process exits with: the
//! meanings and the numbers of the `lambda` command's statuses. A command
//! line clap refuses exits with 2, its usage status, by clap's own rule.

/// What kind of failure a command met.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Status {
    /// The input was refused: a malformed file, a value out of range, or a
    /// model the command does not take.
    Refused,
    /// A file could not be read or written.
    File,
    /// What the command checks does not hold: a pass that disagrees with
    /// the one it is held against, or a term that does not reach what the
    /// run recorded.
    CheckFailed,
}

impl Status {
    /// The number the process exits with.
    pub const fn code(self) -> u8 {
        match self {
            Self::Refused => 1,
            Self::File => 4,
            Self::CheckFailed => 5,
        }
    }
}

/// A command's failure: its kind and what to tell the user.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Failure {
    /// The kind, which the exit status says.
    pub status: Status,
    /// The message.
    pub message: String,
}

impl Failure {
    /// A file that could not be read or written.
    pub fn file(message: impl Into<String>) -> Self {
        Self { status: Status::File, message: message.into() }
    }

    /// A check that does not hold.
    pub fn check(message: impl Into<String>) -> Self {
        Self { status: Status::CheckFailed, message: message.into() }
    }

    /// The same failure, its message preceded by where it happened.
    #[must_use]
    pub fn at(self, place: &str) -> Self {
        Self { status: self.status, message: format!("{place}: {}", self.message) }
    }
}

impl std::fmt::Display for Failure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl From<String> for Failure {
    fn from(message: String) -> Self {
        Self { status: Status::Refused, message }
    }
}

impl From<&str> for Failure {
    fn from(message: &str) -> Self {
        Self::from(message.to_owned())
    }
}

/// A refusal, its message written as `format!` writes it.
macro_rules! refused {
    ($($argument:tt)*) => {
        $crate::failure::Failure::from(format!($($argument)*))
    };
}

/// A file that could not be read or written, its message written as
/// `format!` writes it.
macro_rules! file_failed {
    ($($argument:tt)*) => {
        $crate::failure::Failure::file(format!($($argument)*))
    };
}

/// A check that does not hold, its message written as `format!` writes
/// it.
macro_rules! check_failed {
    ($($argument:tt)*) => {
        $crate::failure::Failure::check(format!($($argument)*))
    };
}

pub(crate) use {check_failed, file_failed, refused};

#[cfg(test)]
mod tests {
    use lambda_cli::ExitStatus;

    use super::Status;

    #[test]
    fn the_statuses_are_the_lambda_command_s() {
        assert_eq!(Status::Refused.code(), ExitStatus::Refused.code());
        assert_eq!(Status::File.code(), ExitStatus::InputOutput.code());
        assert_eq!(Status::CheckFailed.code(), ExitStatus::CheckFailed.code());
    }
}
