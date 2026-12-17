//! Why a command failed, and the status the process exits with: the
//! meanings and the numbers of the `lambda` command's statuses. A command
//! line clap refuses exits with 2, its usage status, by clap's own rule.

use lambda_film::output::OutputError;
use lambda_film::source::{RunStage, SourceError};
use lambda_film::{FilmError, StoryboardError};

/// What kind of failure a command met.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Status {
    /// The input was refused: a malformed storyboard, a run it does not
    /// name, a size it cannot be drawn at, or a reduction that cannot go
    /// on.
    Refused,
    /// A file could not be read or written: a storyboard, a model's file,
    /// a still, or the video ffmpeg writes.
    File,
}

impl Status {
    /// The number the process exits with.
    pub const fn code(self) -> u8 {
        match self {
            Self::Refused => 1,
            Self::File => 4,
        }
    }
}

/// The table of statuses that the help of the command ends with.
pub const HELP: &str = "Exit status:\n  \
    0  success\n  \
    1  the input was refused: a malformed storyboard, or a reduction that cannot go on\n  \
    2  the command line was wrong\n  \
    4  a file could not be read or written: a storyboard, a model's file, a still or the video";

/// A command's failure: its kind and what to tell the user.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Failure {
    /// The kind, which the exit status says.
    pub status: Status,
    /// The message.
    pub message: String,
}

impl Failure {
    /// A refusal of the input.
    pub fn refused(message: impl Into<String>) -> Self {
        Self { status: Status::Refused, message: message.into() }
    }

    /// A file that could not be read or written.
    pub fn file(message: impl Into<String>) -> Self {
        Self { status: Status::File, message: message.into() }
    }

    /// The storyboard `text` of the file `path` refused, as `error` says,
    /// with the line it is on and the place marked.
    pub fn storyboard(path: &str, text: &str, error: &StoryboardError) -> Self {
        Self::refused(format!("{path}:{}", error.render(text)))
    }
}

/// The note a missing file of a run's is given: where else its directory
/// of models could be named.
const MODELS_NOTE: &str = "(the directory of models: --models DIRECTORY, or $LAMBDA_MODELS, or \
                           models; docs/models.md says where the files come from)";

impl From<SourceError> for Failure {
    fn from(error: SourceError) -> Self {
        match error {
            SourceError::MissingFile { .. } => Self::file(format!("{error}\n{MODELS_NOTE}")),
            SourceError::Run { stage: RunStage::Read, .. } => Self::file(error.to_string()),
            SourceError::Syntax { .. }
            | SourceError::TooManySteps { .. }
            | SourceError::TooManyBetaSteps { .. }
            | SourceError::Step(_)
            | SourceError::Run {
                stage: RunStage::Hold | RunStage::Run | RunStage::Unpack | RunStage::Page,
                ..
            }
            | SourceError::NoText
            | SourceError::NoApplication { .. } => Self::refused(error.to_string()),
        }
    }
}

impl From<FilmError> for Failure {
    fn from(error: FilmError) -> Self {
        match error {
            FilmError::Source { layer, error } => {
                let failure = Self::from(error);
                Self { message: format!("layer {layer}: {}", failure.message), ..failure }
            }
            FilmError::Schedule { .. } | FilmError::Frame { .. } | FilmError::Motion { .. } => {
                Self::refused(error.to_string())
            }
        }
    }
}

impl From<OutputError> for Failure {
    fn from(error: OutputError) -> Self {
        Self::file(error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use lambda_cli::ExitStatus;

    use super::{HELP, Status};

    #[test]
    fn the_statuses_are_the_lambda_commands() {
        assert_eq!(Status::Refused.code(), ExitStatus::Refused.code());
        assert_eq!(Status::File.code(), ExitStatus::InputOutput.code());
        let listed: Vec<&str> =
            HELP.lines().skip(1).filter_map(|line| line.split_whitespace().next()).collect();
        let lambda =
            [ExitStatus::Success, ExitStatus::Refused, ExitStatus::Usage, ExitStatus::InputOutput];
        let codes: Vec<String> = lambda.iter().map(|status| status.code().to_string()).collect();
        assert_eq!(listed, codes);
    }
}
