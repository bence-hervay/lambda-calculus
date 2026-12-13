//! Everything the command can fail with, and how a failure is told.
//!
//! One [`Error`] serves the whole crate. The errors of the lower crates
//! convert into it, so the commands use `?` throughout, and it knows two
//! things about each failure: the [`ExitStatus`] the process ends with, and
//! the message a person reads. The message says what was asked for and what
//! stood in the way; where the failure is in the text of a term it shows
//! the line and marks the place:
//!
//! ```text
//! error: <argument>:1:7: unbound variable `y`
//! λx. x y
//!       ^
//! ```

use std::fmt;
use std::io;

use lambda_diagram::{BitmapError, ExportError, FrameError, LayoutError};
use lambda_library::cost::CostError;
use lambda_syntax::blc::{DecodeError, EncodingTooLong, InvalidBitCharacter};
use lambda_syntax::{SyntaxError, TextTooLong};
use std::path::PathBuf;

use crate::command::program::ProgramError;
use crate::command::run::RunError;
use crate::command::tokens::TokensError;
use crate::status::ExitStatus;

/// A failure of the command.
#[derive(Debug)]
pub enum Error {
    /// The options do not fit together, in a way that only shows once
    /// their values are known.
    Usage(String),
    /// The text of a term could not be read from where it was said to be.
    Read {
        /// Where the text was to come from: a path, or standard input.
        origin: String,
        /// What went wrong.
        error: io::Error,
    },
    /// A file or directory could not be created or written.
    Write {
        /// The path.
        target: String,
        /// What went wrong.
        error: io::Error,
    },
    /// Writing the output failed part of the way.
    Output(io::Error),
    /// A term in a text format was given as bytes that are not UTF-8.
    NotText {
        /// Where the bytes came from.
        origin: String,
        /// The offset of the first byte that is not text.
        offset: usize,
    },
    /// A term was refused where it was read, and the text it was read from
    /// is at hand to show the place.
    Source(Box<InSource>),
    /// A term was refused by lambda-syntax: it does not parse or decode, or
    /// its text or encoding is longer than a limit.
    Syntax(lambda_syntax::Error),
    /// A term, or one on the way to its normal form, does not fit the
    /// engine that was reducing it.
    Reduce(lambda_reduce::Error),
    /// A term has no diagram within the limits, or the picture could not
    /// be written.
    Diagram(lambda_diagram::Error),
    /// One picture of a sequence failed. The frames before it were
    /// written and are kept.
    Frame {
        /// The number of the frame, counted from zero, which is also the
        /// number of frames written before it.
        frame: usize,
        /// The directory the frames are written into.
        directory: PathBuf,
        /// What went wrong with it.
        error: Box<Self>,
    },
    /// The term is outside what the specification is run on.
    SpecificationRefused {
        /// What the term has too many of: `nodes`, `free variables`.
        what: &'static str,
        /// How many it has.
        actual: u64,
        /// The most the specification is run on.
        limit: u64,
    },
    /// The specification could not be started.
    SpecificationUnavailable(io::Error),
    /// No component of the standard library has this name.
    UnknownComponent(String),
    /// No suite of the corpus has this name.
    UnknownSuite {
        /// The name that was given.
        given: String,
        /// The names of the suites there are.
        known: Vec<&'static str>,
    },
    /// The cost table of the library could not be measured.
    Cost(CostError),
    /// A suite of the corpus, which is built into the command, does not
    /// read, or one of its cases does not decode into terms.
    Corpus(lambda_corpus::Error),
    /// A program, a value given to it, or one of its runs.
    Program(ProgramError),
    /// A vocabulary, an input to encode or decode, or one of their runs.
    Tokens(TokensError),
    /// The bytes a program writes.
    Run(RunError),
}

/// A refusal by lambda-syntax together with the text it is about.
#[derive(Debug)]
pub struct InSource {
    /// Where the text came from: `<argument>`, `<standard input>` or a path.
    pub origin: String,
    /// The text, if the term was given as text.
    pub text: Option<String>,
    /// What is wrong with it.
    pub error: lambda_syntax::Error,
}

impl Error {
    /// A usage error with the given message.
    #[must_use]
    pub fn usage(message: impl Into<String>) -> Self {
        Self::Usage(message.into())
    }

    /// The status the process ends with after this failure.
    #[must_use]
    pub fn status(&self) -> ExitStatus {
        match self {
            Self::Usage(_) => ExitStatus::Usage,
            Self::Read { .. }
            | Self::Write { .. }
            | Self::Output(_)
            | Self::SpecificationUnavailable(_) => ExitStatus::InputOutput,
            Self::NotText { .. }
            | Self::Source(_)
            | Self::Syntax(_)
            | Self::Reduce(_)
            | Self::SpecificationRefused { .. }
            | Self::UnknownComponent(_)
            | Self::UnknownSuite { .. } => ExitStatus::Refused,
            Self::Diagram(error) => match error {
                lambda_diagram::Error::Export(ExportError::Io(_)) => ExitStatus::InputOutput,
                lambda_diagram::Error::Layout(_)
                | lambda_diagram::Error::Bitmap(_)
                | lambda_diagram::Error::Frame(_)
                | lambda_diagram::Error::Export(
                    ExportError::EmptyImage { .. }
                    | ExportError::TooLargeForFormat { .. }
                    | ExportError::DoesNotFit { .. },
                ) => ExitStatus::Refused,
            },
            Self::Frame { error, .. } => error.status(),
            Self::Cost(_) | Self::Corpus(_) => ExitStatus::CheckFailed,
            Self::Program(error) => error.status(),
            Self::Tokens(error) => error.status(),
            Self::Run(error) => error.status(),
        }
    }

    /// Whether the failure is that whoever reads the output has stopped
    /// reading, as `head` does. That is no news to them: nothing is said.
    #[must_use]
    pub fn is_closed_pipe(&self) -> bool {
        match self {
            Self::Output(error) => error.kind() == io::ErrorKind::BrokenPipe,
            Self::Diagram(lambda_diagram::Error::Export(ExportError::Io(error))) => {
                error.kind() == io::ErrorKind::BrokenPipe
            }
            Self::Frame { error, .. } => error.is_closed_pipe(),
            _ => false,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Usage(message) => formatter.write_str(message),
            Self::Read { origin, error } => write!(formatter, "cannot read {origin}: {error}"),
            Self::Write { target, error } => write!(formatter, "cannot write {target}: {error}"),
            Self::Output(error) => write!(formatter, "cannot write the output: {error}"),
            Self::NotText { origin, offset } => {
                write!(formatter, "{origin}: the term is not UTF-8 text at byte {offset}")
            }
            Self::Source(refusal) => refusal.fmt(formatter),
            Self::Syntax(error) => write_syntax(formatter, error),
            Self::Reduce(error) => error.fmt(formatter),
            Self::Diagram(error) => write_diagram(formatter, error),
            Self::Frame { frame, directory, error } => {
                write!(formatter, "frame {frame}: {error}; ")?;
                let directory = directory.display();
                match frame {
                    0 => formatter.write_str("no frame was written"),
                    1 => write!(
                        formatter,
                        "the frame before it was written to {directory} and is kept"
                    ),
                    written => write!(
                        formatter,
                        "the {written} frames before it were written to {directory} and are kept"
                    ),
                }
            }
            Self::SpecificationRefused { what, actual, limit } => write!(
                formatter,
                "the term has {actual} {what}, and the specification is run on at most {limit}; \
                 the other engines have no such bound"
            ),
            Self::SpecificationUnavailable(error) => {
                write!(formatter, "cannot start the specification: {error}")
            }
            Self::UnknownComponent(name) => write!(
                formatter,
                "the standard library has no component `{name}`; `lambda library list` shows them"
            ),
            Self::UnknownSuite { given, known } => {
                write!(formatter, "the corpus has no suite `{given}`: expected ")?;
                write_alternatives(formatter, known)
            }
            Self::Cost(error) => write!(formatter, "the cost table could not be measured: {error}"),
            Self::Corpus(error) => write!(formatter, "the corpus is damaged: {error}"),
            Self::Program(error) => error.fmt(formatter),
            Self::Tokens(error) => error.fmt(formatter),
            Self::Run(error) => error.fmt(formatter),
        }
    }
}

impl fmt::Display for InSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { origin, text, error } = self;
        write!(formatter, "{origin}:")?;
        match (error, text) {
            // The location, the message and the line, as the parser shows them.
            (lambda_syntax::Error::Syntax(error), Some(text)) => {
                formatter.write_str(&error.render(text))
            }
            (lambda_syntax::Error::InvalidBitCharacter(error), Some(text)) => {
                formatter.write_str(&error.render(text))
            }
            // The decoder counts in bits; the place is shown where the bit
            // is written.
            (lambda_syntax::Error::Decode(error), Some(text)) => {
                formatter.write_str(&error.render(text))
            }
            (error, _) => {
                formatter.write_str(" ")?;
                write_syntax(formatter, error)
            }
        }
    }
}

/// Writes an error of lambda-syntax, naming the option that moves a limit.
fn write_syntax(formatter: &mut fmt::Formatter<'_>, error: &lambda_syntax::Error) -> fmt::Result {
    match error {
        lambda_syntax::Error::TextTooLong(error) => {
            write!(formatter, "{error}; --text-limit sets the limit")
        }
        lambda_syntax::Error::EncodingTooLong(error) => {
            write!(formatter, "{error}; --bit-limit sets the limit")
        }
        other => fmt::Display::fmt(other, formatter),
    }
}

/// Writes an error of lambda-diagram, in its own words: a limit comes
/// with the option that moves it, and a failure to write says what was
/// being written.
fn write_diagram(formatter: &mut fmt::Formatter<'_>, error: &lambda_diagram::Error) -> fmt::Result {
    match error {
        lambda_diagram::Error::Layout(error @ LayoutError::TooManySegments { .. }) => {
            write!(formatter, "{error}; --segment-limit sets the limit")
        }
        lambda_diagram::Error::Bitmap(error @ BitmapError::TooManyPixels { .. }) => {
            write!(formatter, "{error}; --pixel-limit sets the limit")
        }
        lambda_diagram::Error::Frame(error @ FrameError::TooManyPixels { .. }) => {
            write!(formatter, "{error}; --pixel-limit sets the limit")
        }
        lambda_diagram::Error::Export(ExportError::Io(error)) => {
            write!(formatter, "cannot write the picture: {error}")
        }
        other => fmt::Display::fmt(other, formatter),
    }
}

/// Writes `a, b or c`.
fn write_alternatives(formatter: &mut fmt::Formatter<'_>, names: &[&str]) -> fmt::Result {
    for (position, name) in names.iter().enumerate() {
        let separator = match position {
            0 => "",
            last if last + 1 == names.len() => " or ",
            _ => ", ",
        };
        write!(formatter, "{separator}{name}")?;
    }
    Ok(())
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Read { error, .. }
            | Self::Write { error, .. }
            | Self::Output(error)
            | Self::SpecificationUnavailable(error) => Some(error),
            Self::Frame { error, .. } => Some(error),
            _ => None,
        }
    }
}

/// An input/output error that carries no name is one of the output: files
/// are opened, and their failures named, in one place.
impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Self::Output(error)
    }
}

impl From<lambda_syntax::Error> for Error {
    fn from(error: lambda_syntax::Error) -> Self {
        Self::Syntax(error)
    }
}

impl From<SyntaxError> for Error {
    fn from(error: SyntaxError) -> Self {
        Self::Syntax(error.into())
    }
}

impl From<InvalidBitCharacter> for Error {
    fn from(error: InvalidBitCharacter) -> Self {
        Self::Syntax(error.into())
    }
}

impl From<DecodeError> for Error {
    fn from(error: DecodeError) -> Self {
        Self::Syntax(error.into())
    }
}

impl From<TextTooLong> for Error {
    fn from(error: TextTooLong) -> Self {
        Self::Syntax(error.into())
    }
}

impl From<EncodingTooLong> for Error {
    fn from(error: EncodingTooLong) -> Self {
        Self::Syntax(error.into())
    }
}

impl From<lambda_reduce::Error> for Error {
    fn from(error: lambda_reduce::Error) -> Self {
        Self::Reduce(error)
    }
}

impl From<lambda_reduce::StepError> for Error {
    fn from(error: lambda_reduce::StepError) -> Self {
        Self::Reduce(error.into())
    }
}

impl From<lambda_reduce::MachineError> for Error {
    fn from(error: lambda_reduce::MachineError) -> Self {
        Self::Reduce(error.into())
    }
}

impl From<lambda_diagram::Error> for Error {
    fn from(error: lambda_diagram::Error) -> Self {
        Self::Diagram(error)
    }
}

impl From<LayoutError> for Error {
    fn from(error: LayoutError) -> Self {
        Self::Diagram(error.into())
    }
}

impl From<BitmapError> for Error {
    fn from(error: BitmapError) -> Self {
        Self::Diagram(error.into())
    }
}

impl From<ExportError> for Error {
    fn from(error: ExportError) -> Self {
        Self::Diagram(error.into())
    }
}

impl From<CostError> for Error {
    fn from(error: CostError) -> Self {
        Self::Cost(error)
    }
}

impl From<lambda_corpus::Error> for Error {
    fn from(error: lambda_corpus::Error) -> Self {
        Self::Corpus(error)
    }
}

impl From<lambda_corpus::SuiteError> for Error {
    fn from(error: lambda_corpus::SuiteError) -> Self {
        Self::Corpus(error.into())
    }
}

impl From<lambda_corpus::CaseError> for Error {
    fn from(error: lambda_corpus::CaseError) -> Self {
        Self::Corpus(error.into())
    }
}

impl From<ProgramError> for Error {
    fn from(error: ProgramError) -> Self {
        Self::Program(error)
    }
}

impl From<TokensError> for Error {
    fn from(error: TokensError) -> Self {
        Self::Tokens(error)
    }
}

impl From<RunError> for Error {
    fn from(error: RunError) -> Self {
        Self::Run(error)
    }
}

#[cfg(test)]
mod tests {
    use lambda_corpus::external::pairs::{PairsError, PairsErrorKind};
    use lambda_corpus::{Suite, SuiteError, SuiteErrorKind};
    use lambda_diagram::{Dimensions, Extent, Height, PixelLimit, SegmentLimit, Style, Width};
    use lambda_syntax::blc::{BitLimit, Bits};
    use lambda_syntax::{LineNumber, TextLength, TextLimit, named};
    use lambda_term::{Index, TermStore};

    use super::*;

    #[test]
    fn a_syntax_error_is_shown_in_its_line() {
        let text = "λx. x y";
        let error = named::parse(text, &mut TermStore::new()).unwrap_err();
        let refusal = Error::Source(Box::new(InSource {
            origin: "<argument>".to_owned(),
            text: Some(text.to_owned()),
            error: error.clone().into(),
        }));
        assert_eq!(refusal.to_string(), "<argument>:1:7: unbound variable `y`\nλx. x y\n      ^");
        assert_eq!(refusal.status(), ExitStatus::Refused);
        // Without the text there is only the position in bytes.
        assert_eq!(Error::from(error).to_string(), "unbound variable `y` at bytes 7..8");
    }

    #[test]
    fn a_character_that_is_no_bit_is_shown_in_its_line() {
        let text = "0010\n01x0";
        let error = Bits::from_text(text).unwrap_err();
        let refusal = Error::Source(Box::new(InSource {
            origin: "bits.txt".to_owned(),
            text: Some(text.to_owned()),
            error: error.into(),
        }));
        assert_eq!(refusal.to_string(), "bits.txt:2:3: expected `0` or `1`, found 'x'\n01x0\n  ^");
    }

    #[test]
    fn a_limit_error_names_the_option_that_moves_the_limit() {
        let text = TextTooLong { length: TextLength::Exactly(9), limit: TextLimit::bytes(8) };
        assert_eq!(
            Error::from(text).to_string(),
            "the text of the term is 9 bytes long, more than the limit of 8; \
             --text-limit sets the limit"
        );
        let encoding = EncodingTooLong { length: 9, limit: BitLimit::bits(8) };
        assert!(Error::from(encoding).to_string().ends_with("; --bit-limit sets the limit"));
        assert_eq!(Error::from(encoding).status(), ExitStatus::Refused);

        let dimensions = Dimensions::new(Width::new(11), Height::new(9));
        let pixels = BitmapError::TooManyPixels { dimensions, limit: PixelLimit::pixels(98) };
        assert_eq!(
            Error::from(pixels).to_string(),
            "a bitmap of 11 × 9 pixels, 99 in all, was asked for, more than the limit of 98; \
             --pixel-limit sets the limit"
        );
        let frame = FrameError::TooManyPixels { frame: dimensions, limit: PixelLimit::pixels(98) };
        assert_eq!(
            Error::from(lambda_diagram::Error::from(frame)).to_string(),
            "a frame of 11 × 9 pixels, 99 in all, was asked for, more than the limit of 98; \
             --pixel-limit sets the limit"
        );
    }

    #[test]
    fn a_layout_error_is_told_in_the_words_of_lambda_diagram() {
        let term = TermStore::new().var(Index::ZERO);
        let extent = Extent { width: 11, height: 9, segments: 10 };
        let segments =
            LayoutError::TooManySegments { term, extent, limit: SegmentLimit::segments(9) };
        assert_eq!(
            Error::from(segments).to_string(),
            format!("{segments}; --segment-limit sets the limit")
        );
        assert_eq!(
            Error::from(segments).to_string(),
            "the diagram consists of 10 segments, more than the limit of 9; \
             --segment-limit sets the limit"
        );
        let saturated = Extent { width: u64::MAX, height: 9, segments: u64::MAX };
        let large = LayoutError::TooLarge { term, extent: saturated, style: Style::Standard };
        assert_eq!(Error::from(large).to_string(), large.to_string());
        assert_eq!(
            Error::from(large).to_string(),
            "the diagram is at least 18446744073709551615 pixels wide and 9 pixels high; \
             the largest diagram of the standard style is 4294967295 pixels wide and \
             4294967295 pixels high"
        );
        assert_eq!(Error::from(large).status(), ExitStatus::Refused);
        // No message names a handle of the store.
        for error in [Error::from(segments), Error::from(large)] {
            assert!(!error.to_string().contains('#'), "{error}");
        }
    }

    #[test]
    fn a_picture_that_does_not_fit_its_canvas_is_a_refusal() {
        let picture = Dimensions::new(Width::new(11), Height::new(9));
        let canvas = Dimensions::new(Width::new(11), Height::new(7));
        let refusal = ExportError::DoesNotFit { picture: picture.into(), canvas: canvas.into() };
        let error = Error::from(refusal);
        assert_eq!(error.status(), ExitStatus::Refused);
        assert_eq!(
            error.to_string(),
            "a picture of 11 × 9 pixels does not fit a canvas of 11 × 7 pixels"
        );
    }

    #[test]
    fn a_failure_to_read_or_write_gives_the_failure_of_the_stream_as_its_source() {
        use std::error::Error as _;
        let gone = || io::Error::new(io::ErrorKind::NotFound, "gone");
        let failures = [
            Error::Read { origin: "terms.txt".to_owned(), error: gone() },
            Error::Write { target: "term.txt".to_owned(), error: gone() },
            Error::Output(gone()),
            Error::SpecificationUnavailable(gone()),
        ];
        for failure in failures {
            let source = failure.source().map(ToString::to_string);
            assert_eq!(source.as_deref(), Some("gone"), "{failure}");
            // A frame that failed gives the failure of that frame.
            let frame =
                Error::Frame { frame: 3, directory: "frames".into(), error: Box::new(failure) };
            assert!(frame.source().is_some_and(|source| source.source().is_some()));
        }
        assert!(Error::usage("no").source().is_none());
    }

    #[test]
    fn input_and_output_failures_have_a_status_of_their_own() {
        let missing = || io::Error::from(io::ErrorKind::NotFound);
        let read = Error::Read { origin: "terms.txt".to_owned(), error: missing() };
        assert!(read.to_string().starts_with("cannot read terms.txt: "));
        assert_eq!(read.status(), ExitStatus::InputOutput);
        let write = Error::Write { target: "out/term.txt".to_owned(), error: missing() };
        assert!(write.to_string().starts_with("cannot write out/term.txt: "));
        assert_eq!(write.status(), ExitStatus::InputOutput);
        assert_eq!(Error::from(missing()).status(), ExitStatus::InputOutput);
        let export = Error::from(lambda_diagram::Error::from(missing()));
        assert_eq!(export.status(), ExitStatus::InputOutput);
        assert!(export.to_string().starts_with("cannot write the picture: "));
    }

    #[test]
    fn a_closed_pipe_is_recognised_wherever_it_surfaces() {
        let closed = || io::Error::from(io::ErrorKind::BrokenPipe);
        assert!(Error::from(closed()).is_closed_pipe());
        assert!(Error::from(lambda_diagram::Error::from(closed())).is_closed_pipe());
        let frame = Error::Frame {
            frame: 3,
            directory: PathBuf::from("frames"),
            error: Box::new(Error::from(closed())),
        };
        assert!(frame.is_closed_pipe());
        assert!(!Error::from(io::Error::from(io::ErrorKind::StorageFull)).is_closed_pipe());
        assert!(!Error::usage("no").is_closed_pipe());
    }

    #[test]
    fn the_remaining_failures_say_what_was_expected() {
        let suite = Error::UnknownSuite {
            given: "numbers".to_owned(),
            known: vec!["combinators", "booleans", "numerals"],
        };
        assert_eq!(
            suite.to_string(),
            "the corpus has no suite `numbers`: expected combinators, booleans or numerals"
        );
        assert_eq!(suite.status(), ExitStatus::Refused);
        let component = Error::UnknownComponent("church_ad".to_owned());
        assert_eq!(
            component.to_string(),
            "the standard library has no component `church_ad`; `lambda library list` shows them"
        );
        assert_eq!(Error::usage("no").status(), ExitStatus::Usage);
    }

    #[test]
    fn a_damaged_suite_is_named_whatever_its_format() {
        let suite = *Suite::named("strong-reduction-tests").unwrap();
        let line = PairsError { line: LineNumber::new(2), kind: PairsErrorKind::FieldCount(1) };
        let damaged = Error::from(SuiteError { suite, kind: SuiteErrorKind::Pairs(line) });
        assert_eq!(
            damaged.to_string(),
            "the corpus is damaged: strong-reduction-tests: line 2: expected two fields, \
             a term and its normal form, found 1"
        );
        assert_eq!(damaged.status(), ExitStatus::CheckFailed);
    }

    #[test]
    fn a_frame_that_fails_says_how_many_frames_were_written_before_it_and_where() {
        let failed = |frame| Error::Frame {
            frame,
            directory: PathBuf::from("out/frames"),
            error: Box::new(Error::UnknownComponent("pear".to_owned())),
        };
        let problem = "the standard library has no component `pear`; \
                       `lambda library list` shows them";
        assert_eq!(failed(0).to_string(), format!("frame 0: {problem}; no frame was written"));
        assert_eq!(
            failed(1).to_string(),
            format!(
                "frame 1: {problem}; the frame before it was written to out/frames and is kept"
            )
        );
        assert_eq!(
            failed(3).to_string(),
            format!(
                "frame 3: {problem}; the 3 frames before it were written to out/frames and are kept"
            )
        );
        // The status is that of the failure of the frame.
        assert_eq!(failed(3).status(), ExitStatus::Refused);
    }
}
