//! The cases of a reference, as `scripts/reference/reference_logits.py`
//! writes them: a directory `case-NN` for every prompt, holding
//! `prompt.txt`, the prompt's text; `ids.txt`, a line of the prompt's ids
//! and a line of the ids generated after it; and files of rows of scores,
//! every number little-endian, in binary32 (`.f32`) or binary64 (`.f64`).
//! The files are untrusted: every count is checked before anything is
//! allocated for it.

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

use crate::model::TokenId;

/// The width of the numbers of a file of rows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Precision {
    /// binary32, four bytes a number.
    Single,
    /// binary64, eight bytes a number.
    Double,
}

impl Precision {
    /// The bytes of one number.
    #[must_use]
    pub const fn bytes(self) -> usize {
        match self {
            Self::Single => 4,
            Self::Double => 8,
        }
    }
}

/// The rows a file of scores is expected to hold.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RowsShape {
    /// How many rows.
    pub rows: usize,
    /// How many numbers a row.
    pub columns: usize,
    /// The width of every number.
    pub precision: Precision,
}

/// The ids of a case's `ids.txt`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CaseIds {
    /// The prompt's ids, never none.
    pub prompt: Vec<TokenId>,
    /// The ids the reference generated after the prompt, maybe none.
    pub generated: Vec<TokenId>,
}

/// What is wrong with a file of a case.
#[derive(Debug)]
pub enum CaseProblem {
    /// The file or directory could not be read.
    Unreadable(io::Error),
    /// The text is not UTF-8.
    NotUtf8,
    /// A word of `ids.txt` is no id.
    NotAnId {
        /// The line, counted from 1.
        line: usize,
        /// The word.
        word: String,
    },
    /// `ids.txt` has no prompt.
    NoPrompt,
    /// The file holds another number of bytes than its rows take.
    WrongLength {
        /// The bytes it holds.
        bytes: usize,
        /// The rows expected.
        shape: RowsShape,
    },
    /// The rows expected take more bytes than can be counted.
    TooLarge {
        /// The rows expected.
        shape: RowsShape,
    },
}

impl fmt::Display for CaseProblem {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unreadable(error) => write!(formatter, "{error}"),
            Self::NotUtf8 => formatter.write_str("not UTF-8"),
            Self::NotAnId { line, word } => write!(formatter, "line {line}: `{word}` is no id"),
            Self::NoPrompt => formatter.write_str("no prompt on its first line"),
            Self::WrongLength { bytes, shape } => write!(
                formatter,
                "{bytes} bytes, not {} rows of {} numbers of {} bytes",
                shape.rows,
                shape.columns,
                shape.precision.bytes()
            ),
            Self::TooLarge { shape } => write!(
                formatter,
                "{} rows of {} numbers of {} bytes are more bytes than can be counted",
                shape.rows,
                shape.columns,
                shape.precision.bytes()
            ),
        }
    }
}

/// A file of a reference's case that could not be read, and why.
#[derive(Debug)]
pub struct ReferenceCaseError {
    /// The file, or the directory of the cases.
    pub path: PathBuf,
    /// What is wrong with it.
    pub problem: CaseProblem,
}

impl ReferenceCaseError {
    /// Whether the file could not be read at all, rather than read and
    /// found malformed.
    #[must_use]
    pub const fn is_unreadable(&self) -> bool {
        matches!(self.problem, CaseProblem::Unreadable(_))
    }
}

impl fmt::Display for ReferenceCaseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.path.display(), self.problem)
    }
}

impl std::error::Error for ReferenceCaseError {}

/// One case of a reference: its directory, named for the case.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ReferenceCase {
    directory: PathBuf,
}

impl ReferenceCase {
    /// The case whose files are in `directory`.
    pub fn new(directory: impl Into<PathBuf>) -> Self {
        Self { directory: directory.into() }
    }

    /// The case's directory.
    #[must_use]
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// The case's name, its directory's.
    #[must_use]
    pub fn name(&self) -> String {
        self.directory.file_name().map_or_else(String::new, |name| name.to_string_lossy().into())
    }

    /// Whether the case has the file `name`.
    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        self.directory.join(name).exists()
    }

    /// The ids of `ids.txt`.
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be read or [`parse_case_ids`] refuses it.
    pub fn ids(&self) -> Result<CaseIds, ReferenceCaseError> {
        self.read("ids.txt", |bytes| parse_case_ids(&bytes))
    }

    /// The text of `prompt.txt`, without the line's end the file closes
    /// with.
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be read or is not UTF-8.
    pub fn prompt(&self) -> Result<String, ReferenceCaseError> {
        self.read("prompt.txt", |bytes| {
            let mut text = String::from_utf8(bytes).map_err(|_| CaseProblem::NotUtf8)?;
            if text.ends_with('\n') {
                text.pop();
            }
            Ok(text)
        })
    }

    /// The rows of scores of the file `name`.
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be read or [`parse_rows`] refuses it.
    pub fn rows(&self, name: &str, shape: RowsShape) -> Result<Vec<Vec<f64>>, ReferenceCaseError> {
        self.read(name, |bytes| parse_rows(&bytes, shape))
    }

    fn read<T>(
        &self,
        name: &str,
        parse: impl FnOnce(Vec<u8>) -> Result<T, CaseProblem>,
    ) -> Result<T, ReferenceCaseError> {
        let path = self.directory.join(name);
        let parsed = std::fs::read(&path).map_err(CaseProblem::Unreadable).and_then(parse);
        parsed.map_err(|problem| ReferenceCaseError { path, problem })
    }
}

/// The cases of the reference in `reference`, its `case-*` directories,
/// by name; only those named in `chosen`, if it is given.
///
/// # Errors
///
/// Fails if the directory cannot be read.
pub fn reference_cases(
    reference: &Path,
    chosen: Option<&[String]>,
) -> Result<Vec<ReferenceCase>, ReferenceCaseError> {
    let unreadable = |error| ReferenceCaseError {
        path: reference.into(),
        problem: CaseProblem::Unreadable(error),
    };
    let mut names = Vec::new();
    for entry in std::fs::read_dir(reference).map_err(unreadable)? {
        let Ok(name) = entry.map_err(unreadable)?.file_name().into_string() else { continue };
        if name.starts_with("case-") && chosen.is_none_or(|chosen| chosen.contains(&name)) {
            names.push(name);
        }
    }
    names.sort();
    Ok(names.into_iter().map(|name| ReferenceCase::new(reference.join(name))).collect())
}

/// The ids of the text of an `ids.txt`: numbers between commas or white
/// space, the prompt's on the first line and the generated ones on the
/// second, if there is one.
///
/// # Errors
///
/// Refuses text that is not UTF-8, a word that is no id, and a first line
/// with none.
pub fn parse_case_ids(bytes: &[u8]) -> Result<CaseIds, CaseProblem> {
    let text = std::str::from_utf8(bytes).map_err(|_| CaseProblem::NotUtf8)?;
    let mut lines = text.lines();
    let mut line = |number: usize| {
        lines
            .next()
            .unwrap_or_default()
            .split(|character: char| character == ',' || character.is_whitespace())
            .filter(|word| !word.is_empty())
            .map(|word| {
                word.parse()
                    .map(TokenId::new)
                    .map_err(|_| CaseProblem::NotAnId { line: number, word: word.to_owned() })
            })
            .collect::<Result<Vec<_>, _>>()
    };
    let prompt = line(1)?;
    let generated = line(2)?;
    if prompt.is_empty() {
        return Err(CaseProblem::NoPrompt);
    }
    Ok(CaseIds { prompt, generated })
}

/// The rows of `shape` in `bytes`.
///
/// # Errors
///
/// Refuses rows whose bytes cannot be counted, and bytes of another
/// length than the rows take.
pub fn parse_rows(bytes: &[u8], shape: RowsShape) -> Result<Vec<Vec<f64>>, CaseProblem> {
    let width = shape.precision.bytes();
    let row_bytes = shape.columns.checked_mul(width);
    let expected = row_bytes.and_then(|row| row.checked_mul(shape.rows));
    let Some(expected) = expected else { return Err(CaseProblem::TooLarge { shape }) };
    if bytes.len() != expected {
        return Err(CaseProblem::WrongLength { bytes: bytes.len(), shape });
    }
    if shape.columns == 0 {
        return Ok(vec![Vec::new(); shape.rows]);
    }
    let number = |chunk: &[u8]| match shape.precision {
        Precision::Single => {
            f64::from(f32::from_le_bytes(chunk.try_into().expect("four bytes a number")))
        }
        Precision::Double => f64::from_le_bytes(chunk.try_into().expect("eight bytes a number")),
    };
    Ok(bytes
        .chunks_exact(shape.columns * width)
        .map(|row| row.chunks_exact(width).map(number).collect())
        .collect())
}
