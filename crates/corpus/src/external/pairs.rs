//! Suites kept as lines of two terms in binary lambda calculus.
//!
//! ```text
//! <term in BLC> <normal form in BLC>
//! ```
//!
//! Each line is one case: two fields of `0` and `1` characters separated by
//! whitespace, the term first. Lines are read one at a time, so the memory
//! in use is that of the longest line, whatever the size of the suite.
//!
//! Lines are numbered as [`LineNumber`]s, which end at `u32::MAX`: in a
//! suite of more lines than that, every later line carries that number.
//!
//! The reader checks only what it can check without building terms: the
//! number of fields and their characters. Whether the bits are a term is
//! found out when a case is [decoded](crate::Case::decode).

use std::fmt;
use std::io::{self, BufRead, BufReader};
use std::sync::Arc;

use flate2::bufread::GzDecoder;
use lambda_syntax::blc::Bits;
use lambda_syntax::{ColumnNumber, LineNumber};

use crate::case::{BlcCase, Case, Expectation};

/// The two fields of a line.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Field {
    /// The first field: the term to reduce.
    Term,
    /// The second field: its normal form.
    NormalForm,
}

/// A line of a suite that cannot be read, and which line it is.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PairsError {
    /// The line.
    pub line: LineNumber,
    /// What is wrong with it.
    pub kind: PairsErrorKind,
}

/// The ways a line of a suite can be unreadable.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum PairsErrorKind {
    /// The input ended in an error before the line was complete. For a
    /// compressed suite this is how a truncated or corrupt file shows.
    Input {
        /// The kind of failure the input reported.
        kind: io::ErrorKind,
        /// The input's own description of the failure.
        message: String,
    },
    /// The line does not consist of exactly two fields.
    FieldCount(usize),
    /// A field contains a character other than `0` and `1`.
    InvalidBit {
        /// The field the character is in.
        field: Field,
        /// The offending character.
        character: char,
        /// Its column in the line.
        column: ColumnNumber,
    },
}

impl fmt::Display for Field {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Term => "term",
            Self::NormalForm => "normal form",
        })
    }
}

impl fmt::Display for PairsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let line = self.line;
        match &self.kind {
            PairsErrorKind::Input { message, .. } => {
                write!(formatter, "line {line}: the input cannot be read: {message}")
            }
            PairsErrorKind::FieldCount(found) => write!(
                formatter,
                "line {line}: expected two fields, a term and its normal form, found {found}"
            ),
            PairsErrorKind::InvalidBit { field, character, column } => write!(
                formatter,
                "line {line}, column {column}: expected `0` or `1` in the {field}, \
                 found {character:?}"
            ),
        }
    }
}

impl std::error::Error for PairsError {}

/// The cases of a suite, read from `Input` one line at a time.
///
/// A malformed line yields an error and the iteration goes on with the next
/// line; an input that fails yields one error and ends the iteration.
#[derive(Debug)]
pub struct BlcPairs<Input> {
    suite: Arc<str>,
    input: Input,
    /// The line that is being read, or that is read next.
    line: LineNumber,
    /// The text of the current line, reused between lines.
    text: String,
    /// Set once the input has ended or failed.
    finished: bool,
}

impl<Input: BufRead> BlcPairs<Input> {
    /// Reads the suite called `suite` from `input`. Each case is named
    /// `<suite>:<line>`.
    pub fn new(suite: impl Into<Arc<str>>, input: Input) -> Self {
        Self {
            suite: suite.into(),
            input,
            line: LineNumber::FIRST,
            text: String::new(),
            finished: false,
        }
    }

    /// Turns the current line into a case.
    fn case(&self) -> Result<Case, PairsErrorKind> {
        let mut fields = self.text.split_whitespace();
        let (Some(term), Some(normal_form), None) = (fields.next(), fields.next(), fields.next())
        else {
            return Err(PairsErrorKind::FieldCount(self.text.split_whitespace().count()));
        };
        let term = self.bits(Field::Term, term)?;
        let normal_form = self.bits(Field::NormalForm, normal_form)?;
        let case = BlcCase { term, expectation: Expectation::NormalForm(normal_form) };
        let name = format!("{}:{}", self.suite, self.line);
        Ok(Case::blc(Arc::clone(&self.suite), name, self.line, case))
    }

    /// Reads one field of the current line, of which `text` must be a part.
    fn bits(&self, field: Field, text: &str) -> Result<Bits, PairsErrorKind> {
        Bits::from_text(text).map_err(|error| {
            // The error is positioned in the field; the column is that of
            // the line. A span holds positions below 4 GiB, and so the
            // column of a character further into a line than that is the
            // last one a span can point at.
            let field_start = text.as_ptr() as usize - self.text.as_ptr() as usize;
            let in_line = error.span.offset_by(u32::try_from(field_start).unwrap_or(u32::MAX));
            PairsErrorKind::InvalidBit {
                field,
                character: error.character,
                column: in_line.location(&self.text).column,
            }
        })
    }
}

impl<'bytes> BlcPairs<BufReader<GzDecoder<&'bytes [u8]>>> {
    /// Reads the suite called `suite` from gzip-compressed bytes,
    /// decompressing only as far as the iteration has got.
    #[must_use]
    pub fn from_gzip(suite: impl Into<Arc<str>>, compressed: &'bytes [u8]) -> Self {
        Self::new(suite, BufReader::new(GzDecoder::new(compressed)))
    }
}

impl<Input: BufRead> Iterator for BlcPairs<Input> {
    type Item = Result<Case, PairsError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        self.text.clear();
        let line = self.line;
        let case = match self.input.read_line(&mut self.text) {
            Ok(0) => {
                self.finished = true;
                return None;
            }
            Ok(_) => self.case(),
            Err(error) => {
                self.finished = true;
                Err(PairsErrorKind::Input { kind: error.kind(), message: error.to_string() })
            }
        };
        self.line = line.next();
        Some(case.map_err(|kind| PairsError { line, kind }))
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use flate2::Compression;
    use flate2::write::GzEncoder;
    use lambda_syntax::blc::{self, BitPosition, DecodeErrorKind};
    use lambda_syntax::named;
    use lambda_term::TermStore;

    use super::*;
    use crate::case::{CasePart, DecodeCause};

    const IDENTITY: &str = "0010";
    /// `(λx. x) (λx. x)`
    const IDENTITY_APPLIED: &str = "0100100010";

    fn read(text: &str) -> Vec<Result<Case, PairsError>> {
        BlcPairs::new("suite", text.as_bytes()).collect()
    }

    fn gzip(text: &str) -> Vec<u8> {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(text.as_bytes()).expect("writing to memory succeeds");
        encoder.finish().expect("writing to memory succeeds")
    }

    #[test]
    fn each_line_is_a_case_named_after_the_suite_and_the_line() {
        let text = format!("{IDENTITY_APPLIED} {IDENTITY}\n{IDENTITY} {IDENTITY}\n");
        let cases: Vec<Case> = read(&text).into_iter().collect::<Result<_, _>>().unwrap();
        assert_eq!(cases.len(), 2);
        assert_eq!(cases[0].name(), "suite:1");
        assert_eq!(cases[1].name(), "suite:2");
        assert_eq!(cases[1].line(), LineNumber::new(2));
        assert!(!cases[0].expects_divergence());

        let mut store = TermStore::new();
        let decoded = cases[0].decode(&mut store).unwrap();
        assert_eq!(named::print(&store, decoded.term), "(λa. a) (λa. a)");
        assert_eq!(named::print(&store, *decoded.expectation.normal_form().unwrap()), "λa. a");
    }

    #[test]
    fn the_last_line_needs_no_newline_and_any_whitespace_separates_fields() {
        let cases = read(&format!("{IDENTITY}\t{IDENTITY} \r\n  {IDENTITY}  {IDENTITY}"));
        assert_eq!(cases.len(), 2);
        assert!(cases.iter().all(Result::is_ok));
        assert_eq!(read(""), []);
    }

    #[test]
    fn lines_past_the_last_number_there_is_all_carry_that_number() {
        let text = format!("{IDENTITY} {IDENTITY}\n{IDENTITY}\n{IDENTITY} {IDENTITY}\n");
        let mut cases = BlcPairs::new("suite", text.as_bytes());
        // As if all but the last two numbers had been used up.
        cases.line = LineNumber::new(u32::MAX - 1);
        let last = LineNumber::new(u32::MAX);
        let first = cases.next().unwrap().unwrap();
        assert_eq!(
            (first.name(), first.line()),
            ("suite:4294967294", LineNumber::new(u32::MAX - 1))
        );
        let second = cases.next().unwrap().unwrap_err();
        assert_eq!(second.line, last);
        let third = cases.next().unwrap().unwrap();
        assert_eq!((third.name(), third.line()), ("suite:4294967295", last));
        assert!(cases.next().is_none());
    }

    #[test]
    fn a_line_without_exactly_two_fields_is_reported_and_skipped() {
        let text =
            format!("{IDENTITY}\n{IDENTITY} {IDENTITY}\n\n{IDENTITY} {IDENTITY} {IDENTITY}\n");
        let cases = read(&text);
        assert_eq!(cases.len(), 4);
        let error = |line, found| PairsError {
            line: LineNumber::new(line),
            kind: PairsErrorKind::FieldCount(found),
        };
        assert_eq!(cases[0], Err(error(1, 1)));
        assert_eq!(cases[1].as_ref().map(Case::name), Ok("suite:2"));
        assert_eq!(cases[2], Err(error(3, 0)));
        assert_eq!(cases[3], Err(error(4, 3)));
        assert_eq!(
            error(1, 1).to_string(),
            "line 1: expected two fields, a term and its normal form, found 1"
        );
    }

    #[test]
    fn a_character_that_is_no_bit_is_reported_with_its_field_and_column() {
        let cases = read("0010 0010\n00x0 0010\n0010 00λ2\n");
        assert!(cases[0].is_ok());
        let invalid = |line, field, character, column| PairsError {
            line: LineNumber::new(line),
            kind: PairsErrorKind::InvalidBit {
                field,
                character,
                column: ColumnNumber::new(column),
            },
        };
        assert_eq!(cases[1], Err(invalid(2, Field::Term, 'x', 3)));
        assert_eq!(cases[2], Err(invalid(3, Field::NormalForm, 'λ', 8)));
        assert_eq!(
            invalid(3, Field::NormalForm, 'λ', 8).to_string(),
            "line 3, column 8: expected `0` or `1` in the normal form, found 'λ'"
        );
    }

    #[test]
    fn bits_that_are_no_term_are_found_when_the_case_is_decoded() {
        // An application without its argument; an abstraction over nothing.
        let cases = read("0100100 0010\n0010 00\n");
        let first = cases[0].as_ref().expect("the line itself is well-formed");
        let error = first.decode(&mut TermStore::new()).unwrap_err();
        assert_eq!(
            (error.case.as_str(), error.line, &error.part),
            ("suite:1", LineNumber::FIRST, &CasePart::Term)
        );
        assert_eq!(
            error.cause,
            DecodeCause::Blc(blc::DecodeError {
                kind: DecodeErrorKind::UnexpectedEnd,
                position: BitPosition::new(7)
            })
        );

        let second = cases[1].as_ref().expect("the line itself is well-formed");
        let error = second.decode(&mut TermStore::new()).unwrap_err();
        assert_eq!(error.part, CasePart::NormalForm);
        assert_eq!(
            error.to_string(),
            "suite: case `suite:2` (line 2): the normal form does not decode: \
             the term is incomplete at bit 2"
        );
    }

    #[test]
    fn a_compressed_suite_reads_like_its_text() {
        let text = format!("{IDENTITY_APPLIED} {IDENTITY}\n").repeat(50);
        let compressed = gzip(&text);
        let cases: Vec<Case> =
            BlcPairs::from_gzip("suite", &compressed).collect::<Result<_, _>>().unwrap();
        assert_eq!(cases.len(), 50);
        assert_eq!(cases[49].name(), "suite:50");
        assert_eq!(cases, read(&text).into_iter().collect::<Result<Vec<_>, _>>().unwrap());
    }

    /// Two thousand lines that all differ, so that they do not compress to
    /// next to nothing.
    fn varied_lines() -> String {
        let mut text = String::new();
        for line in 0..2_000_u32 {
            let scrambled = line.wrapping_mul(2_654_435_761);
            text.push_str(&format!("{scrambled:032b} {IDENTITY}\n"));
        }
        text
    }

    #[test]
    fn a_compressed_suite_is_decompressed_only_as_far_as_it_has_been_read() {
        let compressed = gzip(&varied_lines());
        let mut cases = BlcPairs::from_gzip("suite", &compressed);
        assert!(cases.next().expect("the suite is not empty").is_ok());
        let unread = cases.input.get_ref().get_ref().len();
        assert!(
            unread > compressed.len() / 2,
            "one line consumed {} of {} compressed bytes",
            compressed.len() - unread,
            compressed.len()
        );
    }

    #[test]
    fn a_truncated_gzip_stream_ends_in_one_error_after_the_lines_that_survived() {
        let compressed = gzip(&varied_lines());
        let truncated = &compressed[..compressed.len() / 2];

        let mut cases = BlcPairs::from_gzip("suite", truncated);
        let mut complete = 0;
        let error = loop {
            match cases.next().expect("the iteration ends with an error") {
                Ok(_) => complete += 1,
                Err(error) => break error,
            }
        };
        assert!(complete > 100 && complete < 2_000, "{complete} lines survived");
        assert_eq!(error.line, LineNumber::new(complete + 1));
        let PairsErrorKind::Input { kind, message } = &error.kind else {
            panic!("expected an input error, got {error:?}");
        };
        assert_eq!(*kind, io::ErrorKind::UnexpectedEof);
        assert_eq!(
            error.to_string(),
            format!("line {}: the input cannot be read: {message}", error.line)
        );
        assert!(cases.next().is_none(), "nothing follows a failed input");
        assert!(cases.next().is_none());
    }

    #[test]
    fn bytes_that_are_not_gzip_at_all_are_an_input_error_on_the_first_line() {
        let mut cases = BlcPairs::from_gzip("suite", b"0010 0010\n");
        let error = cases.next().unwrap().unwrap_err();
        assert_eq!(error.line, LineNumber::FIRST);
        assert!(matches!(error.kind, PairsErrorKind::Input { .. }), "{error:?}");
        assert!(cases.next().is_none());
    }

    #[test]
    fn text_that_is_not_utf8_is_an_input_error() {
        let mut cases = BlcPairs::new("suite", &b"0010 0010\n\xff\xfe 0010\n"[..]);
        assert!(cases.next().unwrap().is_ok());
        let error = cases.next().unwrap().unwrap_err();
        assert_eq!(error.line, LineNumber::new(2));
        assert!(
            matches!(&error.kind, PairsErrorKind::Input { kind, .. } if *kind == io::ErrorKind::InvalidData),
            "{error:?}"
        );
        assert!(cases.next().is_none());
    }
}
