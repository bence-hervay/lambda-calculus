//! Reading the normal forms `nf` prints.
//!
//! `nf` writes a term in de Bruijn notation, prefix and without spaces: a
//! backquote before the function and argument of an application, a
//! backslash before the body of an abstraction, and a variable as the one
//! character whose code is that of `0` plus its index. The characters of
//! the backslash and the backquote are those of indices 44 and 48, so the
//! notation can only be read where every index is below
//! [`FIRST_UNREADABLE_INDEX`].

use std::fmt;

use lambda_term::{Index, TermId, TermStore};

/// The first index the notation cannot write: the character `0` plus 44 is
/// the backslash.
pub const FIRST_UNREADABLE_INDEX: Index = Index::new(44);

/// Why a line is not a term in the notation of `nf`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NotationError {
    /// A byte that is neither a sign of the notation nor a variable.
    Unexpected {
        /// Where it is, in bytes from the start of the line.
        offset: usize,
        /// The byte.
        byte: u8,
    },
    /// The line ends before the term does.
    Incomplete,
    /// The term ends before the line does.
    TrailingText {
        /// Where the rest begins, in bytes from the start of the line.
        offset: usize,
    },
}

impl fmt::Display for NotationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unexpected { offset, byte } => {
                write!(formatter, "byte {offset} is {byte:#04x}, which is no part of a term")
            }
            Self::Incomplete => formatter.write_str("the line ends in the middle of a term"),
            Self::TrailingText { offset } => {
                write!(formatter, "the term ends at byte {offset}, before the line does")
            }
        }
    }
}

impl std::error::Error for NotationError {}

/// What is still to come of an application or an abstraction whose sign
/// has been read.
#[derive(Clone, Copy)]
enum Waiting {
    /// The body of an abstraction.
    Body,
    /// The function of an application.
    Function,
    /// The argument of an application to this function.
    Argument(TermId),
}

/// Reads `line`, one term in the notation of `nf`, into `store`.
///
/// # Errors
///
/// Fails if the line is not exactly one term.
pub fn read(line: &[u8], store: &mut TermStore) -> Result<TermId, NotationError> {
    let mut waiting: Vec<Waiting> = Vec::new();
    for (offset, &byte) in line.iter().enumerate() {
        let mut finished = match byte {
            b'\\' => {
                waiting.push(Waiting::Body);
                continue;
            }
            b'`' => {
                waiting.push(Waiting::Function);
                continue;
            }
            b'0'..=u8::MAX => store.var(Index::new(u32::from(byte - b'0'))),
            _ => return Err(NotationError::Unexpected { offset, byte }),
        };
        // A term is finished: it completes what was waiting for it, which
        // may finish a larger one in turn.
        loop {
            match waiting.pop() {
                None if offset + 1 == line.len() => return Ok(finished),
                None => return Err(NotationError::TrailingText { offset: offset + 1 }),
                Some(Waiting::Body) => finished = store.abs(finished),
                Some(Waiting::Function) => {
                    waiting.push(Waiting::Argument(finished));
                    break;
                }
                Some(Waiting::Argument(function)) => finished = store.app(function, finished),
            }
        }
    }
    Err(NotationError::Incomplete)
}

/// Writes `term` in the notation of `nf`, or `None` if it has an index the
/// notation cannot write.
#[cfg(test)]
pub fn write(store: &TermStore, term: TermId) -> Option<Vec<u8>> {
    use lambda_term::Node;

    let mut text = Vec::new();
    let mut pending = vec![term];
    while let Some(term) = pending.pop() {
        match store.node(term) {
            Node::Var(index) if index < FIRST_UNREADABLE_INDEX => {
                text.push(b'0' + u8::try_from(index.get()).ok()?);
            }
            Node::Var(_) => return None,
            Node::Abs(body) => {
                text.push(b'\\');
                pending.push(body);
            }
            Node::App(function, argument) => {
                text.push(b'`');
                pending.push(argument);
                pending.push(function);
            }
        }
    }
    Some(text)
}

#[cfg(test)]
mod tests {
    use lambda_syntax::de_bruijn::{self, IndexBase};

    use super::*;

    fn read_text(text: &str) -> Result<String, NotationError> {
        let mut store = TermStore::new();
        let term = read(text.as_bytes(), &mut store)?;
        Ok(de_bruijn::print(&store, term, IndexBase::Zero))
    }

    #[test]
    fn applications_abstractions_and_variables_are_read() {
        assert_eq!(read_text("0"), Ok("0".to_owned()));
        assert_eq!(read_text("\\0"), Ok("λ 0".to_owned()));
        assert_eq!(read_text("\\\\`1`10"), Ok("λ λ 1 (1 0)".to_owned()));
        assert_eq!(read_text("``012"), Ok("0 1 2".to_owned()));
        assert_eq!(read_text("`0`12"), Ok("0 (1 2)".to_owned()));
        // Indices past nine are the characters after `9`.
        assert_eq!(read_text("\\:"), Ok("λ 10".to_owned()));
    }

    #[test]
    fn what_is_written_reads_back_as_the_same_term() {
        let mut store = TermStore::new();
        let text = "λ λ λ 2 (λ 0 3) (1 0)";
        let term = de_bruijn::parse(text, &mut store, IndexBase::Zero).unwrap();
        let written = write(&store, term).unwrap();
        assert_eq!(read(&written, &mut store), Ok(term));
    }

    #[test]
    fn a_line_that_is_not_one_term_is_refused_with_the_place() {
        assert_eq!(read_text(""), Err(NotationError::Incomplete));
        assert_eq!(read_text("`0"), Err(NotationError::Incomplete));
        assert_eq!(read_text("\\"), Err(NotationError::Incomplete));
        assert_eq!(read_text("`01\\0"), Err(NotationError::TrailingText { offset: 3 }));
        assert_eq!(read_text("\\0\n"), Err(NotationError::TrailingText { offset: 2 }));
        assert_eq!(read_text("\\ 0"), Err(NotationError::Unexpected { offset: 1, byte: b' ' }));
        assert_eq!(
            NotationError::Unexpected { offset: 1, byte: b' ' }.to_string(),
            "byte 1 is 0x20, which is no part of a term"
        );
    }

    #[test]
    fn a_term_a_million_applications_deep_is_read_without_recursion() {
        let depth = 1_000_000;
        let mut line = b"\\\\".to_vec();
        line.extend(std::iter::repeat_n(b"`1", depth).flatten());
        line.push(b'0');
        let mut store = TermStore::new();
        let term = read(&line, &mut store).unwrap();
        assert_eq!(store.len(), depth + 4, "two variables, the applications, two abstractions");
        assert_eq!(write(&store, term), Some(line));
    }

    #[test]
    fn an_index_the_notation_cannot_write_is_not_written() {
        let mut store = TermStore::new();
        let readable = store.var(Index::new(43));
        let unreadable = store.var(FIRST_UNREADABLE_INDEX);
        assert_eq!(write(&store, readable), Some(b"[".to_vec()));
        assert_eq!(write(&store, unreadable), None);
    }
}
