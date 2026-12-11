//! Reading terms from binary lambda calculus.

use std::fmt;

use lambda_term::{Depth, Index, TermId, TermStore};

use super::bits::Bits;

/// How a bit string is read.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct DecodeOptions {
    /// How many free variables the term may use. Zero accepts closed terms
    /// only, which is what a binary lambda calculus program must be.
    pub free_variables: Depth,
}

/// A problem in a bit string, and the bit at which it was found.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DecodeError {
    /// What is wrong.
    pub kind: DecodeErrorKind,
    /// The offset of the bit at which the problem was detected.
    pub position: usize,
}

/// The ways a bit string can fail to be a term.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DecodeErrorKind {
    /// The bits end in the middle of a term.
    UnexpectedEnd,
    /// A variable that reaches past all enclosing binders.
    UnboundVariable {
        /// The index, zero-based.
        index: u32,
        /// The number of binders in scope where it occurs.
        binders: u32,
    },
    /// A variable index too large to represent.
    IndexTooLarge,
    /// A complete term was read, but bits remain after it.
    TrailingBits,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            DecodeErrorKind::UnexpectedEnd => formatter.write_str("the term is incomplete")?,
            DecodeErrorKind::UnboundVariable { index, binders } => write!(
                formatter,
                "index {index} (zero-based) reaches past the {binders} binder(s) in scope"
            )?,
            DecodeErrorKind::IndexTooLarge => formatter.write_str("index is too large")?,
            DecodeErrorKind::TrailingBits => formatter.write_str("bits remain after the term")?,
        }
        write!(formatter, " at bit {}", self.position)
    }
}

impl std::error::Error for DecodeError {}

/// Decodes a closed term that spans the whole bit string.
///
/// # Errors
///
/// Fails if the bits are not exactly one closed term.
pub fn decode(bits: &Bits, store: &mut TermStore) -> Result<TermId, DecodeError> {
    let (term, consumed) = decode_prefix(bits, store, &DecodeOptions::default())?;
    if consumed == bits.len() {
        Ok(term)
    } else {
        Err(DecodeError { kind: DecodeErrorKind::TrailingBits, position: consumed })
    }
}

/// A construct whose encoding has started but not finished.
enum Unfinished {
    /// An abstraction waiting for its body.
    Abstraction,
    /// An application waiting for its function.
    Function,
    /// An application waiting for its argument.
    Argument { function: TermId },
}

/// Decodes the term at the start of the bit string and returns it together
/// with the number of bits it occupies. Whatever follows is left to the
/// caller: padding, or the input of a program.
///
/// # Errors
///
/// Fails if the bits do not start with a complete, well-scoped term.
pub fn decode_prefix(
    bits: &Bits,
    store: &mut TermStore,
    options: &DecodeOptions,
) -> Result<(TermId, usize), DecodeError> {
    let mut position = 0;
    let mut binders = options.free_variables.get();
    let mut unfinished: Vec<Unfinished> = Vec::new();
    let read = |position: &mut usize| {
        let bit = bits
            .get(*position)
            .ok_or(DecodeError { kind: DecodeErrorKind::UnexpectedEnd, position: *position })?;
        *position += 1;
        Ok::<bool, DecodeError>(bit)
    };
    loop {
        let start = position;
        if !read(&mut position)? {
            if read(&mut position)? {
                unfinished.push(Unfinished::Function);
            } else {
                unfinished.push(Unfinished::Abstraction);
                binders += 1;
            }
            continue;
        }
        // A variable: the ones seen so far, up to the closing zero.
        let mut ones: u32 = 1;
        while read(&mut position)? {
            ones = ones
                .checked_add(1)
                .ok_or(DecodeError { kind: DecodeErrorKind::IndexTooLarge, position: start })?;
        }
        let raw = ones - 1;
        if raw >= binders {
            let kind = DecodeErrorKind::UnboundVariable { index: raw, binders };
            return Err(DecodeError { kind, position: start });
        }
        let index = Index::try_new(raw)
            .ok_or(DecodeError { kind: DecodeErrorKind::IndexTooLarge, position: start })?;

        // A finished term completes the constructs waiting for it.
        let mut term = store.var(index);
        loop {
            match unfinished.pop() {
                None => return Ok((term, position)),
                Some(Unfinished::Abstraction) => {
                    binders -= 1;
                    term = store.abs(term);
                }
                Some(Unfinished::Function) => {
                    unfinished.push(Unfinished::Argument { function: term });
                    break;
                }
                Some(Unfinished::Argument { function }) => term = store.app(function, term),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::TermTree;

    use super::*;

    fn decode_text(text: &str) -> Result<TermTree, DecodeError> {
        let mut store = TermStore::new();
        decode(&Bits::from_text(text).unwrap(), &mut store).map(|term| store.extract_tree(term))
    }

    fn error(kind: DecodeErrorKind, position: usize) -> DecodeError {
        DecodeError { kind, position }
    }

    #[test]
    fn well_known_encodings_decode_to_their_terms() {
        assert_eq!(decode_text("0010"), Ok(TermTree::abs(TermTree::var(0))));
        assert_eq!(decode_text("0000110"), Ok(TermTree::abs(TermTree::abs(TermTree::var(1)))));
        // λ. 0 0
        assert_eq!(
            decode_text("00011010"),
            Ok(TermTree::abs(TermTree::app(TermTree::var(0), TermTree::var(0))))
        );
    }

    #[test]
    fn truncated_input_is_reported_where_it_stops() {
        assert_eq!(decode_text(""), Err(error(DecodeErrorKind::UnexpectedEnd, 0)));
        assert_eq!(decode_text("0"), Err(error(DecodeErrorKind::UnexpectedEnd, 1)));
        assert_eq!(decode_text("00"), Err(error(DecodeErrorKind::UnexpectedEnd, 2)));
        assert_eq!(decode_text("0011"), Err(error(DecodeErrorKind::UnexpectedEnd, 4)));
        assert_eq!(decode_text("000110"), Err(error(DecodeErrorKind::UnexpectedEnd, 6)));
    }

    #[test]
    fn variables_must_be_bound() {
        let unbound = |index, binders| DecodeErrorKind::UnboundVariable { index, binders };
        assert_eq!(decode_text("10"), Err(error(unbound(0, 0), 0)));
        assert_eq!(decode_text("00110"), Err(error(unbound(1, 1), 2)));
        // The binder of the function does not scope over the argument.
        assert_eq!(decode_text("01001010"), Err(error(unbound(0, 0), 6)));
    }

    #[test]
    fn leftover_bits_are_an_error_for_a_whole_string_decode() {
        assert_eq!(decode_text("00100"), Err(error(DecodeErrorKind::TrailingBits, 4)));
        assert_eq!(
            error(DecodeErrorKind::TrailingBits, 4).to_string(),
            "bits remain after the term at bit 4"
        );
    }

    #[test]
    fn a_prefix_decode_reports_how_much_it_read() {
        let mut store = TermStore::new();
        let bits = Bits::from_text("0010 110").unwrap();
        let (term, consumed) = decode_prefix(&bits, &mut store, &DecodeOptions::default()).unwrap();
        assert_eq!(store.extract_tree(term), TermTree::abs(TermTree::var(0)));
        assert_eq!(consumed, 4);
    }

    #[test]
    fn free_variables_are_accepted_when_allowed() {
        let mut store = TermStore::new();
        let options = DecodeOptions { free_variables: Depth::new(2) };
        let bits = Bits::from_text("0110110").unwrap();
        let (term, consumed) = decode_prefix(&bits, &mut store, &options).unwrap();
        assert_eq!(store.extract_tree(term), TermTree::app(TermTree::var(0), TermTree::var(1)));
        assert_eq!(consumed, 7);
        assert_eq!(
            decode_prefix(&Bits::from_text("1110").unwrap(), &mut store, &options),
            Err(error(DecodeErrorKind::UnboundVariable { index: 2, binders: 2 }, 0))
        );
    }
}
