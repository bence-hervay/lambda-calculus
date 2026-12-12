//! Reading terms from binary lambda calculus.

use std::fmt;

use lambda_term::{Depth, TermId, TermStore};

use super::bits::Bits;
use super::position::BitPosition;
use crate::error::{IndexProblem, UnboundIndex, resolve_index};

/// How a bit string is read.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct DecodeOptions {
    /// The largest [free depth](TermStore::free_depth) the term may have:
    /// variables may reach this far past the binders in the bits. Zero
    /// accepts closed terms only, which is what a binary lambda calculus
    /// program must be.
    pub free_depth: Depth,
}

/// A problem in a bit string, and the bit at which it was found.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct DecodeError {
    /// What is wrong.
    pub kind: DecodeErrorKind,
    /// The bit at which the problem was detected: the first bit of the
    /// variable for a problem with an index, and the bit that is missing or
    /// left over otherwise.
    pub position: BitPosition,
}

/// The ways a bit string can fail to be a term.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DecodeErrorKind {
    /// The bits end in the middle of a term.
    UnexpectedEnd,
    /// A variable whose index reaches past all enclosing binders.
    UnboundIndex(UnboundIndex),
    /// A variable whose index would be larger than
    /// [`Index::MAX`](lambda_term::Index::MAX).
    IndexTooLarge,
    /// A complete term was read, but bits remain after it.
    TrailingBits,
}

impl From<IndexProblem> for DecodeErrorKind {
    fn from(problem: IndexProblem) -> Self {
        match problem {
            IndexProblem::TooLarge => Self::IndexTooLarge,
            IndexProblem::Unbound(unbound) => Self::UnboundIndex(unbound),
        }
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            DecodeErrorKind::UnexpectedEnd => formatter.write_str("the term is incomplete")?,
            DecodeErrorKind::UnboundIndex(unbound) => unbound.fmt(formatter)?,
            DecodeErrorKind::IndexTooLarge => formatter.write_str("index is too large")?,
            DecodeErrorKind::TrailingBits => formatter.write_str("bits remain after the term")?,
        }
        write!(formatter, " at bit {}", self.position)
    }
}

impl std::error::Error for DecodeError {}

impl DecodeError {
    /// Formats the error together with the line of `text` on which its bit
    /// is written: the [location](crate::Span::location), the message with
    /// the position in bits, and the [excerpt](crate::Span::excerpt), as
    /// [`SyntaxError::render`](crate::SyntaxError::render) does for the
    /// other notations.
    ///
    /// `text` is what the bits were read from with
    /// [`Bits::from_text`]; [`BitPosition::span_in`] finds the bit in it.
    ///
    /// ```
    /// use lambda_syntax::blc::{self, Bits};
    /// use lambda_term::TermStore;
    ///
    /// let text = "00 01 10\n   0";
    /// let error = blc::decode(&Bits::from_text(text)?, &mut TermStore::new()).unwrap_err();
    /// assert_eq!(error.render(text), "2:5: the term is incomplete at bit 7\n   0\n    ^");
    /// # Ok::<(), blc::InvalidBitCharacter>(())
    /// ```
    #[must_use]
    pub fn render(&self, text: &str) -> String {
        let span = self.position.span_in(text);
        format!("{}: {self}\n{}", span.location(text), span.excerpt(text))
    }
}

/// Decodes a closed term that spans the whole bit string.
///
/// # Errors
///
/// Fails if the bits are not exactly one closed term.
pub fn decode(bits: &Bits, store: &mut TermStore) -> Result<TermId, DecodeError> {
    decode_with(bits, store, &DecodeOptions::default())
}

/// Decodes a term that spans the whole bit string, as specified by
/// `options`.
///
/// # Errors
///
/// Fails if the bits are not exactly one term, and if a variable reaches
/// further past its binders than the options allow.
pub fn decode_with(
    bits: &Bits,
    store: &mut TermStore,
    options: &DecodeOptions,
) -> Result<TermId, DecodeError> {
    let (term, end) = decode_prefix_with(bits, store, options)?;
    if end == bits.end() {
        Ok(term)
    } else {
        Err(DecodeError { kind: DecodeErrorKind::TrailingBits, position: end })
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

/// Decodes the closed term at the start of the bit string and returns it
/// together with the position at which it ends: the number of bits it
/// occupies. Whatever follows is left to the caller: the padding of the
/// last byte of a file, or the input of a program.
///
/// # Errors
///
/// Fails if the bits do not start with a complete closed term.
pub fn decode_prefix(
    bits: &Bits,
    store: &mut TermStore,
) -> Result<(TermId, BitPosition), DecodeError> {
    decode_prefix_with(bits, store, &DecodeOptions::default())
}

/// Decodes the term at the start of the bit string as specified by
/// `options`, and returns it together with the position at which it ends.
///
/// # Errors
///
/// Fails if the bits do not start with a complete term, and if a variable
/// reaches further past its binders than the options allow.
pub fn decode_prefix_with(
    bits: &Bits,
    store: &mut TermStore,
    options: &DecodeOptions,
) -> Result<(TermId, BitPosition), DecodeError> {
    let mut position = 0;
    let mut binders = options.free_depth.get();
    let mut unfinished: Vec<Unfinished> = Vec::new();
    let error_at = |kind, offset: usize| DecodeError { kind, position: BitPosition::at(offset) };
    let read = |position: &mut usize| {
        let bit = bits.get(*position).ok_or(error_at(DecodeErrorKind::UnexpectedEnd, *position))?;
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
            ones = ones.checked_add(1).ok_or(error_at(DecodeErrorKind::IndexTooLarge, start))?;
        }
        let index =
            resolve_index(ones - 1, binders).map_err(|problem| error_at(problem.into(), start))?;

        // A finished term completes the constructs waiting for it.
        let mut term = store.var(index);
        loop {
            match unfinished.pop() {
                None => return Ok((term, BitPosition::at(position))),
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
    use lambda_term::{Index, TermTree};

    use super::*;

    fn decode_text(text: &str) -> Result<TermTree, DecodeError> {
        let mut store = TermStore::new();
        decode(&Bits::from_text(text).unwrap(), &mut store).map(|term| store.extract_tree(term))
    }

    fn error(kind: DecodeErrorKind, position: u64) -> DecodeError {
        DecodeError { kind, position: BitPosition::new(position) }
    }

    /// The complaint about `index`, counted from zero, under `binders`
    /// binders.
    fn unbound(index: u32, binders: u32) -> DecodeErrorKind {
        DecodeErrorKind::UnboundIndex(UnboundIndex {
            index: Index::new(index),
            binders: Depth::new(binders),
        })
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
    fn an_error_is_shown_where_its_bit_is_written() {
        let rendered = |text: &str| {
            let bits = Bits::from_text(text).unwrap();
            decode(&bits, &mut TermStore::new()).unwrap_err().render(text)
        };
        assert_eq!(rendered("001"), "1:4: the term is incomplete at bit 3\n001\n   ^");
        assert_eq!(rendered("00100"), "1:5: bits remain after the term at bit 4\n00100\n    ^");
        assert_eq!(
            rendered("00\n 1110\n"),
            "2:2: index 2 (zero-based) reaches past the 1 binder(s) in scope at bit 2\n 1110\n ^"
        );
        // A term that ends too early is shown after its last bit, on the
        // line of that bit, whatever whitespace follows.
        assert_eq!(rendered("0000\n01\n\n  "), "2:3: the term is incomplete at bit 6\n01\n  ^");
        assert_eq!(rendered(""), "1:1: the term is incomplete at bit 0\n\n^");
        // Without the text, the position in bits is all there is.
        let error =
            DecodeError { kind: DecodeErrorKind::UnexpectedEnd, position: BitPosition::new(3) };
        assert_eq!(error.to_string(), "the term is incomplete at bit 3");
    }

    proptest::proptest! {
        #[test]
        fn the_span_of_an_error_holds_the_bit_it_counts(text in "[01 \n]{0,40}") {
            let bits = Bits::from_text(&text).unwrap();
            let Err(error) = decode(&bits, &mut TermStore::new()) else {
                return Ok(());
            };
            let span = error.position.span_in(&text);
            let bits_before = text[..span.start as usize].bytes().filter(|byte| matches!(byte, b'0' | b'1')).count();
            if error.position < bits.end() {
                proptest::prop_assert!(matches!(span.text(&text), "0" | "1"));
                proptest::prop_assert_eq!(bits_before as u64, error.position.get());
            } else {
                proptest::prop_assert_eq!(span.text(&text), "");
                proptest::prop_assert_eq!(bits_before, bits.len());
                proptest::prop_assert_eq!(span.start as usize, text.trim_end().len());
            }
        }
    }

    #[test]
    fn a_prefix_decode_reports_how_much_it_read() {
        let mut store = TermStore::new();
        let bits = Bits::from_text("0010 110").unwrap();
        let (term, end) = decode_prefix(&bits, &mut store).unwrap();
        assert_eq!(store.extract_tree(term), TermTree::abs(TermTree::var(0)));
        assert_eq!(end, BitPosition::new(4));
        assert!(end < bits.end());
        // The plain form is the form with the default options.
        let options = DecodeOptions::default();
        assert_eq!(options.free_depth, Depth::ZERO);
        assert_eq!(decode_prefix_with(&bits, &mut store, &options), Ok((term, end)));
        // A prefix must be a closed term too.
        let open = Bits::from_text("10 0010").unwrap();
        assert_eq!(decode_prefix(&open, &mut store), Err(error(unbound(0, 0), 0)));
    }

    #[test]
    fn free_variables_are_accepted_when_allowed() {
        let mut store = TermStore::new();
        let options = DecodeOptions { free_depth: Depth::new(2) };
        let bits = Bits::from_text("0110110").unwrap();
        let (term, end) = decode_prefix_with(&bits, &mut store, &options).unwrap();
        assert_eq!(store.extract_tree(term), TermTree::app(TermTree::var(0), TermTree::var(1)));
        assert_eq!(end, bits.end());
        // The index just past the allowance, and the same under a binder.
        let past = Bits::from_text("1110").unwrap();
        assert_eq!(decode_prefix_with(&past, &mut store, &options), Err(error(unbound(2, 2), 0)));
        let past = Bits::from_text("0011110").unwrap();
        assert_eq!(decode_prefix_with(&past, &mut store, &options), Err(error(unbound(3, 3), 2)));
    }

    #[test]
    fn a_whole_string_decode_takes_the_same_options() {
        let mut store = TermStore::new();
        let options = DecodeOptions { free_depth: Depth::new(2) };
        // λ. 2 0: the outer of the two free variables applied to the bound one.
        let bits = Bits::from_text("00 01 1110 10").unwrap();
        let term = decode_with(&bits, &mut store, &options).unwrap();
        assert_eq!(
            store.extract_tree(term),
            TermTree::abs(TermTree::app(TermTree::var(2), TermTree::var(0)))
        );
        assert_eq!(store.free_depth(term), Depth::new(2));
        // What the options do not allow is refused as by the plain form.
        assert_eq!(decode(&bits, &mut store), Err(error(unbound(2, 1), 4)));
        let closed = DecodeOptions::default();
        assert_eq!(decode_with(&bits, &mut store, &closed), decode(&bits, &mut store));
        let deeper = Bits::from_text("00 01 11110 10").unwrap();
        assert_eq!(decode_with(&deeper, &mut store, &options), Err(error(unbound(3, 3), 4)));
        // And the whole string must still be one term.
        let trailing = Bits::from_text("110 10").unwrap();
        assert_eq!(
            decode_with(&trailing, &mut store, &options),
            Err(error(DecodeErrorKind::TrailingBits, 3))
        );
        assert_eq!(
            decode_with(&Bits::from_text("01 110").unwrap(), &mut store, &options),
            Err(error(DecodeErrorKind::UnexpectedEnd, 5))
        );
    }
}
