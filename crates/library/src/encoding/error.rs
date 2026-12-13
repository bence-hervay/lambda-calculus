//! What can be wrong with a term that should be an encoded value.

use std::fmt;

use lambda_syntax::{TextLimit, named};
use lambda_term::{Depth, TermId, TermStore};

use crate::number::FloatDefect;
use crate::typed::Signature;

/// A term that is not the encoding of a value.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DecodeError {
    /// The type of value the decoder was reading where it gave up: the
    /// type of the whole term, or of a value inside it.
    pub expected: Signature,
    /// What it found instead.
    pub found: Found,
    /// The subterm that should have been a value of the expected type.
    pub term: TermId,
    /// Where that subterm sits inside the value being decoded, from the
    /// outside in. Empty if it is the whole term.
    pub path: Vec<DecodeStep>,
}

/// What a decoder found in place of a value of the type it expected.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Found {
    /// A term that still contains a redex. Decoders read normal forms only.
    Redex,
    /// A term with free variables. An encoded value is closed, and so is
    /// every value inside it.
    FreeVariables {
        /// How many enclosing binders the term would need to be closed.
        free_depth: Depth,
    },
    /// A term that starts with a different number of abstractions than the
    /// encoding has: for example `λf. f` where a Church numeral needs two.
    Binders {
        /// The number of leading abstractions of the encoding.
        expected: u32,
        /// The number of leading abstractions of the term.
        found: u32,
    },
    /// A constructor applied to the wrong number of fields: for example
    /// `λn c. c head`, a list cell without a tail.
    Fields {
        /// Which constructor, counted from zero in the order of the binders.
        alternative: u32,
        /// The number of fields that constructor takes.
        expected: u32,
        /// The number of fields it was given.
        found: u32,
    },
    /// The right number of abstractions around a body of the wrong form: for
    /// example `λf x. x f` where a Church numeral applies `f` to something.
    Body,
    /// A binary numeral whose most significant bit is zero. Such a numeral
    /// denotes a number but is not the canonical way of writing it.
    LeadingZeroBit,
    /// A sequence of the right form and the wrong length: for example a
    /// list of three elements where a vector of four was expected.
    Length {
        /// The number of elements the type has.
        expected: u64,
        /// The number of elements the term has.
        found: u64,
    },
    /// A string of bits of the wrong length for a word.
    Width {
        /// The number of bits of the word.
        expected: u64,
        /// The number of bits of the term.
        found: u64,
    },
    /// A positive or negative integer whose magnitude is zero. Zero has a
    /// constructor of its own and no sign.
    ZeroMagnitude,
    /// A decimal number with no digits. Zero is written with the one digit
    /// 0.
    NoDigits,
    /// A decimal number that starts with the digit 0 and goes on. Such a
    /// list of digits denotes a number but is not the canonical way of
    /// writing it.
    LeadingZeroDigit,
    /// A float whose fields break the rules of its format, or a format
    /// other than the one expected.
    Float(FloatDefect),
    /// A list of bytes that is no UTF-8, and so no text.
    NotUtf8 {
        /// The position of the first byte that is no part of a character.
        position: u64,
    },
}

/// One step from a value to a value inside it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DecodeStep {
    /// Into the first component of a pair.
    First,
    /// Into the second component of a pair.
    Second,
    /// Into the value held by an optional.
    Content,
    /// Into the element of a list at this position, counted from zero.
    Element(usize),
    /// To what is left of a list after this many elements.
    Tail(usize),
    /// To what is left of a binary numeral after this many bits.
    Bits(u64),
    /// To what is left of a Church numeral after this many applications.
    Successors(u64),
    /// To what is left of a unary numeral after this many successors.
    Units(u64),
    /// Into the magnitude of a signed integer.
    Magnitude,
    /// Into a field of a constructor: the step of every data type that has
    /// no step of its own here.
    Field {
        /// What the constructor is called, in words fit for a sentence:
        /// `"node"`, `"leaf"`.
        constructor: &'static str,
        /// Which of its fields, counted from zero.
        position: u32,
    },
}

impl DecodeError {
    /// An error about `term` itself, which should have been a value of
    /// type `expected`.
    #[must_use]
    pub const fn new(expected: Signature, found: Found, term: TermId) -> Self {
        Self { expected, found, term, path: Vec::new() }
    }

    /// The same error, seen from one level further out: `step` leads from the
    /// enclosing value to the value this error was about.
    ///
    /// A decoder of a compound value calls this on the errors of the
    /// decoders it delegates to, so that the path reads from the outside
    /// in.
    #[must_use]
    pub fn within(mut self, step: DecodeStep) -> Self {
        self.path.insert(0, step);
        self
    }

    /// Formats the error together with the offending subterm, or with its
    /// size if it is too large to be worth reading: a second line that says
    /// `decoding λa. a`, or `decoding a term of 1003 nodes`.
    #[must_use]
    pub fn render(&self, store: &TermStore) -> String {
        const LONGEST_PRINTED_TERM: TextLimit = TextLimit::bytes(400);
        let term = named::bounded(store, self.term, LONGEST_PRINTED_TERM);
        format!("{self}\n  decoding {term}")
    }
}

impl fmt::Display for Found {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Redex => formatter.write_str("a term that is not in normal form"),
            Self::FreeVariables { free_depth } => {
                write!(formatter, "a term with free variables (it needs {free_depth} binder(s))")
            }
            Self::Binders { expected, found } => write!(
                formatter,
                "a term with {found} leading abstraction(s) where the encoding has {expected}"
            ),
            Self::Fields { alternative, expected, found } => write!(
                formatter,
                "constructor {alternative} with {found} field(s) where it takes {expected}"
            ),
            Self::Body => formatter.write_str("a body of a different form"),
            Self::LeadingZeroBit => {
                formatter.write_str("a numeral whose most significant bit is zero (not canonical)")
            }
            Self::Length { expected, found } => {
                write!(formatter, "{found} element(s) where the type has {expected}")
            }
            Self::Width { expected, found } => {
                write!(formatter, "{found} bit(s) where the word has {expected}")
            }
            Self::ZeroMagnitude => {
                formatter.write_str("a sign on the magnitude zero (zero has no sign)")
            }
            Self::NoDigits => formatter.write_str("no digits (zero is the digit 0)"),
            Self::LeadingZeroDigit => formatter
                .write_str("a number whose first digit is a zero before others (not canonical)"),
            Self::Float(defect) => write!(formatter, "{defect}, which the format does not allow"),
            Self::NotUtf8 { position } => {
                write!(formatter, "bytes that are no UTF-8 from position {position} on")
            }
        }
    }
}

impl fmt::Display for DecodeStep {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::First => formatter.write_str("the first component"),
            Self::Second => formatter.write_str("the second component"),
            Self::Content => formatter.write_str("the content of the optional"),
            Self::Element(position) => write!(formatter, "element {position}"),
            Self::Tail(elements) => write!(formatter, "the tail after {elements} element(s)"),
            Self::Bits(bits) => write!(formatter, "the rest after {bits} bit(s)"),
            Self::Successors(count) => write!(formatter, "the rest after {count} application(s)"),
            Self::Units(count) => write!(formatter, "the rest after {count} successor(s)"),
            Self::Magnitude => formatter.write_str("the magnitude"),
            Self::Field { constructor, position } => {
                write!(formatter, "field {position} of the {constructor}")
            }
        }
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "expected a value of type `{}`, found {}", self.expected, self.found)?;
        for (position, step) in self.path.iter().enumerate() {
            formatter.write_str(if position == 0 { ", in " } else { " › " })?;
            write!(formatter, "{step}")?;
        }
        Ok(())
    }
}

impl std::error::Error for DecodeError {}
