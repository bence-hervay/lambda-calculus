//! What can be wrong with a term that should be an encoded value.

use std::fmt;

use lambda_syntax::{TextLimit, named};
use lambda_term::analysis::measure;
use lambda_term::{Depth, TermId, TermStore};

/// A term that is not the encoding of a value.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DecodeError {
    /// What the decoder was looking for where it gave up.
    pub expected: Shape,
    /// What it found instead.
    pub found: Found,
    /// The subterm that should have had the expected shape.
    pub term: TermId,
    /// Where that subterm sits inside the value being decoded, from the
    /// outside in. Empty if it is the whole term.
    pub path: Vec<Step>,
}

/// The shapes of term the decoders look for.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Shape {
    /// `λa b. a` or `λa b. b`.
    Boolean,
    /// `λl e g. l`, `λl e g. e` or `λl e g. g`.
    Comparison,
    /// `λf x. f (f (… x))`.
    ChurchNumeral,
    /// `λe z o. e`, `λe z o. z rest` or `λe z o. o rest`.
    BinaryNumeral,
    /// `λs. s first second`.
    Pair,
    /// `λn c. n` or `λn c. c head tail`.
    List,
    /// `λn s. n` or `λn s. s value`.
    Optional,
}

/// What a decoder found in place of the shape it expected.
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
    /// A binary numeral with more bits than the native value type holds.
    TooManyBits {
        /// The largest number of bits that can be decoded.
        limit: u32,
    },
}

/// One step from a value to a value inside it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Step {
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
    Bits(u32),
    /// To what is left of a Church numeral after this many applications.
    Successors(u64),
}

impl DecodeError {
    /// An error about `term` itself.
    pub(crate) const fn new(expected: Shape, found: Found, term: TermId) -> Self {
        Self { expected, found, term, path: Vec::new() }
    }

    /// The same error, seen from one level further out: `step` leads from the
    /// enclosing value to the value this error was about.
    #[must_use]
    pub(crate) fn within(mut self, step: Step) -> Self {
        self.path.insert(0, step);
        self
    }

    /// Formats the error together with the offending subterm, or with its
    /// size if it is too large to be worth reading.
    #[must_use]
    pub fn render(&self, store: &TermStore) -> String {
        const LONGEST_PRINTED_TERM: TextLimit = TextLimit::bytes(400);
        let term = named::bounded(store, self.term, LONGEST_PRINTED_TERM);
        if term.is_printed() {
            format!("{self}\n  the term is {term}")
        } else {
            let size = measure(store, self.term).tree_nodes;
            format!("{self}\n  the term has {size} nodes")
        }
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Boolean => "a Church boolean (`λa b. a` or `λa b. b`)",
            Self::Comparison => "a comparison (`λl e g. l`, `λl e g. e` or `λl e g. g`)",
            Self::ChurchNumeral => "a Church numeral (`λf x. f (f (… x))`)",
            Self::BinaryNumeral => {
                "a binary numeral (`λe z o. e`, `λe z o. z rest` or `λe z o. o rest`)"
            }
            Self::Pair => "a pair (`λs. s first second`)",
            Self::List => "a list (`λn c. n` or `λn c. c head tail`)",
            Self::Optional => "an optional value (`λn s. n` or `λn s. s value`)",
        })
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
            Self::TooManyBits { limit } => {
                write!(formatter, "a numeral with more than {limit} bits")
            }
        }
    }
}

impl fmt::Display for Step {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::First => formatter.write_str("the first component"),
            Self::Second => formatter.write_str("the second component"),
            Self::Content => formatter.write_str("the content of the optional"),
            Self::Element(position) => write!(formatter, "element {position}"),
            Self::Tail(elements) => write!(formatter, "the tail after {elements} element(s)"),
            Self::Bits(bits) => write!(formatter, "the rest after {bits} bit(s)"),
            Self::Successors(count) => write!(formatter, "the rest after {count} application(s)"),
        }
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "expected {}, found {}", self.expected, self.found)?;
        for (position, step) in self.path.iter().enumerate() {
            formatter.write_str(if position == 0 { ", in " } else { " › " })?;
            write!(formatter, "{step}")?;
        }
        Ok(())
    }
}

impl std::error::Error for DecodeError {}
