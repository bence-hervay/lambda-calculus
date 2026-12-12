//! The encodings written the obvious way, as trees.
//!
//! Each function here is the definition of an encoding, read off its
//! description: recursive, with the de Bruijn indices in plain sight, and
//! with no thought for speed or depth. The encoders of
//! [`Encoding`](super::Encoding) build the same terms in the store without
//! recursion, and the tests compare the two.
//!
//! [`TermTree`] recurses on the host stack, so these are for small values
//! only.

use std::cmp::Ordering;

use lambda_term::TermTree;

use crate::number::{Integer, Natural};

/// `λa b. a` for true and `λa b. b` for false.
#[must_use]
pub fn boolean(value: bool) -> TermTree {
    constructor(2, u32::from(!value), [])
}

/// `λl e g. l`, `λl e g. e` or `λl e g. g`.
#[must_use]
pub fn comparison(value: Ordering) -> TermTree {
    let alternative = match value {
        Ordering::Less => 0,
        Ordering::Equal => 1,
        Ordering::Greater => 2,
    };
    constructor(3, alternative, [])
}

/// `λf x. f (f (… x))` with `value` applications of `f`.
#[must_use]
pub fn church(value: u64) -> TermTree {
    /// The body: `f` applied `count` times to `x`.
    fn applications(count: u64) -> TermTree {
        match count {
            0 => TermTree::var(0),
            _ => TermTree::app(TermTree::var(1), applications(count - 1)),
        }
    }
    TermTree::abs(TermTree::abs(applications(value)))
}

/// The bits of `value` from the least significant one: `λe z o. e` for
/// zero, `λe z o. z rest` for an even number and `λe z o. o rest` for an
/// odd one, where `rest` is the numeral of half the number.
#[must_use]
pub fn binary(value: &Natural) -> TermTree {
    if value.is_zero() {
        constructor(3, 0, [])
    } else if value.is_odd() {
        constructor(3, 2, [binary(&(value >> 1))])
    } else {
        constructor(3, 1, [binary(&(value >> 1))])
    }
}

/// A string of bits, least significant first, whatever they are:
/// `λe z o. e` for none, and `λe z o. z rest` or `λe z o. o rest` for a
/// zero or a one in front of the rest.
#[must_use]
pub fn bits(bits: &[bool]) -> TermTree {
    match bits {
        [] => constructor(3, 0, []),
        [false, rest @ ..] => constructor(3, 1, [self::bits(rest)]),
        [true, rest @ ..] => constructor(3, 2, [self::bits(rest)]),
    }
}

/// The `width` bits of the word for `value`, least significant first, the
/// zeros on top included.
///
/// # Panics
///
/// Panics if `value` is not below 2^`width`.
#[must_use]
pub fn word(value: &Natural, width: u64) -> TermTree {
    assert!(value.bit_length() <= width, "{value} has more than {width} bits");
    let all: Vec<bool> = (0..width).map(|position| value.bit(position)).collect();
    bits(&all)
}

/// `λz p n. z` for zero, `λz p n. p m` for a positive number and
/// `λz p n. n m` for a negative one, where `m` is the binary numeral of
/// the magnitude.
#[must_use]
pub fn signed(value: &Integer) -> TermTree {
    let magnitude = || binary(&value.magnitude());
    match value.sign() {
        Ordering::Equal => constructor(3, 0, []),
        Ordering::Greater => constructor(3, 1, [magnitude()]),
        Ordering::Less => constructor(3, 2, [magnitude()]),
    }
}

/// `λs. s first second`.
#[must_use]
pub fn pair(first: TermTree, second: TermTree) -> TermTree {
    constructor(1, 0, [first, second])
}

/// `λn s. n` for nothing and `λn s. s content` for something.
#[must_use]
pub fn optional(content: Option<TermTree>) -> TermTree {
    match content {
        None => constructor(2, 0, []),
        Some(content) => constructor(2, 1, [content]),
    }
}

/// `λn c. n` for the empty list and `λn c. c head tail` for any other.
#[must_use]
pub fn list(elements: &[TermTree]) -> TermTree {
    match elements {
        [] => constructor(2, 0, []),
        [head, tail @ ..] => constructor(2, 1, [head.clone(), list(tail)]),
    }
}

/// A Scott-encoded value: one abstraction for each of the `alternatives` a
/// value of the type can be, and in their scope the handler of the given
/// alternative applied to the fields. The fields are closed, so they need
/// no adjustment under the binders.
#[must_use]
pub fn constructor(
    alternatives: u32,
    alternative: u32,
    fields: impl IntoIterator<Item = TermTree>,
) -> TermTree {
    // The handler of alternative 0 is bound outermost.
    let handler = TermTree::var(alternatives - 1 - alternative);
    let applied = fields.into_iter().fold(handler, TermTree::app);
    (0..alternatives).fold(applied, |body, _| TermTree::abs(body))
}
