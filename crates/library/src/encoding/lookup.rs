//! Rows written for lookups: every weight as the paths of its digits into
//! the table of its activation.

use std::collections::HashMap;

use lambda_term::{Index, Node, TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, DecodeStep, Found};
use crate::number::Integer;
use crate::typed::{LookupRow, TermType, Typed};

/// The largest magnitude of a weight in a row of lookups into tables of
/// depth `D`, by `N` digits: 4^(D·N) − 1.
#[must_use]
pub(crate) const fn maximum_weight<const D: usize, const N: usize>() -> i64 {
    const {
        assert!(D >= 1 && N >= 1 && D * N <= 31, "a row of lookups has 1 ≤ D, 1 ≤ N, D·N ≤ 31");
    };
    (1_i64 << (2 * D * N)) - 1
}

/// The digits of `weight` in base 4ᴰ, least significant first: balanced,
/// each from −4ᴰ/2 to 4ᴰ/2 − 1, the top one taking what is left; where
/// that would leave the table, the digits of the magnitude with the
/// weight's sign, which fit.
fn digits<const D: usize, const N: usize>(weight: i64) -> [i64; N] {
    let base = 1_i64 << (2 * D);
    let half = base / 2;
    let mut digits = [0; N];
    let mut rest = weight;
    for digit in digits.iter_mut().take(N - 1) {
        *digit = (rest + half).rem_euclid(base) - half;
        rest = (rest - *digit) / base;
    }
    digits[N - 1] = rest;
    if rest.abs() >= base {
        let (sign, mut magnitude) = (weight.signum(), weight.abs());
        for digit in &mut digits {
            *digit = sign * (magnitude % base);
            magnitude /= base;
        }
    }
    digits
}

/// The closed terms a row is written with: the four choices of a level of
/// a table, `λc0 c1 c2 c3. ck`, and the fields of an entry, `λa s. a` to
/// add it and `λa s. s` to take it away.
struct Words {
    choices: [TermId; 4],
    add: TermId,
    subtract: TermId,
}

impl Words {
    fn new(store: &mut TermStore) -> Self {
        let choices = [3, 2, 1, 0].map(|index| {
            let mut term = store.var(Index::new(index));
            for _ in 0..4 {
                term = store.abs(term);
            }
            term
        });
        let [add, subtract] = fields(store);
        Self { choices, add, subtract }
    }
}

/// The fields of an entry: `λa s. a`, which adds it, and `λa s. s`,
/// which takes it away.
pub(super) fn fields(store: &mut TermStore) -> [TermId; 2] {
    [1, 0].map(|index| {
        let body = store.var(Index::new(index));
        let inner = store.abs(body);
        store.abs(inner)
    })
}

/// `λt a0 … a(N−1) k. k e0 … e(N−1)` for the digits `digits` of a weight.
fn write_weight<const D: usize, const N: usize>(
    digits: [i64; N],
    words: &Words,
    store: &mut TermStore,
) -> TermId {
    let count = u32::try_from(N).expect("a row of lookups has at most 31 digits");
    let mut body = store.var(Index::ZERO);
    for (position, &digit) in (0_u32..).zip(&digits) {
        let accumulator = store.var(Index::new(count - position));
        let entry = if digit == 0 {
            accumulator
        } else {
            let magnitude = digit.unsigned_abs();
            let mut path = store.var(Index::new(count + 1));
            for level in (0..D).rev() {
                let choice =
                    usize::try_from((magnitude >> (2 * level)) & 3).expect("a choice of four");
                path = store.app(path, words.choices[choice]);
            }
            let field = if digit > 0 { words.add } else { words.subtract };
            let leaf = store.app(path, field);
            store.app(leaf, accumulator)
        };
        body = store.app(body, entry);
    }
    for _ in 0..N + 2 {
        body = store.abs(body);
    }
    body
}

/// `λt a0 … a(N−1) k f. f a0 … a(N−1)`.
fn write_end<const N: usize>(store: &mut TermStore) -> TermId {
    let count = u32::try_from(N).expect("a row of lookups has at most 31 digits");
    let mut body = store.var(Index::ZERO);
    for position in 0..count {
        let accumulator = store.var(Index::new(count + 1 - position));
        body = store.app(body, accumulator);
    }
    for _ in 0..N + 3 {
        body = store.abs(body);
    }
    body
}

/// A row is `λs. s w1 … wn end`, every weight written once a row however
/// often it occurs: see [`LookupRow`].
///
/// [`decode`](Encoding::decode) reads every split of a weight into digits
/// that fit a table, not only the one `encode` writes, since the row
/// that reads them adds the same.
///
/// # Panics
///
/// [`encode`](Encoding::encode) panics if a weight's magnitude is more than
/// 4^(D·N) − 1, which no row of lookups into tables of depth `D` by `N`
/// digits holds.
impl<const D: usize, const N: usize> Encoding for LookupRow<D, N> {
    fn encode(value: &Vec<Integer>, store: &mut TermStore) -> Typed<Self> {
        write_row(value, store)
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Vec<Integer>, DecodeError> {
        let wrong = |found, at| DecodeError::new(Self::signature(), found, at);
        let (binders, body) = binders(store, term, 1);
        if binders != 1 {
            return Err(wrong(Found::Binders { expected: 1, found: binders }, term));
        }
        let mut arguments =
            spine(store, body, Index::ZERO).ok_or_else(|| wrong(Found::Body, term))?;
        let end = arguments.pop().ok_or_else(|| wrong(Found::Body, term))?;
        let mut weights = Vec::with_capacity(arguments.len());
        for (position, &weight) in arguments.iter().enumerate() {
            let read = read_weight::<D, N>(store, weight)
                .map_err(|found| wrong(found, weight).within(DecodeStep::Element(position)))?;
            weights.push(Integer::from(read));
        }
        if !is_end::<N>(store, end) {
            return Err(wrong(Found::Body, end).within(DecodeStep::Element(weights.len())));
        }
        Ok(weights)
    }
}

/// The row of `weights`: see [`LookupRow`]. A weight that occurs again
/// is written once.
///
/// # Panics
///
/// Panics if a weight's magnitude is more than 4^(D·N) − 1.
pub(crate) fn write_row<const D: usize, const N: usize>(
    weights: &[Integer],
    store: &mut TermStore,
) -> Typed<LookupRow<D, N>> {
    let words = Words::new(store);
    let mut written: HashMap<i64, TermId> = HashMap::new();
    let terms: Vec<TermId> = weights
        .iter()
        .map(|weight| {
            let weight = held_weight::<D, N>(weight);
            *written
                .entry(weight)
                .or_insert_with(|| write_weight::<D, N>(digits::<D, N>(weight), &words, store))
        })
        .collect();
    Typed::assume(write_row_of_weights::<N>(&terms, store))
}

/// The term of one weight of a row, `λt a0 … a(N−1) k. k e0 … e(N−1)`.
///
/// # Panics
///
/// Panics if the weight's magnitude is more than 4^(D·N) − 1.
pub(crate) fn write_one_weight<const D: usize, const N: usize>(
    weight: &Integer,
    store: &mut TermStore,
) -> TermId {
    let weight = held_weight::<D, N>(weight);
    let words = Words::new(store);
    write_weight::<D, N>(digits::<D, N>(weight), &words, store)
}

/// The row `λs. s w1 … wn end` of the terms of its weights, `weights`, of
/// `N` digits each: a node a weight and two more on top of them and of the
/// end.
pub(crate) fn write_row_of_weights<const N: usize>(
    weights: &[TermId],
    store: &mut TermStore,
) -> TermId {
    let mut body = store.var(Index::ZERO);
    for &weight in weights {
        body = store.app(body, weight);
    }
    let end = write_end::<N>(store);
    let body = store.app(body, end);
    store.abs(body)
}

/// `weight` as a machine integer, if a row of lookups into tables of depth
/// `D` by `N` digits holds it.
///
/// # Panics
///
/// Panics if it does not.
fn held_weight<const D: usize, const N: usize>(weight: &Integer) -> i64 {
    let maximum = maximum_weight::<D, N>();
    i64::try_from(weight).ok().filter(|weight| weight.abs() <= maximum).unwrap_or_else(|| {
        panic!(
            "a weight of {weight} is more than the {maximum} a row of {} holds",
            LookupRow::<D, N>::signature()
        )
    })
}

/// How many abstractions `term` starts with, up to `most`, and what is
/// under them.
pub(super) fn binders(store: &TermStore, term: TermId, most: u32) -> (u32, TermId) {
    let (mut count, mut body) = (0, term);
    while count < most + 1 {
        match store.node(body) {
            Node::Abs(inner) => {
                count += 1;
                body = inner;
            }
            Node::Var(_) | Node::App(..) => break,
        }
    }
    (count, body)
}

/// The arguments of `head` in the application `term`, in order, if its
/// head is the variable `head`.
pub(super) fn spine(store: &TermStore, term: TermId, head: Index) -> Option<Vec<TermId>> {
    let mut arguments = Vec::new();
    let mut function = term;
    while let Node::App(applied, argument) = store.node(function) {
        arguments.push(argument);
        function = applied;
    }
    arguments.reverse();
    (store.node(function) == Node::Var(head)).then_some(arguments)
}

/// The weight `term` stands for, written as digits that each fit a table.
fn read_weight<const D: usize, const N: usize>(
    store: &TermStore,
    term: TermId,
) -> Result<i64, Found> {
    let count = u32::try_from(N).expect("a row of lookups has at most 31 digits");
    let expected = count + 2;
    let (found, body) = binders(store, term, expected);
    if found != expected {
        return Err(Found::Binders { expected, found });
    }
    let entries =
        spine(store, body, Index::ZERO).filter(|entries| entries.len() == N).ok_or(Found::Body)?;
    let base = 1_i64 << (2 * D);
    let mut weight = 0;
    for (position, &entry) in (0..count).zip(&entries).rev() {
        let digit =
            read_digit::<D>(store, entry, Index::new(count - position), Index::new(count + 1))
                .ok_or(Found::Body)?;
        weight = weight * base + digit;
    }
    Ok(weight)
}

/// The digit of the entry `term`: `accumulator` for zero, or
/// `table c1 … cD f accumulator`.
fn read_digit<const D: usize>(
    store: &TermStore,
    term: TermId,
    accumulator: Index,
    table: Index,
) -> Option<i64> {
    if store.node(term) == Node::Var(accumulator) {
        return Some(0);
    }
    let arguments = spine(store, term, table)?;
    let [choices @ .., field, last] = &arguments[..] else {
        return None;
    };
    if choices.len() != D || store.node(*last) != Node::Var(accumulator) {
        return None;
    }
    let mut magnitude = 0;
    for &choice in choices {
        magnitude = magnitude * 4 + read_choice(store, choice)?;
    }
    match read_field(store, *field)? {
        true => Some(magnitude),
        false => Some(-magnitude),
    }
}

/// `k` for the choice `λc0 c1 c2 c3. ck`.
fn read_choice(store: &TermStore, term: TermId) -> Option<i64> {
    match binders(store, term, 4) {
        (4, body) => match store.node(body) {
            Node::Var(index) if index.get() < 4 => Some(3 - i64::from(index.get())),
            Node::Var(_) | Node::Abs(_) | Node::App(..) => None,
        },
        _ => None,
    }
}

/// Whether the field `term` adds (`λa s. a`) or takes away (`λa s. s`).
pub(super) fn read_field(store: &TermStore, term: TermId) -> Option<bool> {
    match binders(store, term, 2) {
        (2, body) => match store.node(body) {
            Node::Var(index) if index.get() == 1 => Some(true),
            Node::Var(index) if index.get() == 0 => Some(false),
            Node::Var(_) | Node::Abs(_) | Node::App(..) => None,
        },
        _ => None,
    }
}

/// Whether `term` is the end of a row of `N` digits.
fn is_end<const N: usize>(store: &TermStore, term: TermId) -> bool {
    let count = u32::try_from(N).expect("a row of lookups has at most 31 digits");
    let (found, body) = binders(store, term, count + 3);
    found == count + 3
        && spine(store, body, Index::ZERO).is_some_and(|accumulators| {
            (0_u32..).zip(&accumulators).all(|(position, &accumulator)| {
                store.node(accumulator) == Node::Var(Index::new(count + 1 - position))
            }) && accumulators.len() == N
        })
}
