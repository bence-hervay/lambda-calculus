//! Rows written for blocks of ternary weights: every block of weights as
//! the path of its pattern into the table of its block of activations.

use std::collections::HashMap;

use lambda_term::{Index, Node, TermId, TermStore};

use super::Encoding;
use super::error::{DecodeError, DecodeStep, Found};
use super::lookup::{binders, fields, read_field, spine};
use crate::number::Integer;
use crate::typed::number::Church;
use crate::typed::{TermType, TernaryRow, Typed};

/// A ternary weight: −1, 0 or 1.
type Trit = i8;

/// The most weights a block holds: a table of a block has 3ᴷ entries.
const MOST: usize = 12;

/// The closed terms a row is written with: the three choices of a level
/// of a table, `λc0 c1 c2. cj` for the weights −1, 0 and 1, and the fields
/// of an entry, `λa s. a` to add it and `λa s. s` to take it away.
struct Words {
    choices: [TermId; 3],
    add: TermId,
    subtract: TermId,
}

impl Words {
    fn new(store: &mut TermStore) -> Self {
        let choices = [2, 1, 0].map(|index| {
            let mut term = store.var(Index::new(index));
            for _ in 0..3 {
                term = store.abs(term);
            }
            term
        });
        let [add, subtract] = fields(store);
        Self { choices, add, subtract }
    }

    /// The choice of `trit`.
    fn choice(&self, trit: Trit) -> TermId {
        self.choices[usize::try_from(trit + 1).expect("a trit is −1, 0 or 1")]
    }

    /// The trit whose choice is `term`, a term of the store the words are
    /// in, if it is one.
    fn trit(&self, term: TermId) -> Option<Trit> {
        let position = self.choices.iter().position(|&choice| choice == term)?;
        Some(i8::try_from(position).expect("one of three") - 1)
    }
}

/// `weight` as a trit, if a row of ternary blocks of `K` holds it.
///
/// # Panics
///
/// Panics if it does not.
fn held_trit<const K: usize>(weight: &Integer) -> Trit {
    let trit = i64::try_from(weight).ok().filter(|weight| weight.abs() <= 1);
    trit.and_then(|trit| i8::try_from(trit).ok()).unwrap_or_else(|| {
        panic!(
            "a weight of {weight} is more than the 1 a row of {} holds",
            TernaryRow::<K>::signature()
        )
    })
}

/// `λT acc k. k (T c1 … cK f acc)` for the block of weights `pattern`,
/// made canonical, so that its first weight that is not zero is 1 and the
/// field `f` gives the sign back; `λT acc k. k acc` for a block of zeros.
fn write_block<const K: usize>(
    pattern: &[Trit; K],
    words: &Words,
    store: &mut TermStore,
) -> TermId {
    let accumulator = store.var(Index::new(1));
    let entry = match pattern.iter().find(|&&trit| trit != 0) {
        None => accumulator,
        Some(&first) => {
            let mut path = store.var(Index::new(2));
            for &trit in pattern {
                path = store.app(path, words.choice(trit * first));
            }
            let field = if first > 0 { words.add } else { words.subtract };
            let leaf = store.app(path, field);
            store.app(leaf, accumulator)
        }
    };
    let continuation = store.var(Index::ZERO);
    let mut body = store.app(continuation, entry);
    for _ in 0..3 {
        body = store.abs(body);
    }
    body
}

/// `λT acc k f. f acc r`, the end of a row whose last block is padded with
/// `r` zeros, a Church numeral.
fn write_end(padding: usize, store: &mut TermStore) -> TermId {
    let padding = u64::try_from(padding).expect("a block is short");
    let numeral = Church::encode(&padding, store).term();
    let finish = store.var(Index::ZERO);
    let accumulator = store.var(Index::new(2));
    let applied = store.app(finish, accumulator);
    let mut body = store.app(applied, numeral);
    for _ in 0..4 {
        body = store.abs(body);
    }
    body
}

/// The row `λs. s b1 … bm end` of `trits` in blocks of `K`, the last
/// padded with zeros, every distinct block written once.
fn write_trits<const K: usize>(trits: &[Trit], words: &Words, store: &mut TermStore) -> TermId {
    const {
        assert!(K >= 1 && K <= MOST, "a block of ternary weights has from 1 to 12 weights");
    };
    let mut written: HashMap<[Trit; K], TermId> = HashMap::new();
    let mut body = store.var(Index::ZERO);
    for chunk in trits.chunks(K) {
        let mut pattern = [0; K];
        pattern[..chunk.len()].copy_from_slice(chunk);
        let block =
            *written.entry(pattern).or_insert_with(|| write_block::<K>(&pattern, words, store));
        body = store.app(body, block);
    }
    let end = write_end(trits.len().next_multiple_of(K) - trits.len(), store);
    let body = store.app(body, end);
    store.abs(body)
}

/// The row of `weights`: see [`TernaryRow`].
///
/// # Panics
///
/// Panics if a weight is not −1, 0 or 1.
pub(crate) fn write_row<const K: usize>(
    weights: &[Integer],
    store: &mut TermStore,
) -> Typed<TernaryRow<K>> {
    let trits: Vec<Trit> = weights.iter().map(held_trit::<K>).collect();
    let words = Words::new(store);
    Typed::assume(write_trits::<K>(&trits, &words, store))
}

/// The term of one weight of a row of ternary blocks: its choice of a
/// level of a table, `λc0 c1 c2. cj` for the weights −1, 0 and 1.
///
/// # Panics
///
/// Panics if the weight is not −1, 0 or 1.
pub(crate) fn write_one_trit<const K: usize>(weight: &Integer, store: &mut TermStore) -> TermId {
    let trit = held_trit::<K>(weight);
    Words::new(store).choice(trit)
}

/// The row of the weights whose terms, each [one weight's](write_one_trit),
/// are `weights`, in blocks of `K`.
///
/// # Panics
///
/// Panics if a term is not the choice of a weight.
pub(crate) fn write_row_of_trits<const K: usize>(
    weights: &[TermId],
    store: &mut TermStore,
) -> TermId {
    let words = Words::new(store);
    let trits: Vec<Trit> = weights
        .iter()
        .map(|&weight| {
            words.trit(weight).expect("a weight of a ternary row is the choice of −1, 0 or 1")
        })
        .collect();
    write_trits::<K>(&trits, &words, store)
}

/// A row is `λs. s b1 … bm end`, every distinct block written once a row
/// however often it occurs: see [`TernaryRow`].
///
/// [`decode`](Encoding::decode) reads every block whose path names one
/// entry of the table, the ones `encode` does not write too, since the row
/// that reads them adds the same: a pattern whose first weight that is not
/// zero is −1, with the field that undoes it, and a block of zeros through
/// the table.
///
/// # Panics
///
/// [`encode`](Encoding::encode) panics if a weight is not −1, 0 or 1.
impl<const K: usize> Encoding for TernaryRow<K> {
    fn encode(value: &Vec<Integer>, store: &mut TermStore) -> Typed<Self> {
        write_row(value, store)
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Vec<Integer>, DecodeError> {
        let wrong = |found, at| DecodeError::new(Self::signature(), found, at);
        let (binders, body) = binders(store, term, 1);
        if binders != 1 {
            return Err(wrong(Found::Binders { expected: 1, found: binders }, term));
        }
        let mut blocks = spine(store, body, Index::ZERO).ok_or_else(|| wrong(Found::Body, term))?;
        let end = blocks.pop().ok_or_else(|| wrong(Found::Body, term))?;
        let mut weights = Vec::with_capacity(blocks.len() * K);
        for (position, &block) in blocks.iter().enumerate() {
            let pattern = read_block::<K>(store, block)
                .map_err(|found| wrong(found, block).within(DecodeStep::Element(position)))?;
            weights.extend(pattern.map(|trit| Integer::from(i64::from(trit))));
        }
        let kept = read_end(store, end)
            .filter(|&padding| padding < K && padding <= weights.len())
            .map(|padding| weights.len() - padding)
            .filter(|&kept| weights[kept..].iter().all(Integer::is_zero))
            .ok_or_else(|| wrong(Found::Body, end).within(DecodeStep::Element(blocks.len())))?;
        weights.truncate(kept);
        Ok(weights)
    }
}

/// The weights of the block `term`.
fn read_block<const K: usize>(store: &TermStore, term: TermId) -> Result<[Trit; K], Found> {
    let (found, body) = binders(store, term, 3);
    if found != 3 {
        return Err(Found::Binders { expected: 3, found });
    }
    let entries = spine(store, body, Index::ZERO).ok_or(Found::Body)?;
    let [entry] = entries[..] else {
        return Err(Found::Body);
    };
    let accumulator = Node::Var(Index::new(1));
    if store.node(entry) == accumulator {
        return Ok([0; K]);
    }
    let arguments = spine(store, entry, Index::new(2)).ok_or(Found::Body)?;
    let [choices @ .., field, last] = &arguments[..] else {
        return Err(Found::Body);
    };
    if choices.len() != K || store.node(*last) != accumulator {
        return Err(Found::Body);
    }
    let sign = if read_field(store, *field).ok_or(Found::Body)? { 1 } else { -1 };
    let mut pattern = [0; K];
    for (trit, &choice) in pattern.iter_mut().zip(choices) {
        *trit = sign * read_trit(store, choice).ok_or(Found::Body)?;
    }
    Ok(pattern)
}

/// The trit of the choice `λc0 c1 c2. cj`: −1, 0 or 1.
fn read_trit(store: &TermStore, term: TermId) -> Option<Trit> {
    match binders(store, term, 3) {
        (3, body) => match store.node(body) {
            Node::Var(index) if index.get() < 3 => {
                Some(1 - i8::try_from(index.get()).expect("below three"))
            }
            Node::Var(_) | Node::Abs(_) | Node::App(..) => None,
        },
        _ => None,
    }
}

/// The zeros the last block is padded with, if `term` is the end of a row.
fn read_end(store: &TermStore, term: TermId) -> Option<usize> {
    let (4, body) = binders(store, term, 4) else {
        return None;
    };
    let arguments = spine(store, body, Index::ZERO)?;
    let [accumulator, padding] = arguments[..] else {
        return None;
    };
    if store.node(accumulator) != Node::Var(Index::new(2)) {
        return None;
    }
    let padding = Church::decode(store, padding).ok()?;
    usize::try_from(padding).ok()
}
