//! Values written as terms, the way the library writes integers and
//! lists: many small nodes that differ only a little.

use crate::{Index, TermId, TermStore};

/// `λh₀ … hₖ₋₁. hᵢ field₀ field₁ …`, the Scott constructor `alternative` of
/// `count`, applied to `fields`, as the library builds its values.
fn construct(store: &mut TermStore, count: u32, alternative: u32, fields: &[TermId]) -> TermId {
    let handler = store.var(Index::new(count - 1 - alternative));
    let body = store.app_many(handler, fields.iter().copied());
    store.abs_many(count, body)
}

/// The binary numeral of `magnitude`, least significant bit outermost:
/// `λe z o. o (λe z o. z (… λe z o. e))`.
fn binary(store: &mut TermStore, magnitude: u64) -> TermId {
    let mut numeral = construct(store, 3, 0, &[]);
    for bit in (0..u64::BITS - magnitude.leading_zeros()).rev() {
        let alternative = if magnitude >> bit & 1 == 1 { 2 } else { 1 };
        numeral = construct(store, 3, alternative, &[numeral]);
    }
    numeral
}

/// An integer in sign and magnitude: `λz p n. z`, `λz p n. p m` or
/// `λz p n. n m`.
fn signed(store: &mut TermStore, value: i64) -> TermId {
    match value {
        0 => construct(store, 3, 0, &[]),
        positive if positive > 0 => {
            let magnitude = binary(store, value.unsigned_abs());
            construct(store, 3, 1, &[magnitude])
        }
        _ => {
            let magnitude = binary(store, value.unsigned_abs());
            construct(store, 3, 2, &[magnitude])
        }
    }
}

/// The list of `elements`: `λn c. c e₀ (λn c. c e₁ (… λn c. n))`.
fn list(store: &mut TermStore, elements: &[TermId]) -> TermId {
    let mut list = construct(store, 2, 0, &[]);
    for &element in elements.iter().rev() {
        list = construct(store, 2, 1, &[element, list]);
    }
    list
}

/// Writes `count` integers into `store`, in lists of `width`, the way a
/// run of a model writes the vectors it passes from one component to the
/// next: integers in sign and magnitude, of up to `bits` bits, drawn by a
/// fixed generator from `seed`. Returns the lists.
///
/// Integers share the numerals of their most significant bits, and lists
/// share nothing, so most nodes are new: an application of a variable of
/// a small index to a node built just before, or an abstraction over one.
pub fn encoded_values(
    store: &mut TermStore,
    count: usize,
    width: usize,
    bits: u32,
    seed: u64,
) -> Vec<TermId> {
    let mut state = seed | 1;
    let mut next = move || {
        // xorshift64*: enough to scatter the values, and the same every run.
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    let mut lists = Vec::new();
    let mut elements = Vec::with_capacity(width);
    for _ in 0..count.div_ceil(width) {
        elements.clear();
        for _ in 0..width {
            let random = next();
            let size = (random % u64::from(bits + 1)) as u32;
            let magnitude = (random >> 8) & ((1_u64 << size) - 1);
            let value = if random >> 63 == 1 { -(magnitude as i64) } else { magnitude as i64 };
            elements.push(signed(store, value));
        }
        lists.push(list(store, &elements));
    }
    lists
}
