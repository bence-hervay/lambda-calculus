//! Rows of ternary blocks: the text of `accumulator_ternary_four_rows` and
//! `accumulator_ternary_five_rows`.
//!
//! Every block of `K` activations keeps a table of its 3ᴷ sums with the
//! signs of a pattern, and a row is written natively, every block of `K`
//! ternary weights as the path of its pattern into the table of its block
//! of activations ([`TernaryRow`](crate::TernaryRow)): nothing of a row is
//! compiled as beta-steps, and a block of weights is one addition of an
//! entry. The row is the same whatever `K`; the preparation is written
//! here for every size of block the library has.

use std::fmt::Write;

/// The sizes of block the library defines, each with the word its names
/// carry.
pub(super) const BLOCKS: [(usize, &str); 2] = [(4, "four"), (5, "five")];

/// What every size of block shares: a level of a table, the entry of a
/// sum, the walk of a row along the blocks of a vector and the row.
const SHARED: &str = "
-- Rows of ternary blocks: a vector is prepared in blocks of K activations,
-- the last padded with zeros, each with a table of its sums with the signs
-- of a pattern, K choices of three deep (−1, 0 and 1 for each activation of
-- the block in turn), each entry staged for adding and built the first time
-- a row asks for it. A row is written natively as λs. s b1 … bm end: a
-- block of K weights is λT acc k. k (T c1 … cK f acc), the path of its
-- pattern made canonical, its first weight that is not zero 1, and the field
-- f that adds the entry or takes it away to give the sign back; a block of
-- zeros is λT acc k. k acc; the end is λT acc k f. f acc r, r the zeros the
-- last block is padded with, which the finish drops. Nothing of a row is
-- compiled, and the row is the same for every size of block.
_ternary_choice = λc0 c1 c2. λc. c c0 c1 c2
_ternary_nothing = λf. f (λx. x) (λx. x)
_ternary_entry = λa. accumulator_value a _ternary_nothing
    (λm. _stage (_from_natural m)) (λm. _staged_negated (_from_natural m))
_ternary_step = fix (λself cells acc w. cells (λT rest. w T acc (self rest)))
_ternary_finish = λacc padding. accumulator_value acc
accumulator_ternary_row = λrow p. row (_ternary_step p _positive_end) _ternary_finish
";

/// The definitions for blocks of `size`, whose names carry `word`.
fn block(text: &mut String, size: usize, word: &str) {
    let prefix = format!("_ternary_{word}");
    let _ = writeln!(text, "\n-- Blocks of {word}.");
    // The table: level i chooses the sign of the i-th activation of the
    // block, on the sum M of those before it, from the empty sum.
    let mut inner = String::from("n1 _positive_end");
    for i in 1..=size {
        let next = i + 1;
        inner = format!(
            "(λn{i}. {inner}) (λM. _ternary_choice (n{next} (s{i} M)) (n{next} M) (n{next} (a{i} M)))"
        );
    }
    let fields: Vec<String> = (1..=size).map(|i| format!("a{i} s{i}")).collect();
    let fields = fields.join(" ");
    let _ = writeln!(text, "{prefix}_table = λ{fields}. (λn{}. {inner}) _ternary_entry", size + 1);
    // The table of a block of no activations, at every level.
    let _ = writeln!(text, "{prefix}_nothing{} = _ternary_nothing", size + 1);
    for level in (1..=size).rev() {
        let below = format!("{prefix}_nothing{}", level + 1);
        let _ = writeln!(text, "{prefix}_nothing{level} = λc. c {below} {below} {below}");
    }
    let _ = writeln!(text, "{prefix}_zeros = fix (λz. λc. c {prefix}_nothing1 z)");
    // A cell of a vector of tables, λc. c table rest, from the prepared
    // activations of a block.
    let prepared: Vec<String> = (1..=size).map(|i| format!("p{i}")).collect();
    let mut table = format!("{prefix}_table {fields}");
    for i in (1..=size).rev() {
        table = format!("p{i} (λa{i} s{i} e{i}. {table})");
    }
    let _ = writeln!(
        text,
        "{prefix}_cell = λ{} rest. (λT. λc. c T rest) ({table})",
        prepared.join(" ")
    );
    // The vector in blocks, the last padded with zeros and followed by the
    // tables of nothing, which a longer row reads.
    let activation = |i: usize| format!("(accumulator_prepare x{i})");
    let mut read = format!(
        "{prefix}_cell {} (self r{size})",
        (1..=size).map(activation).collect::<Vec<_>>().join(" ")
    );
    for i in (2..=size).rev() {
        let short: Vec<String> = (1..i)
            .map(activation)
            .chain((i..=size).map(|_| String::from("_prepared_zero")))
            .collect();
        read = format!(
            "r{} ({prefix}_cell {} {prefix}_zeros) (λx{i} r{i}. {read})",
            i - 1,
            short.join(" ")
        );
    }
    let _ = writeln!(
        text,
        "accumulator_ternary_{word}_vector = fix (λself v. v {prefix}_zeros (λx1 r1. {read}))"
    );
    let _ = writeln!(
        text,
        "accumulator_ternary_{word}_rows = λm. (λrows v. (λp. map (λr. r p) rows) \
         (accumulator_ternary_{word}_vector v))\n    (map accumulator_ternary_row m)"
    );
}

/// Writes the rows of ternary blocks of every size the library has.
pub(super) fn ternary_rows(text: &mut String) {
    text.push_str(SHARED);
    for (size, word) in BLOCKS {
        block(text, size, word);
    }
}
