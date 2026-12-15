//! The term of a display as the design defines it, on trees.
//!
//! Plain recursion over [`TermTree`]s, with nothing shared: for displays of
//! a few pixels and a cycle or two, whose rods are tens of binders high.

use lambda_term::TermTree;

use super::super::grid::Position;
use super::bits::Bits;

/// `R(h, b) = λx₀ … x_{h−1}. x_b`.
fn rod(height: u32, binder: u32) -> TermTree {
    (0..height).fold(TermTree::var(height - 1 - binder), |body, _| TermTree::abs(body))
}

/// `Bal(t₁, …, tₙ)`: `Bal` of the first `⌊n/2⌋` applied to `Bal` of the
/// rest; one term is itself.
fn balanced(mut terms: Vec<TermTree>) -> TermTree {
    if terms.len() == 1 {
        return terms.pop().expect("one term");
    }
    let rest = terms.split_off(terms.len() / 2);
    TermTree::app(balanced(terms), balanced(rest))
}

/// The term of `bits`, `λd. Bal(C₁, …, C_N) Bal(d, …, d)` with `G` of the
/// `d`s: each column's maximal runs of lit rows `[a, z)`, from the top, are
/// the slots `A = R(L, aD/2)`, `B = R(zD/2, aD/2)`, filled up to `Q` with
/// `A = B = Z = R(L, L − 1)`; the column's cycle is
/// `C = d A₁ B₁ … A_Q B_Q`; and each column's cycle is repeated `S` times,
/// the columns in order.
#[must_use]
pub fn term(bits: &Bits) -> TermTree {
    let layout = bits.layout();
    let shape = layout.shape();
    let (half, long) = (layout.pixel_side().0 / 2, layout.rod_height().0);
    let d = || TermTree::var(0);
    let mut cycles = Vec::new();
    for column in 0..shape.columns {
        let rows: Vec<bool> =
            (0..shape.rows).map(|row| bits.get(Position { column, row })).collect();
        let mut rods = Vec::new();
        let mut row = 0;
        while row < shape.rows {
            if !rows[row as usize] {
                row += 1;
                continue;
            }
            let top = row;
            while row < shape.rows && rows[row as usize] {
                row += 1;
            }
            rods.push(rod(long, top * half));
            rods.push(rod(row * half, top * half));
        }
        while rods.len() < 2 * layout.intervals().0 as usize {
            rods.push(rod(long, long - 1));
        }
        let cycle = rods.into_iter().fold(d(), TermTree::app);
        for _ in 0..layout.cycles().get() {
            cycles.push(cycle.clone());
        }
    }
    let padding = balanced(vec![d(); layout.padding().0 as usize]);
    TermTree::abs(TermTree::app(balanced(cycles), padding))
}
