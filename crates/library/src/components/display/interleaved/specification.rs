//! The term of a display as the design defines it, on trees.
//!
//! Plain recursion over [`TermTree`]s, with nothing shared: for displays of
//! a few pixels and a cycle or two, whose rods are tens of binders high.

use lambda_term::TermTree;

use super::bits::Bits;
use super::layout::Form;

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

/// The term of `bits`.
///
/// For a picture, `𝒯 = Bal(P₁, …, P_N) Bal(I, …, I)`, `G` identities,
/// where each column's maximal runs of lit rows `[a, z)` are the pairs
/// `P[a, z) = R(zD/2, aD/2) R(L, aD/2)`, filled up to `Q` with
/// `U = R(L, L − 1) R(L, L − 1)`, the `Q` pairs repeated `S` times, the
/// columns in order. For a value, `λd. Bal(…) Bal(d, …, d)`, `G + 1` of
/// them, with each pair `d R(L, b) R(e, b)` and `U = d R(L, L−1) R(L, L−1)`.
#[must_use]
pub fn term(bits: &Bits) -> TermTree {
    let layout = bits.layout();
    let (shape, form) = (layout.shape(), layout.form());
    let (half, long) = (layout.pixel_side().0 / 2, layout.rod_height().0);
    let pair = |first: TermTree, second: TermTree| match form {
        Form::Picture => TermTree::app(first, second),
        Form::Value => TermTree::app(TermTree::app(TermTree::var(0), first), second),
    };
    let mut pairs = Vec::new();
    for column in 0..shape.columns {
        let mut cycle = Vec::new();
        let rows: Vec<bool> = (0..shape.rows)
            .map(|row| bits.get(super::super::grid::Position { column, row }))
            .collect();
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
            let (b, e) = (top * half, row * half);
            cycle.push(match form {
                Form::Picture => pair(rod(e, b), rod(long, b)),
                Form::Value => pair(rod(long, b), rod(e, b)),
            });
        }
        while cycle.len() < layout.intervals().0 as usize {
            cycle.push(pair(rod(long, long - 1), rod(long, long - 1)));
        }
        for _ in 0..layout.cycles().get() {
            pairs.extend(cycle.iter().cloned());
        }
    }
    let leaf = match form {
        Form::Picture => rod(1, 0),
        Form::Value => TermTree::var(0),
    };
    let display = TermTree::app(balanced(pairs), balanced(vec![leaf; layout.padding().0 as usize]));
    match form {
        Form::Picture => display,
        Form::Value => TermTree::abs(display),
    }
}
