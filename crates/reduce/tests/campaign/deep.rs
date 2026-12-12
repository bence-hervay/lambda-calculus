//! Terms whose closures reach across more than 63 binders.
//!
//! The machine records the free variables of each instruction exactly below
//! index 63 and as one bit for 63 and beyond, and a collection keeps of an
//! environment only the bindings the code can look up. A binding wrongly
//! judged unreachable shows up only on terms that bind more than 63
//! variables at once and use them on both sides of that line, from code
//! that is suspended or captured when a collection comes. These terms are
//! made for that: runs of 60 to 67 binders, functions of as many arguments
//! applied to all of them, and variables chosen around index 63.

use lambda_term::{Index, TermId, TermStore};

use super::choices::Choices;

/// The indices a variable is drawn from, where the binders allow: the
/// first few, and both sides of 63 and of the other powers of two.
const INDICES: [u32; 18] = [0, 1, 2, 3, 30, 31, 32, 33, 61, 62, 63, 64, 65, 66, 67, 100, 127, 128];

/// How many arguments a function takes at once.
const ARITIES: [u32; 8] = [1, 2, 3, 62, 63, 64, 65, 66];

/// How much a term may contain, in constructions: it bounds the decoder's
/// recursion, and so the host stack it needs.
pub const BUDGET: u32 = 24;

/// Decodes a closed term from `bytes`.
pub fn term(bytes: &[u8], store: &mut TermStore) -> TermId {
    let mut decoder = Decoder { choices: Choices::new(bytes), store };
    decoder.term(0, BUDGET)
}

struct Decoder<'bytes, 'store> {
    choices: Choices<'bytes>,
    store: &'store mut TermStore,
}

impl Decoder<'_, '_> {
    /// A term under `depth` binders, with at most `budget` constructions.
    fn term(&mut self, depth: u32, budget: u32) -> TermId {
        if budget == 0 {
            return self.leaf(depth);
        }
        let rest = budget - 1;
        match self.choices.below(7) {
            0 => self.leaf(depth),
            1 => {
                let body = self.term(depth + 1, rest);
                self.store.abs(body)
            }
            2 => {
                // A run of binders, to take what is under it past index 63.
                let binders = 60 + self.choices.below(8) as u32;
                let body = self.term(depth + binders, rest);
                self.store.abs_many(binders, body)
            }
            3 => {
                let function = self.term(depth, rest / 2);
                let argument = self.term(depth, rest - rest / 2);
                self.store.app(function, argument)
            }
            4 => {
                // A function of many arguments applied to all of them: every
                // beta-step adds a binding to one environment.
                let arity = self.choices.pick(&ARITIES);
                let body = self.term(depth + arity, rest / 2);
                let function = self.store.abs_many(arity, body);
                let mut arguments = Vec::with_capacity(arity as usize);
                let mut left = rest - rest / 2;
                for _ in 0..arity {
                    let size = if left > 0 && self.choices.below(4) == 0 { 1 } else { 0 };
                    left -= size;
                    arguments.push(self.term(depth, size));
                }
                self.store.app_many(function, arguments)
            }
            5 => {
                // A closure used twice, the second time on what the first
                // made: λf. f (f x) applied to it.
                let inner = self.leaf(depth + 1);
                let once = self.store.var(Index::ZERO);
                let applied = self.store.app(once, inner);
                let twice = self.store.app(once, applied);
                let function = self.store.abs(twice);
                let argument = self.term(depth, rest);
                self.store.app(function, argument)
            }
            _ => {
                // An argument that stays suspended under a run of binders
                // until the body asks for it.
                let binders = 60 + self.choices.below(8) as u32;
                let argument = self.term(depth + binders, rest / 2);
                let body = self.term(depth + binders + 1, rest - rest / 2);
                let function = self.store.abs(body);
                let redex = self.store.app(function, argument);
                self.store.abs_many(binders, redex)
            }
        }
    }

    /// A variable bound `depth` binders out at most, or the identity where
    /// there is none.
    fn leaf(&mut self, depth: u32) -> TermId {
        if depth == 0 {
            let variable = self.store.var(Index::ZERO);
            return self.store.abs(variable);
        }
        let mut reachable: Vec<u32> = INDICES.into_iter().filter(|&index| index < depth).collect();
        reachable.push(depth - 1);
        let index = self.choices.pick(&reachable);
        self.store.var(Index::new(index))
    }
}
