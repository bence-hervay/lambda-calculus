//! The store as a tree of tuples.

use std::fmt;

use lambda_term::{Index, TermId, TermStore};

use super::{NoSuchVariable, StoreLayout, Variable, WrongNumberOfValues};

/// The most places a tuple of a [`TupleTree`] has. At least two.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Branching(usize);

impl Branching {
    /// The fewest places a tuple can have and still branch.
    pub const MIN: Self = Self(2);

    /// Four: the branching that reads and replaces a variable of a large
    /// store in the fewest beta-steps. A level costs one beta-step for the
    /// tuple and one for each of its places, so a tuple of `b` places costs
    /// `b + 1` and halves the variables left `log₂ b` times: `(b + 1) /
    /// log₂ b` a halving, which is least at three and four (2.52 and 2.5)
    /// and grows on either side (3 at two and at eight). Replacing a
    /// variable costs about twice as much a level and is least at four as
    /// well.
    pub const DEFAULT: Self = Self(4);

    /// The branching of `places` places.
    ///
    /// # Errors
    ///
    /// Fails if `places` is less than [`MIN`](Self::MIN).
    pub const fn new(places: usize) -> Result<Self, TooLittleBranching> {
        if places < Self::MIN.0 { Err(TooLittleBranching { places }) } else { Ok(Self(places)) }
    }

    /// The number of places.
    #[must_use]
    pub const fn places(self) -> usize {
        self.0
    }
}

/// A tuple tree was to branch fewer than two ways.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TooLittleBranching {
    /// The number of places asked for.
    pub places: usize,
}

impl fmt::Display for TooLittleBranching {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "a tuple of a store has at least {} places, not {}",
            Branching::MIN.0,
            self.places
        )
    }
}

impl std::error::Error for TooLittleBranching {}

/// A tuple tree would put more binders around a variable than a term can
/// count.
///
/// The setter of a variable is under three binders, for the value, the
/// store and the bottom tuple it writes out, and under one more for each
/// place of every tuple on the way down to the variable; the deepest index
/// it uses is one less. With the
/// [default branching](Branching::DEFAULT) that is at most 131 binders
/// however many variables there are, so only a very wide tuple reaches the
/// limit.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TooManyBinders {
    /// The number of variables asked for.
    pub variables: usize,
    /// The branching asked for.
    pub branching: Branching,
    /// The binders the setter of the first variable, the deepest one, would
    /// be under.
    pub binders: usize,
    /// The most binders a term can put around a variable: one more than
    /// [`Index::MAX`].
    pub maximum: usize,
}

impl fmt::Display for TooManyBinders {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "a store of {} variable(s) in tuples of up to {} places puts {} binders around a \
             variable, and a term can count no more than {}",
            self.variables, self.branching.0, self.binders, self.maximum
        )
    }
}

impl std::error::Error for TooManyBinders {}

/// The most binders a term of a tuple tree may put around a variable: one
/// more than the largest index.
fn maximum_binders() -> usize {
    usize::try_from(Index::MAX.get()).map_or(usize::MAX, |maximum| maximum.saturating_add(1))
}

/// The variables of a store in tuples of at most `branching` places, the
/// tuples in tuples, up to one tuple at the root.
///
/// A store of up to `branching` variables is one tuple `λs. s v₀ … vₙ₋₁`,
/// and a store of one variable is that variable's value. A larger store is
/// a tuple of subtrees: as many full subtrees of `branching^(d − 1)`
/// variables as fit, `d` being the depth the whole needs, and one subtree
/// of the rest. Every variable is at most `d` tuples down.
///
/// Reading a variable costs one beta-step for the getter, and at each tuple
/// on the way one for the tuple and one for each of its places:
/// `1 + d (b + 1)` for a full tree of branching `b`. Replacing it costs
/// `2 + d (2b + 1)`, and builds every tuple on the way again with a closed
/// constructor `λx₀ … xₙ₋₁ s. s x₀ … xₙ₋₁`, so that a new tuple holds its
/// fields and nothing of the scope it was made in.
///
/// A tree whose terms would put more binders around a variable than an
/// index can count is refused where it is made ([`TooManyBinders`]); only
/// a very wide tuple comes near.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TupleTree {
    variables: usize,
    branching: Branching,
}

/// One tuple on the way down to a variable: how many places it has and
/// which of them the way goes on in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Step {
    places: usize,
    place: usize,
}

impl TupleTree {
    /// A store of `variables` variables with the
    /// [default branching](Branching::DEFAULT). It never has too many
    /// binders: at most 131, around the first variable of a store of
    /// `usize::MAX` variables.
    #[must_use]
    pub const fn new(variables: usize) -> Self {
        Self { variables, branching: Branching::DEFAULT }
    }

    /// A store of `variables` variables in tuples of at most `branching`
    /// places.
    ///
    /// # Errors
    ///
    /// Fails if its terms would put more binders around a variable than an
    /// index can count.
    pub fn with_branching(variables: usize, branching: Branching) -> Result<Self, TooManyBinders> {
        let layout = Self { variables, branching };
        let (binders, maximum) = (layout.binders(), maximum_binders());
        if binders <= maximum {
            Ok(layout)
        } else {
            Err(TooManyBinders { variables, branching, binders, maximum })
        }
    }

    /// A store of `variables` variables in one tuple: what a tuple tree
    /// is with at least as many places as variables.
    ///
    /// # Errors
    ///
    /// Fails if the tuple has more places than an index can count.
    pub fn flat(variables: usize) -> Result<Self, TooManyBinders> {
        Self::with_branching(variables, Branching(variables.max(Branching::MIN.0)))
    }

    /// The binders the setter of the first variable is under: three (the
    /// value, the store and the bottom tuple written out), and the places
    /// of every tuple on the way down. The first variable is as
    /// deep as any, and its subtrees are full at every level, so no setter
    /// is under more. Counted without walking the tuples themselves, which
    /// for a flat store would be one for each variable.
    fn binders(&self) -> usize {
        let branching = self.branching.0;
        let mut binders = 3_usize;
        let mut variables = self.variables;
        while variables > 1 {
            if variables <= branching {
                binders = binders.saturating_add(variables);
                break;
            }
            let mut capacity = 1_usize;
            while capacity.saturating_mul(branching) < variables {
                capacity *= branching;
            }
            binders = binders.saturating_add(variables.div_ceil(capacity));
            variables = capacity;
        }
        binders
    }

    /// The branching.
    #[must_use]
    pub const fn branching(&self) -> Branching {
        self.branching
    }

    /// The number of tuples on the way down to the deepest variable.
    #[must_use]
    pub fn depth(&self) -> usize {
        let mut depth = 0;
        let mut capacity = 1_usize;
        while capacity < self.variables {
            capacity = capacity.saturating_mul(self.branching.0);
            depth += 1;
        }
        depth
    }

    /// How a subtree of `variables` variables is divided among the places
    /// of its tuple: the number of variables in each.
    fn division(&self, variables: usize) -> Vec<usize> {
        let branching = self.branching.0;
        if variables <= branching {
            return vec![1; variables];
        }
        let mut capacity = 1_usize;
        while capacity.saturating_mul(branching) < variables {
            capacity *= branching;
        }
        let mut division = Vec::new();
        let mut rest = variables;
        while rest > 0 {
            let part = rest.min(capacity);
            division.push(part);
            rest -= part;
        }
        division
    }

    /// The tuples on the way down to `variable`, from the root.
    fn path(&self, variable: Variable) -> Result<Vec<Step>, NoSuchVariable> {
        if variable.position() >= self.variables {
            return Err(NoSuchVariable { variable, variables: self.variables });
        }
        let mut path = Vec::new();
        let mut variables = self.variables;
        let mut position = variable.position();
        while variables > 1 {
            let division = self.division(variables);
            let mut start = 0;
            for (place, &part) in division.iter().enumerate() {
                if position < start + part {
                    path.push(Step { places: division.len(), place });
                    variables = part;
                    position -= start;
                    break;
                }
                start += part;
            }
        }
        Ok(path)
    }
}

/// `λx₀ … xₙ₋₁ s. s x₀ … xₙ₋₁`: the closed constructor of tuples of
/// `places` places.
fn constructor(places: usize, store: &mut TermStore) -> TermId {
    let tuple = store.var(Index::ZERO);
    let fields: Vec<TermId> = (0..places).map(|place| bound(places - place, store)).collect();
    let body = store.app_many(tuple, fields);
    store.abs_many(binders(places + 1), body)
}

/// The variable of the term `index` binders out.
fn bound(index: usize, store: &mut TermStore) -> TermId {
    let index = u32::try_from(index).ok().and_then(Index::try_new);
    store.var(index.expect("a tuple tree is made with no more binders than an index can count"))
}

/// A number of binders, as the store counts them.
fn binders(count: usize) -> u32 {
    u32::try_from(count).expect("a tuple tree is made with no more binders than an index can count")
}

impl StoreLayout for TupleTree {
    fn variables(&self) -> usize {
        self.variables
    }

    fn construct_terms(
        &self,
        values: &[TermId],
        store: &mut TermStore,
    ) -> Result<TermId, WrongNumberOfValues> {
        if values.len() != self.variables {
            return Err(WrongNumberOfValues { values: values.len(), variables: self.variables });
        }
        for &value in values {
            assert_eq!(store.free_depth(value).get(), 0, "a value of a store is a closed term");
        }
        // The tuples are built level by level from the bottom: a subtree of
        // one variable is its value, and the division of every subtree
        // into places is the same at every size.
        Ok(self.subtree(values, store))
    }

    fn getter(&self, variable: Variable, store: &mut TermStore) -> Result<TermId, NoSuchVariable> {
        let path = self.path(variable)?;
        // From the bottom: at each tuple, the selector `λx₀ … xₙ₋₁. x_i r`
        // that picks the place on the way and hands it the selector of the
        // level below, `r`; at the bottom the place itself.
        let mut selector: Option<TermId> = None;
        for step in path.iter().rev() {
            let picked = bound(step.places - 1 - step.place, store);
            let body = match selector {
                Some(below) => store.app(picked, below),
                None => picked,
            };
            selector = Some(store.abs_many(binders(step.places), body));
        }
        let store_variable = store.var(Index::ZERO);
        let body = match selector {
            Some(selector) => store.app(store_variable, selector),
            None => store_variable,
        };
        Ok(store.abs(body))
    }

    fn setter(&self, variable: Variable, store: &mut TermStore) -> Result<TermId, NoSuchVariable> {
        let path = self.path(variable)?;
        // λv t. t (λx₀ … xₙ₋₁. tuple x₀ … (x_i (λy₀ … s. s y₀ … v …)) …):
        // the handler at each tuple builds it again with the place on the
        // way replaced by that place handed the handler of the level
        // below. `v` is as many binders out as there are places on the way
        // down to where it is used, and one more for `t`.
        //
        // A tuple above the bottom is built by the closed constructor, so
        // that the level below it, `x_i (…)`, is an argument and evaluated
        // once however often the store is read; written out in place it
        // would stand under the tuple's binder and be evaluated again at
        // every read. The bottom tuple holds variables only and is written
        // out in place, which saves the constructor's beta-steps.
        let binders_above: Vec<usize> = path
            .iter()
            .scan(0, |above, step| {
                *above += step.places;
                Some(*above)
            })
            .collect();
        let mut handler: Option<TermId> = None;
        for (level, step) in path.iter().enumerate().rev() {
            // At the bottom the fields stand under the binder of the
            // tuple written out, one more than above.
            let inside = usize::from(handler.is_none());
            let replaced = match handler {
                Some(below) => {
                    let place = bound(step.places - 1 - step.place, store);
                    store.app(place, below)
                }
                None => bound(binders_above[level] + 1 + inside, store),
            };
            let fields: Vec<TermId> = (0..step.places)
                .map(|place| {
                    if place == step.place {
                        replaced
                    } else {
                        bound(step.places - 1 - place + inside, store)
                    }
                })
                .collect();
            let body = if handler.is_some() {
                let tuple = constructor(step.places, store);
                store.app_many(tuple, fields)
            } else {
                let tuple = store.var(Index::ZERO);
                let written = store.app_many(tuple, fields);
                store.abs(written)
            };
            handler = Some(store.abs_many(binders(step.places), body));
        }
        let body = match handler {
            Some(handler) => {
                let tree = store.var(Index::ZERO);
                store.app(tree, handler)
            }
            None => bound(1, store),
        };
        Ok(store.abs_many(2, body))
    }
}

impl TupleTree {
    /// The subtree that holds `values`: the value itself if there is one,
    /// and otherwise the tuple of the subtrees of its division.
    fn subtree(&self, values: &[TermId], store: &mut TermStore) -> TermId {
        // The levels are few (at most 64 for a branching of two), so the
        // layout, not the terms, is what is walked here.
        if let [value] = values {
            return *value;
        }
        let division = self.division(values.len());
        let mut start = 0;
        let mut parts = Vec::with_capacity(division.len());
        for part in division {
            parts.push(self.subtree(&values[start..start + part], store));
            start += part;
        }
        let tuple = store.var(Index::ZERO);
        let body = store.app_many(tuple, parts);
        store.abs(body)
    }
}
