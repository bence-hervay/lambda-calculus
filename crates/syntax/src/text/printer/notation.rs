//! What differs between the notations.

use std::ops::Range;

use lambda_term::Index;

use super::sink::Sink;

/// The place of a name in the scope a term is printed in, counted from the
/// outermost name: first the free variables of the term, then its binders in
/// the order they are entered.
///
/// It is a level in the sense of `lambda_term::Level`, of a scope that
/// includes the names around the term. It has a type of its own because it
/// is not bounded by what an index can reach: the scope of a term that is
/// printed with a list of names for free variables may be deeper than any
/// term is.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub(crate) struct ScopeLevel(u64);

impl ScopeLevel {
    pub(crate) const fn new(level: u64) -> Self {
        Self(level)
    }

    pub(crate) const fn get(self) -> u64 {
        self.0
    }

    /// The level `binders` further in. No scope is deep enough to saturate.
    pub(crate) const fn inwards(self, binders: u32) -> Self {
        Self(self.0.saturating_add(binders as u64))
    }

    /// The level `binders` further out.
    ///
    /// # Panics
    ///
    /// Panics if the scope is not that deep.
    pub(crate) fn outwards(self, binders: u32) -> Self {
        let level = self.0.checked_sub(u64::from(binders));
        Self(level.expect("the scope is as deep as the binders that are left"))
    }

    /// The level of the binder that `index` refers to, seen from a position
    /// where the next binder would receive this level.
    ///
    /// # Panics
    ///
    /// Panics if the index reaches out of the scope. A notation opens a
    /// scope that covers the free variables of its term.
    pub(crate) fn of_variable(self, index: Index) -> Self {
        let level = self.0.checked_sub(1).and_then(|last| last.checked_sub(u64::from(index.get())));
        Self(level.expect("the scope covers the free variables of the term"))
    }
}

/// The fixed text of a notation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Punctuation {
    /// Opens an abstraction: the lambda symbol.
    pub(crate) lambda: &'static str,
    /// Stands between the binders of directly nested abstractions.
    pub(crate) between_binders: &'static str,
    /// Stands between the last binder and the body.
    pub(crate) before_body: &'static str,
}

/// The notation-specific parts of printing, as a `Dialect` is the
/// notation-specific part of parsing.
///
/// Printing comes in two forms that must agree to the byte: text is
/// *written* in a walk over the term as a tree, and its length is *measured*
/// in a walk over the term as a graph, which can be exponentially shorter.
/// A notation therefore says everything twice, once as text and once as a
/// number of bytes:
///
/// | text                               | written by       | bytes                                |
/// |------------------------------------|------------------|--------------------------------------|
/// | a variable                         | `write_variable` | `variable_length` plus `name_length` |
/// | what stands for a binder           | `write_binder`   | `name_length`                        |
/// | everything else                    | the printer      | the lengths of the `Punctuation`     |
///
/// `variable_length` is the part of a variable's text that depends on the
/// index alone, and `name_length` the part that depends on the binder it
/// refers to. The split is what lets the length be computed on the graph: a
/// shared subterm is measured once for everything that is the same wherever
/// it occurs.
pub(crate) trait Notation {
    /// The fixed text of the notation.
    fn punctuation(&self) -> Punctuation;

    /// The level the outermost binder of the term receives: the number of
    /// names in scope around the term, which is at least its free depth.
    fn outermost_level(&self) -> ScopeLevel;

    /// Writes the variable with this index, which refers to the binder at
    /// `level`.
    fn write_variable<S: Sink>(
        &mut self,
        index: Index,
        level: ScopeLevel,
        sink: &mut S,
    ) -> Result<(), S::Error>;

    /// Writes what stands for the binder at `level` where it is introduced.
    fn write_binder<S: Sink>(&mut self, level: ScopeLevel, sink: &mut S) -> Result<(), S::Error>;

    /// The bytes of a variable's text that are the same wherever a variable
    /// with this index stands.
    fn variable_length(&self, index: Index) -> u64;

    /// The bytes that the name of the binder at `level` takes: at the
    /// binder, and in every variable that refers to it. Zero in a notation
    /// without names.
    fn name_length(&self, level: ScopeLevel) -> u64;

    /// The length that the names of all binders at `levels` share, or `None`
    /// if they differ. `levels` is not empty.
    fn uniform_name_length(&self, levels: Range<ScopeLevel>) -> Option<u64>;
}
