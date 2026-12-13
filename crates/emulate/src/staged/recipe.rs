//! Writing a step's application: its recipe in the journal, and its term
//! in the step's store when the step is reduced.

use std::marker::PhantomData;

use lambda_library::{Encoding, Function, Library, TermType, Typed};
use lambda_syntax::blc::BitLimit;
use lambda_term::{Importer, TermId, TermStore};

use super::error::StagedError;
use super::runner::StepStore;
use super::step::Step;
use crate::journal::{ComponentRecord, Digester, Journal, Leaf, NodeIndex, RecipeNode, WeightsRef};

/// A part of a step's application, of type `T`: a node of its recipe, and
/// its term when the step is built as a term.
pub struct Part<T> {
    node: NodeIndex,
    term: Option<TermId>,
    kind: PhantomData<fn() -> T>,
}

impl<T> Clone for Part<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Part<T> {}

impl<T> Part<T> {
    const fn new(node: NodeIndex, term: Option<TermId>) -> Self {
        Self { node, term, kind: PhantomData }
    }

    /// Its node in the journal.
    pub(super) const fn node(self) -> NodeIndex {
        self.node
    }

    /// Its term in the step's store, if the step is built as a term.
    pub(super) const fn term(self) -> Option<TermId> {
        self.term
    }
}

/// The writing of a step's application. Every part is written into the
/// journal; when the step is to be reduced, its term is built in the
/// step's store as well, and only then are components copied in and
/// weights encoded.
pub struct Recipe<'a> {
    pub(super) library: &'a Library,
    pub(super) journal: &'a mut Journal,
    pub(super) store: &'a mut TermStore,
    pub(super) importer: &'a mut Importer,
    pub(super) library_digests: &'a mut Digester,
    pub(super) value_digests: &'a mut Digester,
    pub(super) build: bool,
    pub(super) limit: BitLimit,
    pub(super) step: Step,
}

impl Recipe<'_> {
    /// The library's component `name`, whose term is `term`.
    ///
    /// # Errors
    ///
    /// Fails if the library's definition of `name` is not `term`.
    pub fn component<T: TermType>(
        &mut self,
        name: &'static str,
        term: Typed<T>,
    ) -> Result<Part<T>, StagedError> {
        if self.library.lookup(name) != Some(term.term()) {
            return Err(StagedError::ComponentName { step: self.step, name });
        }
        let digest = self.library_digests.digest(self.library.store(), term.term());
        let record = ComponentRecord { name: name.to_owned(), digest };
        let component = self.journal.intern_component(record);
        let node = self.journal.push_node(RecipeNode::Leaf(Leaf::Component(component)));
        let term =
            self.build.then(|| self.importer.import(self.library.store(), term.term(), self.store));
        Ok(Part::new(node, term))
    }

    /// The value `value`, by its canonical term.
    ///
    /// # Errors
    ///
    /// Fails if the canonical term is too long to keep.
    pub fn value<T: Encoding>(&mut self, value: &T::Value) -> Result<Part<T>, StagedError> {
        let term = T::encode(value, self.store).term();
        let value = self
            .journal
            .intern_value(self.store, term, self.value_digests, self.limit)
            .map_err(|error| StagedError::ValueTooLarge { step: self.step, error })?;
        let node = self.journal.push_node(RecipeNode::Leaf(Leaf::Value(value)));
        Ok(Part::new(node, self.build.then_some(term)))
    }

    /// The value `value` as the argument of `function`, whose type says
    /// what it is.
    ///
    /// # Errors
    ///
    /// Fails where [`value`](Self::value) does.
    pub fn argument<A: Encoding, B: TermType>(
        &mut self,
        _function: &Part<Function<A, B>>,
        value: &A::Value,
    ) -> Result<Part<A>, StagedError> {
        self.value::<A>(value)
    }

    /// The model's weights `weights`, by reference: `build` makes their
    /// term only if the step is reduced.
    pub fn weights<T: TermType>(
        &mut self,
        weights: WeightsRef,
        build: impl FnOnce(&mut StepStore<'_>) -> Typed<T>,
    ) -> Part<T> {
        let node = self.journal.push_node(RecipeNode::Leaf(Leaf::Weights(weights)));
        let term = self.build.then(|| {
            let mut building = StepStore {
                library: self.library.store(),
                store: self.store,
                importer: self.importer,
            };
            build(&mut building).term()
        });
        Part::new(node, term)
    }

    /// `function` applied to `argument`.
    pub fn apply<A: TermType, B: TermType>(
        &mut self,
        function: Part<Function<A, B>>,
        argument: Part<A>,
    ) -> Part<B> {
        let node = self
            .journal
            .push_node(RecipeNode::Apply { function: function.node, argument: argument.node });
        let term = match (function.term, argument.term) {
            (Some(function), Some(argument)) => Some(self.store.app(function, argument)),
            _ => None,
        };
        Part::new(node, term)
    }
}
