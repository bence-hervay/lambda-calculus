//! Term handles that remember what the term is meant to be.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;

use lambda_term::{TermId, TermStore};

use super::function::Function;
use super::marker::{Represented, TermType};
use super::signature::Signature;

/// A term together with the type it is asserted to have.
///
/// The type lives only in the Rust type system: a `Typed<T>` is a
/// [`TermId`] and nothing more, whatever `T` is. It can be copied freely and
/// is valid in the store its term lives in.
///
/// Handles are combined by [`apply`](Typed::apply), which builds the
/// application node and gives it the function's result type:
///
/// ```
/// use lambda_library::typed::{Boolean, Church, Function, Typed};
/// use lambda_term::TermStore;
///
/// fn is_small(
///     store: &mut TermStore,
///     less_than_ten: Typed<Function<Church, Boolean>>,
///     number: Typed<Church>,
/// ) -> Typed<Boolean> {
///     less_than_ten.apply(number, store)
/// }
/// ```
///
/// The same assembly with an argument of the wrong type is rejected by the
/// compiler:
///
/// ```compile_fail,E0308
/// use lambda_library::typed::{Boolean, Church, Function, Typed};
/// use lambda_term::TermStore;
///
/// fn is_small(
///     store: &mut TermStore,
///     less_than_ten: Typed<Function<Church, Boolean>>,
///     truth: Typed<Boolean>,
/// ) -> Typed<Boolean> {
///     less_than_ten.apply(truth, store)
/// }
/// ```
///
/// and so is applying something that is not a function:
///
/// ```compile_fail,E0599
/// use lambda_library::typed::{Church, Typed};
/// use lambda_term::TermStore;
///
/// fn nonsense(store: &mut TermStore, three: Typed<Church>, four: Typed<Church>) {
///     three.apply(four, store);
/// }
/// ```
pub struct Typed<T> {
    term: TermId,
    meaning: PhantomData<fn() -> T>,
}

impl<T> Typed<T> {
    /// Asserts that `term` has type `T`.
    ///
    /// Nothing is checked: this is the one place where a claim about a term
    /// enters the typed layer. Components make the claim for their
    /// definitions and encoders for the terms they build; everything
    /// assembled from those with [`apply`](Typed::apply) inherits it.
    #[must_use]
    pub const fn assume(term: TermId) -> Self {
        Self { term, meaning: PhantomData }
    }

    /// The term itself, for printing, drawing or reducing by any engine.
    #[must_use]
    pub const fn term(self) -> TermId {
        self.term
    }
}

impl<T: TermType> Typed<T> {
    /// The type of the handle as a run-time description.
    #[must_use]
    pub fn signature(self) -> Signature {
        T::signature()
    }
}

impl<T: Represented> Typed<T> {
    /// The same term, seen as a term of the type that represents `T`: a
    /// vector as the list it is. This forgets a promise and so is always
    /// right.
    ///
    /// ```
    /// use lambda_library::typed::{Church, List, Typed, Vector};
    /// use lambda_term::TermStore;
    ///
    /// let mut store = TermStore::new();
    /// let vector: Typed<Vector<Church, 3>> = Typed::encode(&[1, 2, 3], &mut store);
    /// let list: Typed<List<Church>> = vector.representation();
    /// assert_eq!(list.term(), vector.term());
    /// assert_eq!(list.decode(&store), Ok(vec![1, 2, 3]));
    /// ```
    #[must_use]
    pub const fn representation(self) -> Typed<T::Representation> {
        Typed::assume(self.term)
    }
}

impl<R: TermType> Typed<R> {
    /// Asserts that this term is a term of the more specific type `T`, which
    /// `R` represents: that this list has three elements, say. Like
    /// [`assume`](Typed::assume) it checks nothing, but it cannot be used to
    /// claim a type that has nothing to do with the term's own.
    ///
    /// ```
    /// use lambda_library::typed::{Church, List, Typed, Vector};
    /// use lambda_term::TermStore;
    ///
    /// let mut store = TermStore::new();
    /// let list: Typed<List<Church>> = Typed::encode(&vec![1, 2, 3], &mut store);
    /// let vector = list.assume_represents::<Vector<Church, 3>>();
    /// assert_eq!(vector.decode(&store), Ok([1, 2, 3]));
    /// // The claim is believed, and found out when the term is decoded.
    /// let wrong = list.assume_represents::<Vector<Church, 4>>();
    /// assert!(wrong.decode(&store).is_err());
    /// ```
    ///
    /// A type that `R` does not represent is rejected by the compiler:
    ///
    /// ```compile_fail,E0271
    /// use lambda_library::typed::{Boolean, Church, List, Typed, Vector};
    ///
    /// fn nonsense(list: Typed<List<Church>>) -> Typed<Vector<Boolean, 3>> {
    ///     list.assume_represents()
    /// }
    /// ```
    #[must_use]
    pub const fn assume_represents<T: Represented<Representation = R>>(self) -> Typed<T> {
        Typed::assume(self.term)
    }
}

impl<A, B> Typed<Function<A, B>> {
    /// The application of this function to `argument`: one new node in
    /// `store`, of the function's result type.
    pub fn apply(self, argument: Typed<A>, store: &mut TermStore) -> Typed<B> {
        Typed::assume(store.app(self.term, argument.term))
    }
}

// The traits are implemented by hand because deriving them would demand them
// of the marker as well.

impl<T> Clone for Typed<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Typed<T> {}

impl<T> PartialEq for Typed<T> {
    fn eq(&self, other: &Self) -> bool {
        self.term == other.term
    }
}

impl<T> Eq for Typed<T> {}

impl<T> Hash for Typed<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.term.hash(state);
    }
}

impl<T: TermType> fmt::Debug for Typed<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:?}: {}", self.term, T::signature())
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::{Index, Node};

    use super::*;
    use crate::typed::number::Binary;
    use crate::typed::{Bits, Boolean, Church, List, Vector};

    #[test]
    fn a_handle_is_exactly_as_large_as_a_term_id() {
        assert_eq!(size_of::<Typed<Boolean>>(), size_of::<TermId>());
        assert_eq!(size_of::<Typed<List<Binary>>>(), size_of::<TermId>());
        assert_eq!(
            size_of::<Typed<Function<Binary, Function<Binary, Binary>>>>(),
            size_of::<TermId>()
        );
        assert_eq!(align_of::<Typed<Church>>(), align_of::<TermId>());
        // The niche of the term id survives too.
        assert_eq!(size_of::<Option<Typed<Church>>>(), size_of::<TermId>());
    }

    #[test]
    fn a_handle_is_copied_and_compared_like_its_term() {
        fn assert_copy<T: Copy>() {}
        assert_copy::<Typed<List<Function<Church, Church>>>>();

        let mut store = TermStore::new();
        let variable = store.var(Index::ZERO);
        let identity = store.abs(variable);
        let first: Typed<Function<Church, Church>> = Typed::assume(identity);
        let second = first;
        assert_eq!(first, second);
        assert_eq!(first.term(), identity);
    }

    #[test]
    fn application_builds_one_node_of_the_result_type() {
        let mut store = TermStore::new();
        let variable = store.var(Index::ZERO);
        let identity = store.abs(variable);
        let function: Typed<Function<Church, Function<Church, Boolean>>> = Typed::assume(identity);
        let number: Typed<Church> = Typed::assume(identity);

        let nodes = store.len();
        let partial: Typed<Function<Church, Boolean>> = function.apply(number, &mut store);
        assert_eq!(store.len(), nodes + 1);
        assert_eq!(store.node(partial.term()), Node::App(identity, identity));

        let result: Typed<Boolean> = partial.apply(number, &mut store);
        assert_eq!(store.node(result.term()), Node::App(partial.term(), identity));
    }

    #[test]
    fn a_represented_handle_is_the_same_term_under_another_type() {
        let mut store = TermStore::new();
        let variable = store.var(Index::ZERO);
        let identity = store.abs(variable);
        let vector: Typed<Vector<Church, 2>> = Typed::assume(identity);
        let list: Typed<List<Church>> = vector.representation();
        assert_eq!(list.term(), identity);
        assert_eq!(list.assume_represents::<Vector<Church, 2>>(), vector);
        let numeral: Typed<Binary> = Typed::assume(identity);
        let bits: Typed<Bits> = numeral.representation();
        assert_eq!(bits.assume_represents::<Binary>(), numeral);
        assert_eq!(size_of::<Typed<Vector<Church, 2>>>(), size_of::<TermId>());
    }

    #[test]
    fn a_handle_prints_its_term_and_its_type() {
        let mut store = TermStore::new();
        let variable = store.var(Index::ZERO);
        let handle: Typed<Function<Church, Boolean>> = Typed::assume(variable);
        assert_eq!(format!("{handle:?}"), "#1: Church → Boolean");
        assert_eq!(handle.signature().to_string(), "Church → Boolean");
    }
}
