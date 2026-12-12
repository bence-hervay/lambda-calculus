//! Stores: a fixed number of variables, each holding a value of the same
//! type, in one term.
//!
//! A program that changes several values keeps them in a store, and its
//! statements are functions from stores to stores
//! ([`Statement<Store<A, L>>`](crate::typed::control::Statement)). How the
//! variables are laid out in the term is the store's
//! [`StoreLayout`]: it builds the store from the values of the variables,
//! and the two terms for each [`Variable`] that read it and replace it.
//! The layout is a trait so that another arrangement (a trie addressed by
//! a computed number, say) can take the place of the one here without the
//! programs that use a store noticing.
//!
//! The layout here is the [`TupleTree`]: the variables in tuples of a few
//! at a time, the tuples in tuples, and so on up to a single tuple at the
//! root. Reading a variable walks down from the root, which costs one
//! beta-step for each level and one for each place in a tuple on the way;
//! replacing it builds the tuples on the way again, each with a closed
//! constructor so that a new tuple holds its fields and nothing else. With
//! up to [`Branching::DEFAULT`] variables the tree is one tuple.
//!
//! # What lost
//!
//! Beta-steps to read the last of 64 variables, and to replace it and then
//! read it, when the layout was chosen, with every tuple of a replacement
//! built by the closed constructor:
//!
//! | layout                                              | read | replace and read |
//! |-----------------------------------------------------|-----:|-----------------:|
//! | one tuple of 64 places                              |   66 |              197 |
//! | pairs, read with `first` and `second`               |   25 |                  |
//! | pairs, read with one selector a level               |   19 |               51 |
//! | tuples of three places                              |   17 |               47 |
//! | **tuples of four places** (the default)             |   16 |               45 |
//! | tuples of eight places                              |   19 |               55 |
//!
//! One tuple is as cheap up to about six variables, and a tuple tree of
//! four places is one tuple up to four. A setter that wraps each level in a
//! function of its own costs a beta-step a level more.
//!
//! The setter writes the bottom tuple out in place, `λs. s v x₁ …`, and
//! hands the fields of every tuple above it to the closed constructor. The
//! bottom tuple holds variables only, and writing it out saves the
//! constructor a beta-step a place, about a tenth of a round of
//! `v := not v`, forced every round, in a store of four. Above the bottom,
//! a tuple written out in place holds the replaced level below it under
//! its own binder, where it is evaluated again at every read: on the last
//! of 64 variables, the same loop costs more written out at every level
//! than with the constructor at every level, and the setter four
//! beta-steps a round less than the constructor. The tests hold the setter
//! to both. Neither keeps anything of the store it replaced: memory stays
//! flat in a loop either way.
//!
//! ```
//! use lambda_library::components::control::state::store::{
//!     Store, StoreLayout, TupleTree, Variable,
//! };
//! use lambda_library::typed::number::Binary;
//! use lambda_library::{Natural, Specified, StandardLibrary};
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, .. } = StandardLibrary::new();
//! let layout = TupleTree::new(6);
//! let store = library.store_mut();
//! let values: Vec<Specified<Binary>> =
//!     (10..16_u64).map(|value| Specified::value(Natural::from(value), store)).collect();
//! let start: Specified<Store<Binary, TupleTree>> = layout.construct(&values, store)?;
//! let set = layout.set::<Binary>(Variable::new(4), store)?;
//! let set = set.apply_to(99, store).apply(&start, store);
//! let read = layout.get::<Binary>(Variable::new(4), store)?.apply(&set, store);
//! assert_eq!(library.evaluate(read.term(), Fuel::steps(1_000))?, 99);
//! // There is no seventh variable to read.
//! assert!(layout.get::<Binary>(Variable::new(6), library.store_mut()).is_err());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod check;
#[cfg(test)]
mod tests;
mod tuple_tree;

use std::fmt;
use std::marker::PhantomData;

use lambda_term::{TermId, TermStore};

pub use self::tuple_tree::{Branching, TooLittleBranching, TooManyBinders, TupleTree};
use crate::reference::Specified;
use crate::reference::native::{binary, unary};
use crate::typed::{Function, Function2, Signature, TermType, Typed};

/// A variable of a store: its position among the store's variables,
/// counted from zero. Which positions exist is up to the store's layout.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Variable(usize);

impl Variable {
    /// The variable at `position`.
    #[must_use]
    pub const fn new(position: usize) -> Self {
        Self(position)
    }

    /// The position of the variable, counted from zero.
    #[must_use]
    pub const fn position(self) -> usize {
        self.0
    }
}

impl fmt::Display for Variable {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "variable {}", self.0)
    }
}

/// A store was asked for a variable it does not have.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct NoSuchVariable {
    /// The variable that was asked for.
    pub variable: Variable,
    /// The number of variables the store has.
    pub variables: usize,
}

impl fmt::Display for NoSuchVariable {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "a store of {} variable(s) has no {} (positions count from zero)",
            self.variables, self.variable
        )
    }
}

impl std::error::Error for NoSuchVariable {}

/// A store was to be made from a number of values other than its number of
/// variables.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct WrongNumberOfValues {
    /// The number of values given.
    pub values: usize,
    /// The number of variables the store has.
    pub variables: usize,
}

impl fmt::Display for WrongNumberOfValues {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "a store of {} variable(s) cannot be made from {} value(s)",
            self.variables, self.values
        )
    }
}

impl std::error::Error for WrongNumberOfValues {}

/// What a store holds: its layout and the value of every variable, in
/// order. The native meaning of a [`Store`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StoreValue<V, L> {
    layout: L,
    values: Vec<V>,
}

impl<V, L: StoreLayout> StoreValue<V, L> {
    /// The store of `layout` that holds `values`.
    ///
    /// # Errors
    ///
    /// Fails unless there is one value for every variable.
    pub fn new(layout: L, values: Vec<V>) -> Result<Self, WrongNumberOfValues> {
        let variables = layout.variables();
        if values.len() == variables {
            Ok(Self { layout, values })
        } else {
            Err(WrongNumberOfValues { values: values.len(), variables })
        }
    }

    /// The layout.
    #[must_use]
    pub const fn layout(&self) -> &L {
        &self.layout
    }

    /// The values of the variables, in order.
    #[must_use]
    pub fn values(&self) -> &[V] {
        &self.values
    }

    /// The value of `variable`.
    ///
    /// # Errors
    ///
    /// Fails if the store has no such variable.
    pub fn get(&self, variable: Variable) -> Result<&V, NoSuchVariable> {
        self.values
            .get(variable.position())
            .ok_or(NoSuchVariable { variable, variables: self.values.len() })
    }

    /// The same store with `value` in `variable`.
    ///
    /// # Errors
    ///
    /// Fails if the store has no such variable.
    pub fn set(mut self, variable: Variable, value: V) -> Result<Self, NoSuchVariable> {
        let variables = self.values.len();
        let place = self
            .values
            .get_mut(variable.position())
            .ok_or(NoSuchVariable { variable, variables })?;
        *place = value;
        Ok(self)
    }
}

/// A store of variables that each hold a value of type `A`, laid out in
/// its term as `L` says. Its native meaning is a [`StoreValue`].
pub struct Store<A, L>(PhantomData<fn() -> (A, L)>);

impl<A: TermType, L: StoreLayout> TermType for Store<A, L> {
    type Value = StoreValue<A::Value, L>;

    fn signature() -> Signature {
        Signature::data("Store", [A::signature().into()])
    }
}

/// The type of the component that reads a variable of a store.
pub type Getter<A, L> = Function<Store<A, L>, A>;

/// The type of the component that replaces a variable of a store: it takes
/// the new value and the store, and gives the store with the value in
/// place.
pub type Setter<A, L> = Function2<A, Store<A, L>, Store<A, L>>;

/// How the variables of a store are laid out in its term: the store made
/// from the values of the variables, and the terms that read and replace
/// one of them.
///
/// Every term a layout makes is closed. The store it makes from values in
/// normal form is in normal form, and it is the normal form of every store
/// that holds the same values however it was made, which is how a store is
/// [checked](crate::reference::Checkable).
pub trait StoreLayout: Clone + PartialEq + fmt::Debug + 'static {
    /// The number of variables.
    fn variables(&self) -> usize;

    /// The store whose variables hold `values`, in order.
    ///
    /// # Errors
    ///
    /// Fails unless there is one value for every variable.
    ///
    /// # Panics
    ///
    /// Panics if a value is not a closed term: a store holds values, and a
    /// value refers to nothing around it.
    fn construct_terms(
        &self,
        values: &[TermId],
        store: &mut TermStore,
    ) -> Result<TermId, WrongNumberOfValues>;

    /// The term that reads `variable`: applied to a store, it is the value
    /// of the variable.
    ///
    /// # Errors
    ///
    /// Fails if the store has no such variable.
    fn getter(&self, variable: Variable, store: &mut TermStore) -> Result<TermId, NoSuchVariable>;

    /// The term that replaces `variable`: applied to a value and a store,
    /// it is the store with the value in the variable and every other
    /// variable as it was.
    ///
    /// # Errors
    ///
    /// Fails if the store has no such variable.
    fn setter(&self, variable: Variable, store: &mut TermStore) -> Result<TermId, NoSuchVariable>;

    /// The store whose variables hold `values`, with the values as its
    /// meaning.
    ///
    /// # Errors
    ///
    /// Fails unless there is one value for every variable.
    ///
    /// # Panics
    ///
    /// Panics if a value is not a closed term.
    fn construct<A: TermType>(
        &self,
        values: &[Specified<A>],
        store: &mut TermStore,
    ) -> Result<Specified<Store<A, Self>>, WrongNumberOfValues> {
        let terms: Vec<TermId> = values.iter().map(|value| value.term().term()).collect();
        let term = self.construct_terms(&terms, store)?;
        let meaning: Result<Vec<A::Value>, _> =
            values.iter().map(|value| value.reference().cloned()).collect();
        let meaning = meaning.map(|values| {
            StoreValue::new(self.clone(), values).expect("one value for every variable was given")
        });
        Ok(Specified::from_parts(Typed::assume(term), meaning))
    }

    /// The component that reads `variable`.
    ///
    /// # Errors
    ///
    /// Fails if the store has no such variable.
    fn get<A: TermType>(
        &self,
        variable: Variable,
        store: &mut TermStore,
    ) -> Result<Specified<Getter<A, Self>>, NoSuchVariable> {
        let term = self.getter(variable, store)?;
        let reference = unary(move |contents: StoreValue<A::Value, Self>| {
            contents.get(variable).expect("a store of the getter's layout").clone()
        });
        Ok(Specified::new(Typed::assume(term), reference))
    }

    /// The component that replaces `variable`.
    ///
    /// # Errors
    ///
    /// Fails if the store has no such variable.
    fn set<A: TermType>(
        &self,
        variable: Variable,
        store: &mut TermStore,
    ) -> Result<Specified<Setter<A, Self>>, NoSuchVariable> {
        let term = self.setter(variable, store)?;
        let reference = binary(move |value: A::Value, contents: StoreValue<A::Value, Self>| {
            contents.set(variable, value).expect("a store of the setter's layout")
        });
        Ok(Specified::new(Typed::assume(term), reference))
    }
}
