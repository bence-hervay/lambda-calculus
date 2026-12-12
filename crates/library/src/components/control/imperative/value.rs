//! What the variables of a program hold: numbers, and arrays of numbers.
//!
//! An array has an element at every index, a natural number: zero until
//! one is written there. Its length is one more than the largest index
//! it was ever given an element at, written or made from a list, so that
//! the array can be read out; reading at or past the length gives zero,
//! as reading a trie at a key nothing was written to gives its default.
//! An index below zero, which only integers have, is outside every array:
//! reading there gives zero, and writing there changes nothing.
//!
//! As a term, an array is the [`Pair`] of a [`Trie`] of its elements and
//! its length as a [`Binary`] numeral: the trie has an element at every
//! key and no end, so the length is what says how far to read it out.

use std::collections::BTreeMap;
use std::marker::PhantomData;

use crate::number::Natural;
use crate::typed::number::Binary;
use crate::typed::{Pair, Signature, TermType, Trie};

/// What a variable of a program holds: a number or an array.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Kind {
    /// A number.
    Number,
    /// An array of numbers.
    Array,
}

impl Kind {
    /// `a number` or `an array`, as messages name it.
    #[must_use]
    pub const fn described(self) -> &'static str {
        match self {
            Self::Number => "a number",
            Self::Array => "an array",
        }
    }
}

/// An array of numbers of type `A` as a term: the trie of its elements and
/// its length. Its native meaning is an [`ArrayValue`].
pub type Array<A> = Pair<Trie<A>, Binary>;

/// The native meaning of an array: its length, and its elements that are
/// not zero; every other element is zero.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ArrayValue<V> {
    length: Natural,
    /// The elements that are not zero, by index.
    elements: BTreeMap<Natural, V>,
}

impl<V: Clone + PartialEq + From<Natural>> ArrayValue<V> {
    /// The array of no elements: zero at every index.
    #[must_use]
    pub fn new() -> Self {
        Self { length: Natural::zero(), elements: BTreeMap::new() }
    }

    /// The array of `elements` at the indices 0, 1, 2, …, as long as there
    /// are elements.
    #[must_use]
    pub fn from_elements(elements: impl IntoIterator<Item = V>) -> Self {
        let mut array = Self::new();
        for element in elements {
            let index = array.length.clone();
            array.set(index, element);
        }
        array
    }

    /// One more than the largest index the array was given an element at.
    #[must_use]
    pub const fn length(&self) -> &Natural {
        &self.length
    }

    /// The element at `index`: zero if none was given there.
    #[must_use]
    pub fn get(&self, index: &Natural) -> V {
        self.elements.get(index).cloned().unwrap_or_else(zero)
    }

    /// Gives the array `value` at `index`, and makes it long enough to
    /// hold it.
    pub fn set(&mut self, index: Natural, value: V) {
        if index >= self.length {
            self.length = index.successor();
        }
        if value == zero() {
            self.elements.remove(&index);
        } else {
            self.elements.insert(index, value);
        }
    }

    /// The elements that are not zero, with their indices, in order.
    pub fn written(&self) -> impl DoubleEndedIterator<Item = (&Natural, &V)> {
        self.elements.iter()
    }

    /// Every element below the length, in order: as many as the length
    /// says, which need not fit in memory.
    pub fn elements(&self) -> impl Iterator<Item = V> + '_ {
        let mut index = Natural::zero();
        std::iter::from_fn(move || {
            if index >= self.length {
                return None;
            }
            let element = self.get(&index);
            index = index.successor();
            Some(element)
        })
    }
}

impl<V: Clone + PartialEq + From<Natural>> Default for ArrayValue<V> {
    fn default() -> Self {
        Self::new()
    }
}

/// The zero of the numbers.
fn zero<V: From<Natural>>() -> V {
    V::from(Natural::zero())
}

/// What a variable of a program holds, as a term: a number of type `N`, or
/// an [`Array`] of them, which of the two the program's declarations say.
/// Its native meaning is a [`SlotValue`].
pub struct Slot<N>(PhantomData<fn() -> N>);

impl<N: TermType> TermType for Slot<N> {
    type Value = SlotValue<N::Value>;

    fn signature() -> Signature {
        Signature::data("Slot", [N::signature().into()])
    }
}

/// What a variable holds at a point of a run: a number, or an array.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SlotValue<V> {
    /// A number.
    Number(V),
    /// An array of numbers.
    Array(ArrayValue<V>),
}

impl<V> SlotValue<V> {
    /// Whether the variable holds a number or an array.
    #[must_use]
    pub const fn kind(&self) -> Kind {
        match self {
            Self::Number(_) => Kind::Number,
            Self::Array(_) => Kind::Array,
        }
    }

    /// The number, if the variable holds one.
    #[must_use]
    pub const fn number(&self) -> Option<&V> {
        match self {
            Self::Number(value) => Some(value),
            Self::Array(_) => None,
        }
    }

    /// The array, if the variable holds one.
    #[must_use]
    pub const fn array(&self) -> Option<&ArrayValue<V>> {
        match self {
            Self::Number(_) => None,
            Self::Array(array) => Some(array),
        }
    }
}

impl<V: Clone + PartialEq + From<Natural>> SlotValue<V> {
    /// What a variable of `kind` holds before anything is given to it:
    /// zero, or the array of no elements.
    #[must_use]
    pub fn empty(kind: Kind) -> Self {
        match kind {
            Kind::Number => Self::Number(zero()),
            Kind::Array => Self::Array(ArrayValue::new()),
        }
    }
}

/// A number held by a variable.
impl<V> From<V> for SlotValue<V> {
    fn from(value: V) -> Self {
        Self::Number(value)
    }
}
