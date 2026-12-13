//! Encodings: how ordinary values are written as lambda terms.
//!
//! Each data type of the [typed layer](crate::typed) has one canonical way of
//! writing a value as a closed term in normal form:
//!
//! | type                         | value                | term                                      |
//! |------------------------------|----------------------|-------------------------------------------|
//! | [`Boolean`]                  | `true`, `false`      | `λa b. a`, `λa b. b`                      |
//! | [`Comparison`]               | less, equal, greater | `λl e g. l`, `λl e g. e`, `λl e g. g`     |
//! | [`Church`]                   | 3                    | `λf x. f (f (f x))`                       |
//! | [`Unary`]                    | 2                    | `λz s. s (λz s. s (λz s. z))`             |
//! | [`Binary`]                   | 6 = 110₂             | `λe z o. z (λe z o. o (λe z o. o (λe z o. e)))` |
//! | [`Pair<A, B>`](Pair)         | (a, b)               | `λs. s a b`                               |
//! | [`List<A>`](List)            | \[a, b\]             | `λn c. c a (λn c. c b (λn c. n))`         |
//! | [`Optional<A>`](Optional)    | nothing, just a      | `λn s. n`, `λn s. s a`                    |
//! | [`Vector<A, 2>`](Vector)     | \[a, b\]             | the list                                  |
//! | [`Tuple<A, 3>`](Tuple)       | (a, b, c)            | `λs. s a b c`                             |
//! | [`Bits`]                     | 0, 1, 1, 0           | as `Binary`, zero bits at the end allowed |
//! | [`Word<4>`](Word)            | 2 = 0010₂            | the four bits `0, 1, 0, 0` as `Bits`      |
//! | [`Signed`]                   | 0, 5, −5             | `λz p n. z`, `λz p n. p five`, `λz p n. n five` |
//! | [`Fixed<8>`](Fixed)          | 1.5 = 384 / 2⁸       | the `Signed` integer 384                  |
//! | [`Digit`]                    | 0, 9                 | `λa b c d e f g h i j. a`, `… j`          |
//! | [`Decimal`]                  | 205                  | the list of the digits 2, 0, 5            |
//! | [`Float32`](Float)           | −1.5                 | `λz f i n. f true e m`, with `e` = 126 and `m` = 3 · 2²² |
//! | [`FloatFormat<24, 8>`](FloatFormat) | binary32      | `λk. k 24 8`, Church numerals             |
//! | [`Accumulator`]              | 6, −6                | the digits 2, 1 before the end `λe a b c d. e false`; 2, 2 before `… e true` |
//! | [`Byte`](crate::typed::Byte) | 65                   | as `Binary`, below 256                    |
//! | [`Token`](crate::typed::Token) | 300                | as `Binary`, below 2³²                    |
//!
//! All but the Church numerals are *Scott encodings*: a value is a function
//! that takes one handler per constructor and calls the handler of its own
//! constructor with its fields. Taking a value apart is then a single
//! application, at the cost of needing explicit recursion
//! ([`fix`](crate::components::recursion)) to walk a whole structure. A
//! Church numeral is the opposite trade: it *is* its own loop, and
//! everything about it costs time proportional to its value.
//!
//! [`Encoding::encode`] builds the term directly in the store, and
//! [`Encoding::decode`] reads a value back from a normal form. Neither
//! recurses on the host stack in proportion to the value: a Church numeral
//! for a million or a list of a million elements is fine. (They do recurse
//! along the nesting of the *type*, which is fixed at compile time.)
//!
//! # Decoding is strict
//!
//! A decoder accepts exactly the terms its encoder produces. In particular:
//!
//! * the term must be a closed normal form: decoding never reduces;
//! * no eta-variants: the Church numeral one is `λf x. f x`, and its
//!   eta-short form `λf. f` is rejected. The textbook exponentiation
//!   `λm n. n m` returns exactly that term for `m⁰`, which is why the
//!   component library defines exponentiation eta-expanded; every other
//!   textbook Church operation it uses returns canonical numerals;
//! * a binary numeral has no leading zero bits: its last bit before the end
//!   is a one, and zero is the empty list of bits. Non-canonical numerals
//!   are rejected, so a test that decodes the result of a binary operation
//!   also checks that the operation keeps numerals canonical. A term that
//!   is meant to have such bits says so by its type, [`Bits`];
//! * a vector has exactly as many elements as its type says, and a word as
//!   many bits;
//! * a signed integer has no sign on zero: a positive or negative number
//!   has a magnitude other than zero;
//! * a float has fields its format allows: an exponent up to the largest,
//!   and a significand of full precision unless the exponent is zero.
//!
//! A [`DecodeError`] says a value of which type was expected, what was
//! found instead, and where inside a nested value.
//!
//! # Encodings for further types
//!
//! Nothing here is closed. A data type of another crate implements
//! [`Encoding`] for its marker with the same tools: [`scott::Constructors`]
//! builds values and takes them apart, [`DecodeError::new`] and
//! [`DecodeError::within`] report where a term goes wrong, with a
//! [`DecodeStep::Field`] for a step into a constructor that this crate has
//! no name for.
//!
//! [`specification`] has the same encodings as plain recursive functions on
//! trees; the encoders are tested against it.

pub(crate) mod accumulator;
pub(crate) mod binary;
mod boolean;
pub(crate) mod build;
mod church;
mod comparison;
mod decimal;
mod error;
pub(crate) mod float;
pub(crate) mod list;
pub(crate) mod lookup;
pub(crate) mod optional;
pub(crate) mod pair;
pub mod scott;
pub(crate) mod signed;
pub mod specification;
pub(crate) mod ternary;
#[cfg(test)]
mod tests;
mod text;
pub(crate) mod tuple;
mod unary;
mod vector;
mod word;

use std::fmt::Debug;

use lambda_term::{TermId, TermStore};

pub use self::error::{DecodeError, DecodeStep, Found};
#[cfg(doc)]
use crate::typed::number::Binary;
#[cfg(doc)]
use crate::typed::{
    Accumulator, Bits, Boolean, Church, Comparison, Decimal, Digit, Fixed, Float, FloatFormat,
    List, Optional, Pair, Signed, Tuple, Unary, Vector, Word,
};
use crate::typed::{TermType, Typed};

/// A type whose values can be written as terms and read back.
///
/// Implemented by the data markers; a [`Function`](crate::typed::Function)
/// has a native meaning but no canonical term, so it is not an encoding.
///
/// ```
/// use lambda_library::encoding::scott::Constructors;
/// use lambda_library::encoding::{DecodeError, DecodeStep, Encoding};
/// use lambda_library::typed::{Church, Signature, TermType, Typed};
/// use lambda_term::{TermId, TermStore};
///
/// /// A binary tree with numbers in its leaves.
/// pub struct Tree(());
///
/// #[derive(Clone, PartialEq, Debug)]
/// pub enum TreeValue {
///     Leaf(u64),
///     Node(Box<TreeValue>, Box<TreeValue>),
/// }
///
/// impl TermType for Tree {
///     type Value = TreeValue;
///
///     fn signature() -> Signature {
///         Signature::named("Tree")
///     }
/// }
///
/// /// A leaf has one field and a node two: `λl n. l number` and
/// /// `λl n. n left right`.
/// const TREE: Constructors<'static> = Constructors::new(&[1, 2]);
///
/// // Recursive for brevity; an encoding for deep values uses a stack.
/// impl Encoding for Tree {
///     fn encode(value: &TreeValue, store: &mut TermStore) -> Typed<Self> {
///         let term = match value {
///             TreeValue::Leaf(number) => {
///                 let number = Church::encode(number, store).term();
///                 TREE.construct(0, &[number], store)
///             }
///             TreeValue::Node(left, right) => {
///                 let left = Self::encode(left, store).term();
///                 let right = Self::encode(right, store).term();
///                 TREE.construct(1, &[left, right], store)
///             }
///         };
///         Typed::assume(term)
///     }
///
///     fn decode(store: &TermStore, term: TermId) -> Result<TreeValue, DecodeError> {
///         let mut fields = Vec::new();
///         let alternative = TREE
///             .inspect(store, term, &mut fields)
///             .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
///         let field = |position| DecodeStep::Field { constructor: "node", position };
///         Ok(match (alternative, &fields[..]) {
///             (0, &[number]) => TreeValue::Leaf(Church::decode(store, number).map_err(
///                 |error| error.within(DecodeStep::Field { constructor: "leaf", position: 0 }),
///             )?),
///             (_, &[left, right]) => TreeValue::Node(
///                 Box::new(Self::decode(store, left).map_err(|error| error.within(field(0)))?),
///                 Box::new(Self::decode(store, right).map_err(|error| error.within(field(1)))?),
///             ),
///             _ => unreachable!("inspection checked the number of fields"),
///         })
///     }
/// }
///
/// let mut store = TermStore::new();
/// let leaf = |number| Box::new(TreeValue::Leaf(number));
/// let value = TreeValue::Node(leaf(1), Box::new(TreeValue::Node(leaf(2), leaf(3))));
/// let tree = Tree::encode(&value, &mut store);
/// assert_eq!(tree.decode(&store), Ok(value));
///
/// // A leaf whose number is the eta-short numeral one: not a canonical tree.
/// let identity = {
///     let variable = store.var(lambda_term::Index::ZERO);
///     store.abs(variable)
/// };
/// let short = TREE.construct(0, &[identity], &mut store);
/// let broken = TREE.construct(1, &[tree.term(), short], &mut store);
/// let error = Tree::decode(&store, broken).unwrap_err();
/// assert_eq!(
///     error.to_string(),
///     "expected a value of type `Church`, found a term with 1 leading abstraction(s) where \
///      the encoding has 2, in field 1 of the node › field 0 of the leaf"
/// );
/// ```
pub trait Encoding: TermType<Value: PartialEq + Debug> {
    /// The canonical term for `value`: closed and in normal form.
    fn encode(value: &Self::Value, store: &mut TermStore) -> Typed<Self>;

    /// The value that the normal form `term` stands for.
    ///
    /// # Errors
    ///
    /// Fails if `term` is not exactly what [`encode`](Self::encode) produces
    /// for some value.
    fn decode(store: &TermStore, term: TermId) -> Result<Self::Value, DecodeError>;
}

impl<T: Encoding> Typed<T> {
    /// The canonical term for `value`. See [`Encoding::encode`].
    pub fn encode(value: &T::Value, store: &mut TermStore) -> Self {
        T::encode(value, store)
    }

    /// The value this handle's term stands for, if the term is the canonical
    /// normal form of one. See [`Encoding::decode`].
    ///
    /// # Errors
    ///
    /// Fails if the term is not a canonical encoding; in particular if it has
    /// not been normalised yet.
    pub fn decode(self, store: &TermStore) -> Result<T::Value, DecodeError> {
        T::decode(store, self.term())
    }
}
