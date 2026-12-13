//! Terms for tests, here and in the crates built on this one.
//!
//! | what                 | functions                                         |
//! |----------------------|---------------------------------------------------|
//! | random terms         | [`trees`], [`closed_trees`], [`tree_from_choices`]|
//! | every small term     | [`small_trees`], [`trees_of_size`]                |
//! | a tree written down  | [`var`], [`abs`], [`app`]                         |
//! | large terms          | [`church_numeral`], [`tower`], [`doubled`]        |
//! | a small host stack   | [`with_small_stack`]                              |
//! | encoded values       | [`encoded_values`]                                |
//! | the hash table       | [`probe_lengths`]                                 |
//!
//! Random terms are for property tests. They are decoded from a sequence of
//! bytes, each byte steering one choice. Shrinking the bytes shrinks the
//! term, and every byte sequence decodes to a well-scoped term, so no
//! generated input is ever rejected.
//!
//! The small terms are all of them up to a size, for checks that leave
//! nothing out. The large ones are each large in one way: a Church numeral
//! is deep to the right and shares nothing, a tower is nothing but binders,
//! and a doubled term is a tree exponentially larger than its graph.
//!
//! Each piece is a module of its own, and everything is used from here.

mod large;
mod probes;
mod random;
mod small;
mod stack;
mod values;
mod written;

pub use self::large::{church_numeral, doubled, doubled_term, tower};
pub use self::probes::{ProbeLengths, probe_lengths};
pub use self::random::{closed_trees, tree_from_choices, trees};
pub use self::small::{small_trees, trees_of_size};
pub use self::stack::{SMALL_STACK, with_small_stack};
pub use self::values::encoded_values;
pub use self::written::{abs, app, var};
