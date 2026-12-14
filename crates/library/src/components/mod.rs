//! The components: closed terms with names, types and references.
//!
//! Components come in groups, and groups in families, a directory each. A
//! group consists of [definitions](crate::library::file) with the lambda
//! terms and a Rust table that gives every definition its type and its
//! [reference](crate::reference). A family is a module that declares which
//! groups it has, and [`Components`] has one field for each family:
//! `components.natural.binary` is the group `binary` of the family
//! `natural`.
//!
//! | family        | group                             | handles            | what it provides                         |
//! |---------------|-----------------------------------|--------------------|------------------------------------------|
//! | [`logic`]     | [`boolean`](logic::boolean)       | [`Booleans`]       | truth values and connectives             |
//! |               | [`comparison`](logic::comparison) | [`Comparisons`]    | the three outcomes of a comparison       |
//! | [`recursion`] | [`fix`](recursion::fix)           | [`Recursion`]      | the fixed-point combinator               |
//! | [`natural`]   | [`church`](natural::church)       | [`ChurchNumerals`] | unary arithmetic                         |
//! |               | [`unary`](natural::unary)         | [`UnaryNumerals`]  | unary numerals as data                   |
//! |               | [`binary`](natural::binary)       | [`BinaryNumerals`] | binary arithmetic and conversions        |
//! |               | [`binary_arithmetic`](natural::binary_arithmetic) | [`BinaryArithmetic`] | subtraction, division, powers, divisors |
//! |               | [`binary_bits`](natural::binary_bits) | [`BinaryBits`] | shifts, connectives, lengths              |
//! |               | [`binary_text`](natural::binary_text) | [`BinaryText`] | decimal digits                            |
//! | [`data`]      | [`pair`](data::pair)              | [`Pairs`]          | pairs and projections                    |
//! |               | [`optional`](data::optional)      | [`Optionals`]      | values that may be missing               |
//! |               | [`list`](data::list)              | [`Lists`]          | Scott lists, maps, folds and sums        |
//! |               | [`tuple`](data::tuple)            | [`Tuples`]         | tuples of `N` fields; generated, loaded on request |
//! |               | [`vector`](data::vector)          | [`Vectors`]        | lists of a typed length: map, zip, sum, dot product, argmax |
//! |               | [`matrix`](data::matrix)          | [`Matrices`]       | vectors of rows: transposition, rows, products |
//! |               | [`trie`](data::trie)              | [`Tries`]          | tables keyed by binary numerals: lookup, writes, building from a list |
//! | [`composite`] | [`numeric`](composite::numeric)   | [`Composites`]     | factorial and dot product in both numeral systems |
//! | [`integer`]   | [`signed`](integer::signed)       | [`SignedIntegers`] | integers in sign and magnitude           |
//! |               | [`accumulator`](integer::accumulator) | [`Accumulators`] | sums of products, in base four           |
//! | [`fraction`]  | [`fixed`](fraction::fixed)        | [`FixedPoint`]     | fixed-point numbers, scaled integers     |
//! | [`float`]     | [`formats`](float::formats)       | [`FloatFormats`]   | float formats, constructors and signs    |
//! |               | [`arithmetic`](float::arithmetic) | [`FloatArithmetic`] | correctly rounded sums and products     |
//! |               | [`conversions`](float::conversions) | [`FloatConversions`] | bit patterns                         |
//! |               | [`comparison`](float::comparison) | [`FloatComparisons`] | comparisons, minimum and maximum      |
//! |               | [`linear`](float::linear)         | [`FloatLinear`]    | dot products, matrix times vector, as a loop |
//! |               | [`elementary`](float::elementary) | [`FloatElementary`] | the exponential of binary32           |
//! |               | [`network`](float::network)       | [`FloatNetwork`]   | the pieces of a Llama layer, as its pass |
//! | [`control`]   | [`force`](control::force)         | [`Forces`]         | evaluating a value before going on       |
//! |               | [`iteration`](control::iteration) | [`Loops`]          | loops of every kind, lazy and strict     |
//! |               | [`state`](control::state)         | [`Statements`]     | statements, and stores of variables      |
//! |               | [`escape`](control::escape)       | [`Escapes`]        | statements that can leave early          |
//! |               | [`imperative`](control::imperative) | [`Imperatives`] | a small imperative language, compiled and run natively |
//! |               | [`machine`](control::machine)     | [`Machines`]       | a counter machine and a stack machine, threaded and listed |
//! |               | [`random`](control::random)       | [`Randoms`]        | a seeded generator of uniform numbers    |
//! |               | [`sample`](control::sample)       | [`Samples`]        | an index drawn by weights, a token from logits |
//! | [`model`]     | [`layer`](model::layer)           | [`Layers`]         | embedding, linear maps, rectifier, residual sum, unembedding |
//! |               | [`attention`](model::attention)   | [`Attention`]      | heads of attention and their rules of selection  |
//! |               | [`transformer`](model::transformer) | [`Transformers`] | a whole model from tokens to tokens, its weights as one value |
//! |               | [`generation`](model::generation) | [`Generation`]     | a model generating one token after another, in a window |
//! |               | [`cache`](model::cache)           | [`Caches`]         | keys and values kept, grouped heads, generation reading every token once |
//! |               | [`llama`](model::llama)           | [`Llama`]          | a Llama-style model in integers, sized at run time, a component at a time |
//! | [`text`]      | [`token`](text::token)            | [`Tokens`]         | byte strings encoded into tokens and decoded |
//! | [`automaton`] | [`life`](automaton::life)         | [`Life`]           | Conway's Game of Life on a square board, one generation and many |
//! | [`display`]   | [`grid`](display::grid)           | [`DisplayGrid`]    | pictures that are terms, written a pixel at a time |
//! |               | [`text`](display::text)           | [`DisplayText`]    | text written into a display in a font's glyphs |
//! |               | [`life`](display::life)           | [`DisplayLife`]    | the Game of Life shown on a display |
//!
//! [`Components::load`] loads every group but the generated one into a
//! library, each after the groups whose definitions it mentions, and
//! [`StandardLibrary`] is a library that has them.
//!
//! A group hands out its components as [`Specified`](crate::reference::Specified)
//! terms, each a typed handle together with the native function it should
//! agree with:
//!
//! ```
//! use lambda_library::StandardLibrary;
//! use lambda_library::number::Natural;
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let multiply = components.natural.binary.multiply();
//! let product = multiply
//!     .apply_to(6, library.store_mut())
//!     .apply_to(7, library.store_mut());
//! // The reference is computed natively, alongside the term …
//! assert_eq!(product.reference(), Ok(&Natural::from(42)));
//! // … and the term reduces to the encoding of the same number.
//! assert_eq!(library.evaluate(product.term(), Fuel::steps(10_000)), Ok(Natural::from(42)));
//! ```
//!
//! # Adding a component
//!
//! Write the definition in the group's `definitions.lam` and add a line to
//! the table in its `mod.rs` with the type and the reference. The tests of
//! this module then compare the two on sample inputs without further ado,
//! and fail if a definition has no line in the table.
//!
//! # Adding a group
//!
//! A group is a directory in its family's directory, with three files:
//!
//! * `definitions.lam`, the terms;
//! * `mod.rs`, the table: one [`component_group!`](crate::component_group)
//!   whose `family` is the family's name and whose `group` is the
//!   directory's;
//! * `tests.rs`, what the samples of the types do not cover: edge cases,
//!   costs and [growth laws](crate::cost::law).
//!
//! It is registered by two lines of the family's `mod.rs`: `pub mod name;`,
//! and a field `name: name::Handles` in the family's
//! [`component_family!`](crate::component_family). Nothing else names it:
//! the order of loading follows from what the definitions mention, and the
//! listing, the checks and the catalogue go through the families. A group
//! whose definitions depend on a parameter writes its text with a function
//! and implements [`ComponentGroup`] by hand, as [`data::tuple`] does; it is
//! loaded on request and is not a field of its family.
//!
//! # Adding a family
//!
//! A family is a directory here whose `mod.rs` declares its groups with
//! [`component_family!`](crate::component_family). It is registered by
//! `pub mod name;` in this module and one line in the list of families in
//! `standard.rs`, and its struct is exported at the root of the crate, as
//! every type in an exported signature is. The macros are exported, so
//! another crate declares groups and families of its own the same way and
//! loads them with [`ComponentFamily::load`].

pub mod automaton;
pub mod composite;
pub mod control;
pub mod data;
pub mod display;
mod family;
pub mod float;
pub mod fraction;
mod group;
pub mod integer;
pub mod logic;
pub mod model;
pub mod natural;
pub mod recursion;
mod standard;
#[cfg(test)]
mod tests;
pub mod text;

pub use self::automaton::AutomatonFamily;
pub use self::automaton::life::Life;
pub use self::composite::CompositeFamily;
pub use self::composite::numeric::Composites;
pub use self::control::ControlFamily;
pub use self::control::force::Forces;
pub use self::control::imperative::Imperatives;
pub use self::control::iteration::Loops;
pub use self::control::machine::Machines;
pub use self::control::random::Randoms;
pub use self::control::sample::Samples;
pub use self::control::{escape::Escapes, state::Statements};
pub use self::data::DataFamily;
pub use self::data::list::Lists;
pub use self::data::matrix::Matrices;
pub use self::data::matrix::{FormTag, TaggedRow, TaggedRows};
pub use self::data::optional::Optionals;
pub use self::data::pair::Pairs;
pub use self::data::trie::Tries;
pub use self::data::tuple::{FieldMap, FieldSetter, NoSuchField, Tuples};
pub use self::data::vector::Vectors;
pub use self::display::DisplayFamily;
pub use self::display::grid::DisplayGrid;
pub use self::display::life::DisplayLife;
pub use self::display::text::DisplayText;
pub use self::family::ComponentFamily;
pub use self::float::FloatFamily;
pub use self::float::arithmetic::FloatArithmetic;
pub use self::float::comparison::FloatComparisons;
pub use self::float::conversions::FloatConversions;
pub use self::float::elementary::FloatElementary;
pub use self::float::formats::FloatFormats;
pub use self::float::linear::FloatLinear;
pub use self::float::network::FloatNetwork;
pub use self::fraction::FractionFamily;
pub use self::fraction::fixed::FixedPoint;
#[doc(hidden)]
pub use self::group::expansion;
pub use self::group::{
    Checked, ComponentGroup, GroupSource, Listed, ListedGroup, Naming, bind_definitions, bind_named,
};
pub use self::integer::IntegerFamily;
pub use self::integer::accumulator::{
    Accumulators, FormedMatrix, ProductForm, WeightRow, WeightTooWide,
};
pub use self::integer::signed::SignedIntegers;
pub use self::logic::LogicFamily;
pub use self::logic::boolean::Booleans;
pub use self::logic::comparison::Comparisons;
pub use self::model::ModelFamily;
pub use self::model::attention::{Attention, Head, HeadWeights, Selection};
pub use self::model::cache::{
    CacheRule, Caches, Group, GroupWeights, KeyValueCache, KeyValues, QueryHead, QueryWeights,
};
pub use self::model::generation::{ForwardPass, Generation, Generator};
pub use self::model::layer::Layers;
pub use self::model::llama::{
    Attend, FractionNumeral, Gates, Llama, PlacesNumeral, Powers, RescaledRows, Rescaling,
};
pub use self::model::llama::{EmbeddingRows, EmbeddingTable};
pub use self::model::llama::{
    ForwardError, Fraction, GateTable, HeadCache, HeldLayer, LayerWeights, MatrixError, MatrixRole,
    ModelForward, ModelWeights, Multiplier, Places, PowerTable, RotaryTable, Shape, ShapeError,
    Size, Sizes, StepError, WeightMatrix, WeightsError, Widths,
};
pub use self::model::transformer::{
    Block, BlockWeights, FeedForward, FeedForwardWeights, SelectionRule, Transformer, Transformers,
    Weights,
};
pub use self::natural::NaturalFamily;
pub use self::natural::binary::BinaryNumerals;
pub use self::natural::binary_arithmetic::BinaryArithmetic;
pub use self::natural::binary_bits::BinaryBits;
pub use self::natural::binary_text::BinaryText;
pub use self::natural::church::ChurchNumerals;
pub use self::natural::unary::UnaryNumerals;
pub use self::recursion::RecursionFamily;
pub use self::recursion::fix::Recursion;
pub use self::standard::Components;
pub use self::text::TextFamily;
pub use self::text::token::Tokens;
use crate::library::Library;

/// A library with every component of this crate loaded, and the handles of
/// those components.
///
/// The two belong together: a handle is a position in the library's store.
/// Cloning a `StandardLibrary` copies both and keeps them together, which
/// cloning a [`Library`] next to its [`Components`] would not: the copy is
/// a store of its own, and the old handles are not its handles.
///
/// ```
/// use lambda_library::{ComponentGroup, StandardLibrary};
/// use lambda_reduce::Fuel;
///
/// let standard = StandardLibrary::new();
/// let mut copy = standard.clone();
/// // The copy is checked with its own handles …
/// assert!(copy.components.logic.boolean.check(&mut copy.library, Fuel::steps(100)).is_ok());
/// // … which are no handles of the original.
/// assert_ne!(copy.components.store(), standard.components.store());
/// ```
#[derive(Debug)]
pub struct StandardLibrary {
    /// The library.
    pub library: Library,
    /// The handles of its components.
    pub components: Components,
}

impl StandardLibrary {
    /// A new library with every component of this crate loaded.
    ///
    /// # Panics
    ///
    /// Panics if one of the definition files built into the crate is
    /// broken, which the crate's tests rule out.
    #[must_use]
    pub fn new() -> Self {
        let mut library = Library::new();
        match Components::load(&mut library) {
            Ok(components) => Self { library, components },
            Err(error) => panic!("a built-in definition file is broken: {error}"),
        }
    }
}

impl Default for StandardLibrary {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for StandardLibrary {
    fn clone(&self) -> Self {
        let library = self.library.clone();
        let components = self.components.in_copy(library.store().identity());
        Self { library, components }
    }
}
