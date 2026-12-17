//! Typed, reusable lambda-calculus components and their encodings.
//!
//! A *component* is a closed lambda term with a name, a type and a native
//! reference that says what it computes. Components are assembled into
//! larger terms, the terms are evaluated on the reduction machine, and the
//! normal forms are decoded into ordinary Rust values:
//!
//! ```
//! use lambda_library::{Binary, List, Natural, StandardLibrary, Typed};
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//!
//! // Encode two vectors as Scott lists of binary numerals …
//! let numbers = |numbers: [u64; 3]| numbers.map(Natural::from).to_vec();
//! let left: Typed<List<Binary>> = library.encode(&numbers([1, 2, 3]));
//! let right: Typed<List<Binary>> = library.encode(&numbers([4, 5, 6]));
//! // … apply a component to them, which only compiles if the types fit …
//! let dot_product = components.composite.numeric.binary_dot_product().term();
//! let applied = dot_product.apply(left, library.store_mut()).apply(right, library.store_mut());
//! // … and reduce the term, one real beta-step after the other.
//! assert_eq!(library.evaluate(applied, Fuel::steps(10_000)), Ok(Natural::from(32)));
//! ```
//!
//! Everything here is an ordinary term in an ordinary
//! [`TermStore`](lambda_term::TermStore): any engine can print, draw or
//! reduce it. Names and types exist only on the Rust side.
//!
//! # The parts
//!
//! | module                       | what it is for                                                         |
//! |------------------------------|------------------------------------------------------------------------|
//! | [`typed`]                    | markers such as `Binary`, and the handle [`Typed<T>`] that carries one |
//! | [`number`]                   | [`Natural`] and [`Integer`]: native numbers of any size                |
//! | [`encoding`]                 | values to terms and back: [`Encoding::encode`], [`Encoding::decode`]   |
//! | [`library`]                  | [`Library`]: a store, named definitions, definition files, evaluation, linking |
//! | [`reference`](mod@reference) | [`Specified`]: a term paired with the native function it must match    |
//! | [`components`]               | the components themselves, a directory per family and per group        |
//! | [`cost`]                     | what an evaluation costs, laws of growth, Church against binary        |
//! | [`catalogue`]                | every component with its type and its size, spliced and linked         |
//! | [`evaluation`]               | applications of components, each native, reduced, compared or descended into |
//! | [`Error`]                    | the union of the errors of all stages                                  |
//!
//! # The families
//!
//! [`components`] holds a directory per family and, inside it, one per
//! group; [`StandardLibrary::new`] loads them all and
//! [`Components`] hands out their handles.
//!
//! | family                                    | what it holds                                                   |
//! |-------------------------------------------|-----------------------------------------------------------------|
//! | [`logic`](components::logic)              | truth values and the outcomes of comparisons                   |
//! | [`recursion`](components::recursion)      | the fixed-point combinator                                     |
//! | [`natural`](components::natural)          | natural numbers, as Church numerals and in binary              |
//! | [`data`](components::data)                | pairs, optional values, lists, vectors, matrices and tries     |
//! | [`composite`](components::composite)      | programs that use several families at once                     |
//! | [`integer`](components::integer)          | integers, in sign and magnitude and as accumulators            |
//! | [`fraction`](components::fraction)        | fixed-point numbers                                            |
//! | [`float`](components::float)              | IEEE 754 binary floating point, bit for bit                    |
//! | [`control`](components::control)          | loops, forces, programs and the machines that run them         |
//! | [`model`](components::model)              | transformers, from hand-written ones to Llama and `BitNet`     |
//! | [`text`](components::text)                | tokens, and the bytes they stand for                           |
//! | [`automaton`](components::automaton)      | the Game of Life                                               |
//! | [`display`](components::display)          | pictures that are terms, seen through their diagrams           |
//!
//! # Two kinds of number
//!
//! Natural numbers come as Church numerals, where `n` is the function that
//! applies its argument `n` times, and as binary numerals, Scott lists of
//! bits with the least significant bit first. The first are as large as the
//! number and the second as large as its logarithm, and the costs follow:
//! comparing 255 with itself takes almost eighteen times as many
//! beta-steps in unary as in binary, and the gap grows with the number. The [`cost`] module measures this for each
//! operation and has the table.
//!
//! # What is and is not guaranteed
//!
//! Types are assertions, not proofs: the calculus is untyped, and
//! [`Typed::assume`] believes whatever it is told. What stands behind every
//! component is its reference. The tests of this crate reduce each one on
//! sample arguments, on edge cases and on random inputs, and compare the
//! decoded results with the native function.

pub mod catalogue;
pub mod components;
pub mod cost;
pub mod encoding;
mod error;
pub mod evaluation;
pub mod library;
pub mod number;
pub mod reference;
#[cfg(test)]
mod testing;
pub mod typed;

// Every type of this crate that appears in the signature of something
// exported here is exported here as well.
pub use catalogue::{Catalogue, CatalogueEntry, TermSize};
pub use components::Imperatives;
pub use components::Machines;
pub use components::Randoms;
pub use components::Samples;
pub use components::Tries;
pub use components::text::token::{TokenId, Vocabulary};
pub use components::{Accumulators, FixedPoint, FractionFamily, IntegerFamily, SignedIntegers};
pub use components::{
    Attend, FractionNumeral, Gates, Llama, PlacesNumeral, Powers, RescaledRows, Rescaling,
};
pub use components::{Attention, Head, HeadWeights, Layers, ModelFamily, Selection};
pub use components::{AutomatonFamily, Life};
pub use components::{BinaryArithmetic, BinaryBits, BinaryText, UnaryNumerals};
pub use components::{
    BinaryNumerals, Booleans, Checked, ChurchNumerals, Comparisons, ComponentFamily,
    ComponentGroup, Components, CompositeFamily, Composites, DataFamily, FieldMap, FieldSetter,
    GroupSource, Listed, ListedGroup, Lists, LogicFamily, Naming, NaturalFamily, NoSuchField,
    Optionals, Pairs, Recursion, RecursionFamily, StandardLibrary, Tuples,
};
pub use components::{
    Block, BlockWeights, FeedForward, FeedForwardWeights, SelectionRule, Transformer, Transformers,
    Weights,
};
pub use components::{
    CacheRule, Caches, Group, GroupWeights, KeyValueCache, KeyValues, QueryHead, QueryWeights,
};
pub use components::{ControlFamily, Forces, Loops};
pub use components::{DisplayFamily, DisplayGrid, DisplayLife, DisplayText};
pub use components::{EmbeddingRows, EmbeddingTable};
pub use components::{Escapes, Statements};
pub use components::{
    FloatArithmetic, FloatComparisons, FloatConversions, FloatElementary, FloatFamily,
    FloatFormats, FloatLinear, FloatNetwork,
};
pub use components::{FormTag, TaggedRow, TaggedRows};
pub use components::{FormedMatrix, ProductForm, WeightRow, WeightTooWide};
pub use components::{
    ForwardError, Fraction, GateTable, HeadCache, HeldLayer, LayerWeights, MatrixError, MatrixRole,
    ModelForward, ModelWeights, Multiplier, Places, PowerTable, RotaryTable, Shape, ShapeError,
    Size, Sizes, StepError, WeightMatrix, WeightsError, Widths,
};
pub use components::{ForwardPass, Generation, Generator};
pub use components::{Matrices, Vectors};
pub use components::{TextFamily, Tokens};
pub use cost::{CostError, Measurement};
pub use encoding::{DecodeError, DecodeStep, Encoding, Found};
pub use error::Error;
pub use evaluation::{
    Application, AppliedBy, AppliedValue, Argument, ArgumentVisitor, Arguments, Built, Component,
    ComponentIdentity, Constant, Descents, Entered, Entering, Evaluator, Held, HeldName, HeldRow,
    HeldTerm, Kept, Lifetime, Log, Native, Observer, Output, Owned, Passed, Passing, Passings,
    Policy, Preparation, PreparedBy, PreparedValue, Shared, SharedValue, Stage, Staged,
    StagedError, TermCell,
};
pub use evaluation::{Carried, CarriedValue, Carrying};
pub use library::{
    DefineError, Definition, DefinitionFile, EvaluateError, Library, LinkMeasure, LinkOptions,
    Linked, LoadError, LoadErrorKind, Mention, NormalizeError, Normalized, Origin, OutOfFuel,
};
pub use number::{FloatDefect, FloatParts, Floating, Integer, Natural, RoundingDirection};
pub use reference::{
    CheckOptions, Checkable, Disagreement, DisagreementKind, IntoReference, NativeArgument,
    ReferenceOverflow, Sampled, Specified, TermForm,
};
pub use typed::Force;
pub use typed::Trie;
pub use typed::number::Binary;
pub use typed::{
    Accumulator, DigitVector, FormedRow, FormedRows, FormedWeight, LookupRow, LookupVector,
    MadeRow, MultiplierVector, Prepared, PreparedVector, TabledVector, TernaryRow, TernaryVector,
};
pub use typed::{BFloat16, Float, Float16, Float32, Float64, FloatFormat};
pub use typed::{
    Bits, Boolean, Church, Comparison, Decimal, Digit, Fixed, Function, Function2, Function3, List,
    Matrix, NativeFunction, Optional, Pair, Parameter, ParameterName, Represented, Signature,
    SignatureArgument, Signed, TermType, Tuple, Typed, Unary, Vector, Word,
};
pub use typed::{Byte, Token, Tokenizer};
pub use typed::{Escapable, Statement};
pub use typed::{Function4, Function5};

/// The README's examples, compiled and run as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
