//! The recipe of an application: the components, values and weights a
//! step applied to one another, as a few nodes that do not grow with the
//! terms they stand for.

use std::fmt;

use lambda_term::TermDigest;

use super::value::ValueId;
use crate::model::Tensor;

/// Where a component is in its journal.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct ComponentId(u32);

impl ComponentId {
    /// The place, counted from zero in the order the components were
    /// first used.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// The component at `index`.
    pub(crate) fn new(index: usize) -> Self {
        Self(u32::try_from(index).expect("fewer than 2^32 components"))
    }
}

/// A component of the library as a run used it: its name, and the digest
/// of its term then, which a later reader checks the library against.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct ComponentRecord {
    /// The name of its definition in the library.
    pub name: String,
    /// The digest of its term.
    pub digest: TermDigest,
}

/// A part of a model's files that a step reads.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ModelPart {
    /// A matrix: of a layer when it has one, or of the whole model.
    Matrix {
        /// Which matrix.
        tensor: Tensor,
        /// Its layer, if it belongs to one.
        layer: Option<u32>,
    },
    /// The tokenizer's vocabulary.
    Vocabulary,
    /// The table of weights the next token is drawn by, made for the
    /// run's temperature: a row a distance below the greatest logit.
    SamplingTable,
}

impl ModelPart {
    /// The matrix `tensor` of the layer `layer`.
    ///
    /// # Panics
    ///
    /// Panics if `layer` is 2³² or more, more layers than a model has.
    #[must_use]
    pub fn layer(tensor: Tensor, layer: usize) -> Self {
        Self::Matrix { tensor, layer: Some(u32::try_from(layer).expect("fewer than 2^32 layers")) }
    }

    /// The matrix `tensor` of the whole model.
    #[must_use]
    pub const fn model(tensor: Tensor) -> Self {
        Self::Matrix { tensor, layer: None }
    }
}

impl fmt::Display for ModelPart {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Matrix { tensor, layer: Some(layer) } => {
                write!(formatter, "{tensor} of layer {layer}")
            }
            Self::Matrix { tensor, layer: None } => write!(formatter, "{tensor}"),
            Self::Vocabulary => formatter.write_str("vocabulary"),
            Self::SamplingTable => formatter.write_str("sampling table"),
        }
    }
}

/// The rows `start` up to `end` of a part of a model's files.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RowRange {
    /// The first row.
    pub start: u32,
    /// The row after the last.
    pub end: u32,
}

impl RowRange {
    /// The first `rows` rows.
    ///
    /// # Panics
    ///
    /// Panics if there are 2³² rows or more, more than a part of a model
    /// has.
    #[must_use]
    pub fn first(rows: usize) -> Self {
        Self { start: 0, end: u32::try_from(rows).expect("fewer than 2^32 rows") }
    }
}

/// Weights by reference: rows of a part of a model's files, which the
/// journal names and never copies.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct WeightsRef {
    /// The part.
    pub part: ModelPart,
    /// Its rows.
    pub rows: RowRange,
}

impl fmt::Display for WeightsRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "rows {} to {} of the {}", self.rows.start, self.rows.end, self.part)
    }
}

/// A leaf of a recipe.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Leaf {
    /// A component of the library.
    Component(ComponentId),
    /// A value of the journal.
    Value(ValueId),
    /// Weights of the model.
    Weights(WeightsRef),
}

/// Where a node is in its journal.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct NodeIndex(u32);

impl NodeIndex {
    /// The place, counted from zero.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// The node at `index`.
    pub(crate) fn new(index: usize) -> Self {
        Self(u32::try_from(index).expect("fewer than 2^32 nodes"))
    }
}

/// A node of a recipe: a leaf, or a node applied to another, both of the
/// same recipe and before it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RecipeNode {
    /// A component, a value or weights.
    Leaf(Leaf),
    /// `function` applied to `argument`.
    Apply {
        /// The function.
        function: NodeIndex,
        /// The argument.
        argument: NodeIndex,
    },
}
