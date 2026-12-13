//! The weights of a model in integers, sized at run time.

use std::borrow::Cow;
use std::fmt;

use lambda_term::option::named_option;

use super::embedding::EmbeddingTable;
use super::shape::Shape;
use super::tables::{GateTable, PowerTable, RotaryTable};
use super::widths::Widths;
use crate::TokenId;
use crate::evaluation::{Held, HeldName, Lifetime, Rows};
use crate::number::{Integer, Natural};
use crate::{FormedMatrix, ProductForm, WeightRow};

/// What a row's exact dot product is multiplied by and shifted right by,
/// rounded a half away from zero, to be an output at its fraction:
/// `⟦z · multiplier⟧_shift`.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct Multiplier {
    /// The factor, of a few bits.
    pub multiplier: Natural,
    /// The places the product is shifted right by.
    pub shift: u64,
}

/// A matrix of integers with a [`Multiplier`] for every row: output `i` is
/// `⟦(Σⱼ wᵢⱼ xⱼ) · mᵢ⟧_(sᵢ)`, one exact dot product and one rescaling. The
/// weights are held in a [form](ProductForm) of the product, as a
/// [`FormedMatrix`], so that its product runs in that form whatever applies
/// it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct WeightMatrix {
    columns: usize,
    matrix: FormedMatrix,
    multipliers: Vec<Multiplier>,
}

impl WeightMatrix {
    /// The matrix of `rows`, each rescaled by its multiplier, held in the
    /// form its weights suit: the [lookup](ProductForm::Lookup) form, the
    /// fastest at every size measured, where every weight is within its
    /// maximum, the [wide lookup](ProductForm::LookupWide) form where
    /// every weight is within its own, and the
    /// [digits](ProductForm::Digits) form otherwise.
    ///
    /// # Errors
    ///
    /// Fails if there is no row, a row is not as long as the first, or
    /// there is not one multiplier a row.
    pub fn new(rows: Vec<Vec<Integer>>, multipliers: Vec<Multiplier>) -> Result<Self, MatrixError> {
        let largest = rows.iter().flatten().map(Integer::magnitude).max().unwrap_or_default();
        let matrix = FormedMatrix::new(suited(&largest), rows)
            .unwrap_or_else(|_| unreachable!("the form holds every weight of the rows"));
        Self::with_form(matrix, multipliers)
    }

    /// The matrix of `columns` weights a row of `weights`, given row after
    /// row as machine integers, each row rescaled by its multiplier, held
    /// in the form its weights suit as [`new`](Self::new) chooses it, with
    /// no [`Integer`] made for a weight that fits thirty-two bits.
    ///
    /// # Errors
    ///
    /// Fails if there is no row, the weights do not make whole rows, or
    /// there is not one multiplier a row.
    ///
    /// # Panics
    ///
    /// Panics if `columns` is zero.
    pub fn from_small<T: Copy + Into<i64>>(
        columns: usize,
        weights: &[T],
        multipliers: Vec<Multiplier>,
    ) -> Result<Self, MatrixError> {
        let largest = weights.iter().map(|&weight| weight.into().unsigned_abs()).max();
        let form = suited(&Natural::from(largest.unwrap_or(0)));
        let matrix = FormedMatrix::from_small(form, columns, weights)
            .unwrap_or_else(|_| unreachable!("the form holds every weight of the rows"));
        Self::with_form(matrix, multipliers)
    }

    /// `matrix`, held in its form, each row rescaled by its multiplier.
    ///
    /// # Errors
    ///
    /// Fails if there is no row, a row is not as long as the first, or
    /// there is not one multiplier a row.
    pub fn with_form(
        matrix: FormedMatrix,
        multipliers: Vec<Multiplier>,
    ) -> Result<Self, MatrixError> {
        let rows = matrix.rows();
        let Some(first) = rows.first() else { return Err(MatrixError::NoRows) };
        let columns = first.len();
        if let Some((row, ragged)) = rows.iter().enumerate().find(|(_, row)| row.len() != columns) {
            return Err(MatrixError::Ragged { row, length: ragged.len(), columns });
        }
        if multipliers.len() != rows.len() {
            return Err(MatrixError::Multipliers {
                rows: rows.len(),
                multipliers: multipliers.len(),
            });
        }
        Ok(Self { columns, matrix, multipliers })
    }

    /// The number of rows: the length of an output.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.matrix.rows().len()
    }

    /// The number of columns: the length of an input.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// The form the weights are held in.
    #[must_use]
    pub const fn form(&self) -> ProductForm {
        self.matrix.form()
    }

    /// The weights, held in their form.
    #[must_use]
    pub const fn formed(&self) -> &FormedMatrix {
        &self.matrix
    }

    /// Row `row`'s weights.
    ///
    /// # Panics
    ///
    /// Panics if `row` is past the last row.
    #[must_use]
    pub fn row(&self, row: usize) -> &WeightRow {
        &self.matrix.rows()[row]
    }

    /// Row `row`'s multiplier.
    ///
    /// # Panics
    ///
    /// Panics if `row` is past the last row.
    #[must_use]
    pub fn multiplier(&self, row: usize) -> &Multiplier {
        &self.multipliers[row]
    }

    /// Every row with its multiplier.
    pub fn rows_with_multipliers(
        &self,
    ) -> impl ExactSizeIterator<Item = (&WeightRow, &Multiplier)> {
        self.matrix.rows().iter().zip(&self.multipliers)
    }

    /// The multipliers, one a row.
    #[must_use]
    pub fn multipliers(&self) -> &[Multiplier] {
        &self.multipliers
    }

    /// The bytes its weights and multipliers take on the heap: about two
    /// a weight where every weight fits sixteen bits, and a few words a
    /// row.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        let multipliers = self.multipliers.capacity() * size_of::<Multiplier>();
        let factors: usize = self.multipliers.iter().map(|m| m.multiplier.heap_bytes()).sum();
        self.matrix.heap_bytes() + multipliers + factors
    }
}

/// The form a matrix whose largest weight has the magnitude `largest` is
/// held in: the [lookup](ProductForm::Lookup) form, the fastest at every
/// size measured, if it holds that weight, the
/// [wide lookup](ProductForm::LookupWide) form if that does, and the
/// [digits](ProductForm::Digits) form otherwise.
fn suited(largest: &Natural) -> ProductForm {
    [ProductForm::Lookup, ProductForm::LookupWide]
        .into_iter()
        .find(|form| form.maximum_weight().is_none_or(|maximum| *largest <= maximum))
        .unwrap_or(ProductForm::Digits)
}

/// A row of weights is passed alone, as the row of the held matrix.
impl Rows for WeightMatrix {
    type Row = WeightRow;

    fn count(&self) -> usize {
        self.matrix.rows().len()
    }

    fn row(&self, index: usize) -> Cow<'_, WeightRow> {
        Cow::Borrowed(&self.matrix.rows()[index])
    }
}

/// Rows and multipliers that do not make a [`WeightMatrix`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MatrixError {
    /// There is no row.
    NoRows,
    /// A row is not as long as the first.
    Ragged {
        /// Which row.
        row: usize,
        /// Its length.
        length: usize,
        /// The first row's length.
        columns: usize,
    },
    /// There is not one multiplier a row.
    Multipliers {
        /// The rows.
        rows: usize,
        /// The multipliers.
        multipliers: usize,
    },
}

impl fmt::Display for MatrixError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NoRows => write!(formatter, "a matrix has no rows"),
            Self::Ragged { row, length, columns } => write!(
                formatter,
                "row {row} of a matrix has {length} entries where the first has {columns}"
            ),
            Self::Multipliers { rows, multipliers } => {
                write!(formatter, "a matrix of {rows} rows has {multipliers} multipliers")
            }
        }
    }
}

impl std::error::Error for MatrixError {}

/// The matrices of one block.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LayerWeights {
    /// The queries of every head, `width × width`, with the attention's
    /// gains, `√width`, `log₂ e` and `1 / √(head width)` folded in.
    pub query: WeightMatrix,
    /// The keys of every key-value head, `key-value width × width`, with
    /// the attention's gains and `√width` folded in.
    pub key: WeightMatrix,
    /// The values, likewise.
    pub value: WeightMatrix,
    /// What the heads receive, into the residual stream, `width × width`.
    pub output: WeightMatrix,
    /// The gate, `hidden × width`, with the feed-forward gains and
    /// `√width` folded in.
    pub gate: WeightMatrix,
    /// The up projection, likewise.
    pub up: WeightMatrix,
    /// The down projection into the residual stream, `width × hidden`.
    pub down: WeightMatrix,
}

/// A matrix of the model, by its place, for errors.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MatrixRole {
    /// [`LayerWeights::query`].
    Query,
    /// [`LayerWeights::key`].
    Key,
    /// [`LayerWeights::value`].
    Value,
    /// [`LayerWeights::output`].
    Output,
    /// [`LayerWeights::gate`].
    Gate,
    /// [`LayerWeights::up`].
    Up,
    /// [`LayerWeights::down`].
    Down,
    /// The scores of the tokens.
    Classifier,
}

named_option! {
    MatrixRole: "matrix" {
        Query => "query",
        Key => "key",
        Value => "value",
        Output => "output",
        Gate => "gate",
        Up => "up",
        Down => "down",
        Classifier => "classifier",
    }
}

/// Weights that do not fit their [`Shape`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum WeightsError {
    /// There are not as many blocks as the shape has layers.
    Layers {
        /// The blocks.
        layers: usize,
        /// The shape's layers.
        expected: usize,
    },
    /// There is not a row of the embedding a token of the vocabulary.
    Tokens {
        /// The rows.
        rows: usize,
        /// The tokens of the vocabulary.
        vocabulary: usize,
    },
    /// A token's row of the embedding is not as wide as the model.
    EmbeddingRow {
        /// The token.
        token: usize,
        /// Its row's length.
        length: usize,
        /// The width of the model.
        width: usize,
    },
    /// A matrix is not of the size the shape gives it.
    Size {
        /// Which matrix.
        role: MatrixRole,
        /// Its block, if it is in one.
        layer: Option<usize>,
        /// Its rows and columns.
        size: (usize, usize),
        /// The rows and columns the shape gives it.
        expected: (usize, usize),
    },
}

impl fmt::Display for WeightsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Layers { layers, expected } => {
                write!(formatter, "{layers} blocks of weights for a shape of {expected} layers")
            }
            Self::Tokens { rows, vocabulary } => write!(
                formatter,
                "the embedding has {rows} rows for a vocabulary of {vocabulary} tokens"
            ),
            Self::EmbeddingRow { token, length, width } => write!(
                formatter,
                "the row of token {token} has {length} entries in a model of width {width}"
            ),
            Self::Size { role, layer, size, expected } => {
                write!(formatter, "the {role} matrix ")?;
                if let Some(layer) = layer {
                    write!(formatter, "of block {layer} ")?;
                }
                write!(
                    formatter,
                    "is {} × {} where the shape makes it {} × {}",
                    size.0, size.1, expected.0, expected.1
                )
            }
        }
    }
}

impl std::error::Error for WeightsError {}

/// The rows and columns of `matrix`, checked against `expected`.
fn check(
    role: MatrixRole,
    layer: Option<usize>,
    matrix: &WeightMatrix,
    expected: (usize, usize),
) -> Result<(), WeightsError> {
    let size = (matrix.rows(), matrix.columns());
    if size == expected { Ok(()) } else { Err(WeightsError::Size { role, layer, size, expected }) }
}

/// A model in integers, sized at run time: what the terms of the model
/// compute, and what [`ModelForward`](super::ModelForward) runs natively.
#[derive(Clone, PartialEq, Debug)]
pub struct ModelWeights {
    shape: Shape,
    widths: Widths,
    embedding: Held<EmbeddingTable>,
    layers: Vec<HeldLayer>,
    classifier: Held<WeightMatrix>,
    epsilon: Natural,
    rotary_base: f64,
    powers: Held<PowerTable>,
    gates: Held<GateTable>,
    rotary: Vec<Held<Vec<(Integer, Integer)>>>,
}

/// The matrices of one block, each [`Held`] under a name of its own,
/// `layer 3 query`, so that a journal refers to it without copying it, and
/// [for one application](Lifetime::Application): a product enters every
/// row it is passed and lets it go.
#[derive(Clone, PartialEq, Debug)]
pub struct HeldLayer {
    /// `width × width`: the queries of every head, one after another.
    pub query: Held<WeightMatrix>,
    /// `key_value_width × width`.
    pub key: Held<WeightMatrix>,
    /// `key_value_width × width`.
    pub value: Held<WeightMatrix>,
    /// `width × width`: what the heads receive back to the stream.
    pub output: Held<WeightMatrix>,
    /// `hidden × width`.
    pub gate: Held<WeightMatrix>,
    /// `hidden × width`.
    pub up: Held<WeightMatrix>,
    /// `width × hidden`.
    pub down: Held<WeightMatrix>,
}

impl HeldLayer {
    /// The matrices of block `layer`, each held under its name.
    fn new(layer: usize, weights: LayerWeights) -> Self {
        let held = |role: MatrixRole, matrix| {
            let name = HeldName::new(format!("layer {layer} {role}"));
            Held::with_lifetime(name, matrix, Lifetime::Application)
        };
        Self {
            query: held(MatrixRole::Query, weights.query),
            key: held(MatrixRole::Key, weights.key),
            value: held(MatrixRole::Value, weights.value),
            output: held(MatrixRole::Output, weights.output),
            gate: held(MatrixRole::Gate, weights.gate),
            up: held(MatrixRole::Up, weights.up),
            down: held(MatrixRole::Down, weights.down),
        }
    }
}

impl ModelWeights {
    /// The model of `shape` with the fractions `widths`, from
    /// - `embedding`, every token's row at the residual's fraction;
    /// - `layers`, one block a layer;
    /// - `classifier`, `vocabulary × width`, with the final gains and
    ///   `√width` folded in;
    /// - `epsilon`, `round(width · ε · 2^(2 · residual))`, added to every
    ///   sum of squares, for the normalisation's `ε` and the residual's
    ///   fraction;
    /// - `rotary_base`, the base of the angles of rotary positions.
    ///
    /// The tables of powers, of the gate function and of the rotary
    /// positions are made from the widths and the rotary base.
    ///
    /// # Errors
    ///
    /// Fails if there is not a row of the embedding a token and of the
    /// model's width, not one block a layer, or a matrix is not of the
    /// size the shape gives it.
    ///
    /// # Panics
    ///
    /// Panics if a width is past what its table allows: powers to 62,
    /// exponents to 20, gates to 18.
    pub fn new(
        shape: Shape,
        widths: Widths,
        embedding: EmbeddingTable,
        layers: Vec<LayerWeights>,
        classifier: WeightMatrix,
        epsilon: Natural,
        rotary_base: f64,
    ) -> Result<Self, WeightsError> {
        let (width, hidden) = (shape.width(), shape.hidden());
        let key_value = shape.key_value_width();
        let vocabulary = shape.vocabulary();
        if layers.len() != shape.layers() {
            return Err(WeightsError::Layers { layers: layers.len(), expected: shape.layers() });
        }
        if embedding.len() != vocabulary {
            return Err(WeightsError::Tokens { rows: embedding.len(), vocabulary });
        }
        if let Some(token) = (0..vocabulary).find(|&token| embedding.row_length(token) != width) {
            let length = embedding.row_length(token);
            return Err(WeightsError::EmbeddingRow { token, length, width });
        }
        for (index, layer) in layers.iter().enumerate() {
            let layer_index = Some(index);
            check(MatrixRole::Query, layer_index, &layer.query, (width, width))?;
            check(MatrixRole::Key, layer_index, &layer.key, (key_value, width))?;
            check(MatrixRole::Value, layer_index, &layer.value, (key_value, width))?;
            check(MatrixRole::Output, layer_index, &layer.output, (width, width))?;
            check(MatrixRole::Gate, layer_index, &layer.gate, (hidden, width))?;
            check(MatrixRole::Up, layer_index, &layer.up, (hidden, width))?;
            check(MatrixRole::Down, layer_index, &layer.down, (width, hidden))?;
        }
        check(MatrixRole::Classifier, None, &classifier, (vocabulary, width))?;
        let table = RotaryTable::new(shape.context(), shape.pairs(), rotary_base, widths.rotary);
        let rotary = (0..table.positions())
            .map(|position| {
                Held::new(
                    HeldName::new(format!("rotary row {position}")),
                    table.row(position).to_vec(),
                )
            })
            .collect();
        let powers = PowerTable::new(widths.exponent, widths.power);
        Ok(Self {
            shape,
            widths,
            embedding: Held::with_lifetime(
                HeldName::new("embedding"),
                embedding,
                Lifetime::Application,
            ),
            layers: layers
                .into_iter()
                .enumerate()
                .map(|(index, layer)| HeldLayer::new(index, layer))
                .collect(),
            classifier: Held::with_lifetime(
                HeldName::new("classifier"),
                classifier,
                Lifetime::Application,
            ),
            epsilon,
            rotary_base,
            powers: Held::new(HeldName::new("powers"), powers),
            gates: Held::new(HeldName::new("gates"), GateTable::new(widths.gate)),
            rotary,
        })
    }

    /// The shape.
    #[must_use]
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The fractions.
    #[must_use]
    pub const fn widths(&self) -> &Widths {
        &self.widths
    }

    /// Token `token`'s row, at the residual's fraction.
    ///
    /// # Panics
    ///
    /// Panics if `token` is past the vocabulary.
    #[must_use]
    pub fn embedding(&self, token: TokenId) -> Vec<Integer> {
        self.embedding.value().row(token.index())
    }

    /// Every token's row, held under its name: what a step looks a token
    /// up in, held [for one application](Lifetime::Application) like the
    /// matrices, so that a session does not keep the whole table for the
    /// one row a step reads.
    #[must_use]
    pub const fn embedding_table(&self) -> &Held<EmbeddingTable> {
        &self.embedding
    }

    /// The bytes its weights and tables take on the heap: about two a
    /// weight where every weight and entry of the embedding fits sixteen
    /// bits, a few words a row, and the tables, which grow with the
    /// widths and the context and not with the weights. The terms a run
    /// builds of them are not counted.
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        let integers = |values: &[Integer]| -> usize {
            size_of_val(values) + values.iter().map(Integer::heap_bytes).sum::<usize>()
        };
        let matrix =
            |held: &Held<WeightMatrix>| size_of::<WeightMatrix>() + held.value().heap_bytes();
        let blocks: usize = self
            .layers
            .iter()
            .map(|layer| {
                let HeldLayer { query, key, value, output, gate, up, down } = layer;
                [query, key, value, output, gate, up, down].into_iter().map(matrix).sum::<usize>()
            })
            .sum();
        let powers = self.powers.value().entries();
        let powers = size_of_val(powers) + powers.iter().map(Natural::heap_bytes).sum::<usize>();
        let rotary: usize = self
            .rotary
            .iter()
            .map(|row| {
                let pairs = row.value();
                let digits: usize =
                    pairs.iter().map(|(c, s)| c.heap_bytes() + s.heap_bytes()).sum();
                size_of::<Held<Vec<(Integer, Integer)>>>() + size_of_val(pairs.as_slice()) + digits
            })
            .sum();
        self.embedding.value().heap_bytes()
            + self.layers.capacity() * size_of::<HeldLayer>()
            + blocks
            + matrix(&self.classifier)
            + powers
            + integers(self.gates.value().entries())
            + rotary
    }

    /// The blocks.
    #[must_use]
    pub fn layers(&self) -> &[HeldLayer] {
        &self.layers
    }

    /// The classifier.
    #[must_use]
    pub const fn classifier(&self) -> &Held<WeightMatrix> {
        &self.classifier
    }

    /// What is added to every sum of squares.
    #[must_use]
    pub const fn epsilon(&self) -> &Natural {
        &self.epsilon
    }

    /// The base of the angles of rotary positions.
    #[must_use]
    pub const fn rotary_base(&self) -> f64 {
        self.rotary_base
    }

    /// The powers of two below one.
    #[must_use]
    pub const fn powers(&self) -> &Held<PowerTable> {
        &self.powers
    }

    /// The gate function.
    #[must_use]
    pub const fn gates(&self) -> &Held<GateTable> {
        &self.gates
    }

    /// The cosines and sines of the rotary angles at `position`, a pair a
    /// pair of a head.
    ///
    /// # Panics
    ///
    /// Panics if `position` is past the context.
    #[must_use]
    pub fn rotary_row(&self, position: usize) -> &Held<Vec<(Integer, Integer)>> {
        &self.rotary[position]
    }
}
