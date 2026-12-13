//! The weights of a whole `BitNet` model as a step takes them, checked to
//! fit its shape.

use std::fmt;

use super::embedding::Embedding;
use super::matrix::TernaryMatrix;
use super::weights::{ClassifierWeights, LayerConstants, LayerWeights};
use crate::components::model::llama::Shape;
use crate::evaluation::{Held, HeldName, Rows};
use crate::number::{Floating, Integer};

/// A part of a model whose size [`ModelWeights::new`] checks.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Part {
    /// The gains of a layer's normalisation before attention.
    AttentionGains,
    /// A layer's query matrix.
    Query,
    /// A layer's key matrix.
    Key,
    /// A layer's value matrix.
    Value,
    /// The gains of a layer's normalisation of what the heads receive.
    AttentionSubGains,
    /// A layer's output matrix.
    Output,
    /// The gains of a layer's normalisation before the feed-forward part.
    FeedForwardGains,
    /// A layer's gate matrix.
    Gate,
    /// A layer's up matrix.
    Up,
    /// The gains of a layer's normalisation of the hidden layer.
    HiddenGains,
    /// A layer's down matrix.
    Down,
    /// The gains of the normalisation after the last layer.
    FinalGains,
    /// A position's row of rotary turns.
    Rotary,
    /// The embedding, which the classifier reads too.
    Embedding,
}

impl Part {
    /// The part's name, as an error states it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::AttentionGains => "attention gains",
            Self::Query => "query",
            Self::Key => "key",
            Self::Value => "value",
            Self::AttentionSubGains => "attention sub-gains",
            Self::Output => "output",
            Self::FeedForwardGains => "feed-forward gains",
            Self::Gate => "gate",
            Self::Up => "up",
            Self::HiddenGains => "hidden gains",
            Self::Down => "down",
            Self::FinalGains => "final gains",
            Self::Rotary => "rotary row",
            Self::Embedding => "embedding",
        }
    }
}

impl fmt::Display for Part {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Weights that do not fit the shape they are given with.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum WeightsError {
    /// Not one layer of weights a layer of the shape.
    Layers {
        /// The layers of the shape.
        expected: usize,
        /// The layers of weights.
        found: usize,
    },
    /// Not one row of rotary turns a position of the context.
    Positions {
        /// The positions of the context.
        expected: usize,
        /// The rows given.
        found: usize,
    },
    /// A part of the wrong size: `rows × columns`, a vector's length its
    /// rows and 1 its columns.
    Size {
        /// The layer or position, for a part that has one.
        place: Option<usize>,
        /// Which part.
        part: Part,
        /// The size the shape asks for.
        expected: (usize, usize),
        /// The size given.
        found: (usize, usize),
    },
}

impl fmt::Display for WeightsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Layers { expected, found } => {
                write!(formatter, "{found} layers of weights for a shape of {expected}")
            }
            Self::Positions { expected, found } => {
                write!(formatter, "{found} rows of rotary turns for a context of {expected}")
            }
            Self::Size { place, part, expected, found } => {
                if let Some(place) = place {
                    write!(formatter, "{part} {place} ")?;
                } else {
                    write!(formatter, "the {part} ")?;
                }
                write!(
                    formatter,
                    "is {} × {} where the shape asks for {} × {}",
                    found.0, found.1, expected.0, expected.1
                )
            }
        }
    }
}

impl std::error::Error for WeightsError {}

/// A `BitNet` model as a step takes it, in the format of precision `P` and
/// exponent width `W`: its shape; the normalisations' `ε`, the floor of a
/// quantisation and the divisor of a head's scores, `√(head width)`; the
/// weights of every layer; the gains of the final normalisation; a row of
/// rotary turns a position, each the cosine and the sine of a pair's
/// angle; and the classifier, whose embedding a step begins with.
#[derive(Clone, PartialEq, Debug)]
pub struct ModelWeights<const P: usize, const W: usize> {
    shape: Shape,
    constants: LayerConstants<P, W>,
    layers: Vec<LayerWeights<P, W>>,
    final_gains: Held<Vec<Floating<P, W>>>,
    rotary: Vec<Held<Vec<(Floating<P, W>, Floating<P, W>)>>>,
    classifier: ClassifierWeights<P, W>,
}

/// A matrix's size.
fn matrix_size<const P: usize, const W: usize>(matrix: &TernaryMatrix<P, W>) -> (usize, usize) {
    (matrix.count(), matrix.columns())
}

/// An embedding's size.
fn embedding_size(embedding: &Embedding) -> (usize, usize) {
    (embedding.rows(), embedding.columns())
}

impl<const P: usize, const W: usize> ModelWeights<P, W> {
    /// The model of `shape`, with the normalisations' `epsilon` and the
    /// quantisations' `floor`, its `layers`, its `final_gains`, a row of
    /// `rotary` turns a position of the context, held under the names
    /// `final gains` and `rotary row 7`, and its `classifier`. The divisor
    /// of a head's scores is worked out in the format: the square root of
    /// the head's width, rounded once.
    ///
    /// # Errors
    ///
    /// Fails at the first part whose size is not the one `shape` asks for,
    /// or if there is not one layer of weights a layer and one row of
    /// turns a position.
    pub fn new(
        shape: Shape,
        epsilon: Floating<P, W>,
        floor: Floating<P, W>,
        layers: Vec<LayerWeights<P, W>>,
        final_gains: Vec<Floating<P, W>>,
        rotary: Vec<Vec<(Floating<P, W>, Floating<P, W>)>>,
        classifier: ClassifierWeights<P, W>,
    ) -> Result<Self, WeightsError> {
        let (width, hidden) = (shape.width(), shape.hidden());
        let key_value = shape.key_value_width();
        if layers.len() != shape.layers() {
            return Err(WeightsError::Layers { expected: shape.layers(), found: layers.len() });
        }
        if rotary.len() != shape.context() {
            return Err(WeightsError::Positions { expected: shape.context(), found: rotary.len() });
        }
        let check = |place, part, expected, found| {
            if expected == found {
                Ok(())
            } else {
                Err(WeightsError::Size { place, part, expected, found })
            }
        };
        for (number, layer) in layers.iter().enumerate() {
            let (attention, feed_forward) = (&layer.attention, &layer.feed_forward);
            let place = Some(number);
            let gains = |gains: &Held<Vec<Floating<P, W>>>| (gains.value().len(), 1);
            check(place, Part::AttentionGains, (width, 1), gains(&attention.gains))?;
            for (part, matrix, rows) in [
                (Part::Query, &attention.query, width),
                (Part::Key, &attention.key, key_value),
                (Part::Value, &attention.value, key_value),
            ] {
                check(place, part, (rows, width), matrix_size(matrix.value()))?;
            }
            check(place, Part::AttentionSubGains, (width, 1), gains(&attention.sub_gains))?;
            check(place, Part::Output, (width, width), matrix_size(attention.output.value()))?;
            check(place, Part::FeedForwardGains, (width, 1), gains(&feed_forward.gains))?;
            check(place, Part::Gate, (hidden, width), matrix_size(feed_forward.gate.value()))?;
            check(place, Part::Up, (hidden, width), matrix_size(feed_forward.up.value()))?;
            check(place, Part::HiddenGains, (hidden, 1), gains(&feed_forward.hidden_gains))?;
            check(place, Part::Down, (width, hidden), matrix_size(feed_forward.down.value()))?;
        }
        check(None, Part::FinalGains, (width, 1), (final_gains.len(), 1))?;
        let pairs = shape.head_width() / 2;
        for (position, row) in rotary.iter().enumerate() {
            check(Some(position), Part::Rotary, (pairs, 1), (row.len(), 1))?;
        }
        let embedding = classifier.embedding.value();
        check(None, Part::Embedding, (shape.vocabulary(), width), embedding_size(embedding))?;
        let head_width = i64::try_from(shape.head_width()).expect("a head's width");
        let head_scale = Floating::from_integer(&Integer::from(head_width)).square_root();
        let rotary = rotary
            .into_iter()
            .enumerate()
            .map(|(position, row)| Held::new(HeldName::new(format!("rotary row {position}")), row))
            .collect();
        let group = u64::try_from(shape.group()).expect("a group of heads");
        Ok(Self {
            shape,
            constants: LayerConstants { epsilon, floor, head_scale, group },
            layers,
            final_gains: Held::new(HeldName::new("final gains"), final_gains),
            rotary,
            classifier,
        })
    }

    /// The shape.
    #[must_use]
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    /// What every layer reads besides its weights: `ε`, the floor, the
    /// divisor of a head's scores, `√(head width)`, and the query heads a
    /// key-value head serves.
    #[must_use]
    pub const fn constants(&self) -> &LayerConstants<P, W> {
        &self.constants
    }

    /// The layers' weights.
    #[must_use]
    pub fn layers(&self) -> &[LayerWeights<P, W>] {
        &self.layers
    }

    /// The gains of the final normalisation.
    #[must_use]
    pub const fn final_gains(&self) -> &Held<Vec<Floating<P, W>>> {
        &self.final_gains
    }

    /// The rotary turns of `position`.
    ///
    /// # Panics
    ///
    /// Panics if `position` is past the context.
    #[must_use]
    pub fn rotary_row(&self, position: usize) -> &Held<Vec<(Floating<P, W>, Floating<P, W>)>> {
        &self.rotary[position]
    }

    /// The classifier, with the embedding.
    #[must_use]
    pub const fn classifier(&self) -> &ClassifierWeights<P, W> {
        &self.classifier
    }
}
