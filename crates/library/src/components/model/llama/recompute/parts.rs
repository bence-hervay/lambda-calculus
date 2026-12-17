//! The parts of a step: what each receives, and how often a step makes it.

#[cfg(test)]
use std::collections::BTreeMap;

#[cfg(test)]
use super::super::components::{
    Append, Apply, Attend, Embed, Gated, Normalise, Residual, Rotate, Slice,
};
use super::super::shape::Shape;
#[cfg(test)]
use crate::evaluation::Component;

/// The places of the activations a part receives: ten after a
/// normalisation, eight for every other.
const NORMALISED_PLACES: u32 = 10;
pub(super) const ACTIVATION_PLACES: u32 = 8;

/// What a part receives, at its size.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Input {
    /// A matrix of `rows × columns` weights and a vector at `places`.
    Product { rows: usize, columns: usize, places: u32 },
    /// A vector of `width` entries to normalise.
    Normalise { width: usize },
    /// A vector of `width` entries to turn by the angles of a position.
    Rotate { width: usize },
    /// A head's query of `width` entries and the keys and values of the
    /// positions up to its own.
    Attend { width: usize },
    /// Two vectors of `width` entries to add.
    Residual { width: usize },
    /// `width` gates and as many up projections.
    Gated { width: usize },
    /// A token's row of an embedding of `rows` rows of `width` entries:
    /// the last row, which the lookup walks furthest for.
    Embed { rows: usize, width: usize },
    /// A vector cut into `pieces` heads of `width` entries, a slice a
    /// head.
    Cut { width: usize, pieces: usize },
    /// The vectors of `pieces` heads of `width` entries joined, from the
    /// last back, an append a head but the last.
    Join { width: usize, pieces: usize },
}

#[cfg(test)]
impl Input {
    /// The component applied.
    const fn component(self) -> &'static str {
        match self {
            Self::Product { .. } => Apply::NAME,
            Self::Normalise { .. } => Normalise::NAME,
            Self::Rotate { .. } => Rotate::NAME,
            Self::Attend { .. } => Attend::NAME,
            Self::Residual { .. } => Residual::NAME,
            Self::Gated { .. } => Gated::NAME,
            Self::Embed { .. } => Embed::NAME,
            Self::Cut { .. } => Slice::NAME,
            Self::Join { .. } => Append::NAME,
        }
    }

    /// The applications of the component that one of the part makes.
    const fn applications(self) -> usize {
        match self {
            Self::Cut { pieces, .. } => pieces,
            Self::Join { pieces, .. } => pieces - 1,
            Self::Product { .. }
            | Self::Normalise { .. }
            | Self::Rotate { .. }
            | Self::Attend { .. }
            | Self::Residual { .. }
            | Self::Gated { .. }
            | Self::Embed { .. } => 1,
        }
    }
}

/// How often a step makes a part, and when.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Count {
    /// This many times at every position, at the same cost.
    EveryPosition(usize),
    /// This many times at every position, at a cost that changes with it.
    ByPosition(usize),
    /// This many times, for the position whose scores are read.
    Read(usize),
}

/// The parts of a step of `shape`, in its order: what each is, what it
/// receives, how often a step makes it, and the number its inputs are
/// drawn from, its own, so that a part added does not change the inputs
/// of the others.
pub(super) fn parts(shape: &Shape) -> Vec<(String, Input, Count, u64)> {
    let (width, hidden, layers) = (shape.width(), shape.hidden(), shape.layers());
    let (key_value, vocabulary) = (shape.key_value_width(), shape.vocabulary());
    let product = |rows, columns, places| Input::Product { rows, columns, places };
    let (normalised, activation) = (NORMALISED_PLACES, ACTIVATION_PLACES);
    let (every, by_position, read) = (Count::EveryPosition, Count::ByPosition, Count::Read);
    let (heads, key_value_heads, head) =
        (shape.heads(), shape.key_value_heads(), shape.head_width());
    vec![
        (
            format!("embed, a row of {width} of {vocabulary}"),
            Input::Embed { rows: vocabulary, width },
            every(1),
            13,
        ),
        (format!("normalise {width}"), Input::Normalise { width }, every(2 * layers), 0),
        (format!("query {width} × {width}"), product(width, width, normalised), every(layers), 1),
        (
            format!("key, value {key_value} × {width}"),
            product(key_value, width, normalised),
            every(2 * layers),
            2,
        ),
        (format!("rotate query {width}"), Input::Rotate { width }, by_position(layers), 3),
        (
            format!("rotate key {key_value}"),
            Input::Rotate { width: key_value },
            by_position(layers),
            4,
        ),
        (
            format!("key, value cut into {key_value_heads} heads"),
            Input::Cut { width: head, pieces: key_value_heads },
            every(2 * layers),
            14,
        ),
        (
            format!("query cut into {heads} heads"),
            Input::Cut { width: head, pieces: heads },
            every(layers),
            15,
        ),
        (
            format!("attend, a head of {}", shape.head_width()),
            Input::Attend { width: shape.head_width() },
            by_position(layers * shape.heads()),
            5,
        ),
        (
            format!("heads joined, {heads} of {head}"),
            Input::Join { width: head, pieces: heads },
            every(layers),
            16,
        ),
        (format!("output {width} × {width}"), product(width, width, activation), every(layers), 6),
        (format!("residual {width}"), Input::Residual { width }, every(2 * layers), 7),
        (
            format!("gate, up {hidden} × {width}"),
            product(hidden, width, normalised),
            every(2 * layers),
            8,
        ),
        (format!("gated {hidden}"), Input::Gated { width: hidden }, every(layers), 9),
        (format!("down {width} × {hidden}"), product(width, hidden, activation), every(layers), 10),
        (format!("final normalise {width}"), Input::Normalise { width }, read(1), 11),
        (
            format!("classifier {vocabulary} × {width}"),
            product(vocabulary, width, normalised),
            read(1),
            12,
        ),
    ]
}

/// The applications of every component a step of `shape` makes.
#[cfg(test)]
pub(in crate::components::model::llama) fn applications(
    shape: &Shape,
) -> BTreeMap<&'static str, usize> {
    let mut counts = BTreeMap::new();
    for (_, input, count, _) in parts(shape) {
        let (Count::EveryPosition(times) | Count::ByPosition(times) | Count::Read(times)) = count;
        *counts.entry(input.component()).or_default() += times * input.applications();
    }
    counts
}
