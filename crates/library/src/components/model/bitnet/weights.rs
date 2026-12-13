//! The weights of the parts of a `BitNet` layer, each held under a name of
//! its own (`layer 3 gate`), so that a journal refers to it without
//! copying it.

use super::matrix::TernaryMatrix;
use crate::evaluation::{Held, HeldName, Lifetime};
use crate::number::Floating;

/// The weights of a layer's feed-forward part: the gains of the
/// normalisation before it, the gate, up and down matrices, and the gains
/// of the normalisation of the hidden layer between them.
#[derive(Clone, PartialEq, Debug)]
pub struct FeedForwardWeights<const P: usize, const W: usize> {
    /// The gains of the normalisation of the stream, a gain an entry.
    pub gains: Held<Vec<Floating<P, W>>>,
    /// `hidden × width`.
    pub gate: Held<TernaryMatrix<P, W>>,
    /// `hidden × width`.
    pub up: Held<TernaryMatrix<P, W>>,
    /// The gains of the normalisation of the hidden layer.
    pub hidden_gains: Held<Vec<Floating<P, W>>>,
    /// `width × hidden`.
    pub down: Held<TernaryMatrix<P, W>>,
}

impl<const P: usize, const W: usize> FeedForwardWeights<P, W> {
    /// The parts of layer `layer`'s feed-forward part, each held under its
    /// name: `layer 3 feed-forward gains`, `layer 3 gate`, and so on. The
    /// gains, which every step reads whole, are held for the session; the
    /// matrices for `lifetime`, which for a released model is
    /// [`Lifetime::Application`]: a matrix is never a term held whole, and
    /// a row is a term only while a product reads it.
    #[must_use]
    pub fn new(
        layer: usize,
        gains: Vec<Floating<P, W>>,
        [gate, up, down]: [TernaryMatrix<P, W>; 3],
        hidden_gains: Vec<Floating<P, W>>,
        lifetime: Lifetime,
    ) -> Self {
        let name = |part: &str| HeldName::new(format!("layer {layer} {part}"));
        let matrix = |part: &str, matrix| Held::with_lifetime(name(part), matrix, lifetime);
        Self {
            gains: Held::new(name("feed-forward gains"), gains),
            gate: matrix("gate", gate),
            up: matrix("up", up),
            hidden_gains: Held::new(name("hidden gains"), hidden_gains),
            down: matrix("down", down),
        }
    }
}
