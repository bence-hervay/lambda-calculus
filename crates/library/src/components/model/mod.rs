//! The model family: a transformer as one lambda term.
//!
//! [`layer`] has what a token becomes on the way in, the linear maps, the
//! rectifier and the residual sum, and the token chosen on the way out;
//! [`attention`] has heads of attention with their rules of selection;
//! [`transformer`] puts them together into a model whose weights are one
//! value, and has three models with weights written by hand;
//! [`generation`] runs a model one token after another, and [`cache`]
//! does it keeping the keys and the values of every position.
//! [`llama`] is a Llama-style model in integers sized at run time, the
//! definition its terms are to compute; [`bitnet`] is `BitNet` b1.58 in
//! floating point of any format.
//! Every name starts with `model`.
//!
//! Numbers are [`Fixed`](crate::Fixed) of one scale throughout, and every
//! dot product is exact in integers and rounded once. Each component has a
//! native counterpart that does the same arithmetic in the same order of
//! rounding on [`Integer`](crate::Integer)s, and is checked against it.

pub mod attention;
pub mod bitnet;
pub mod cache;
mod draws;
pub mod generation;
pub mod layer;
pub mod llama;
mod record;
pub mod transformer;

crate::component_family! {
    /// The groups of the model family.
    pub struct ModelFamily in "model" {
        /// The layers a transformer is made of.
        layer: layer::Layers,
        /// Heads of attention.
        attention: attention::Attention,
        /// A whole model, from tokens to tokens.
        transformer: transformer::Transformers,
        /// A model generating one token after another.
        generation: generation::Generation,
        /// Generation that reads every token once, keeping keys and values.
        cache: cache::Caches,
        /// A Llama-style model in integers, on lists of any length.
        llama: llama::Llama,
        /// `BitNet` b1.58 in floating point of any format.
        bitnet: bitnet::BitNet,
    }
}
