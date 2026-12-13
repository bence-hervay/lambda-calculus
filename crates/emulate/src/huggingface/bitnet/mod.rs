//! The files of `BitNet` b1.58 released on Hugging Face: `config.json` of a
//! `BitNetForCausalLM` and its checkpoint of packed ternary weights.
//!
//! | file | read by | into |
//! |------|---------|------|
//! | `config.json` | [`read_config`] | [`BitNetConfig`]: the [`Shape`](crate::Shape) and [`Constants`](crate::Constants) |
//! | `model.safetensors`, or an index and its files | [`Checkpoint`](super::Checkpoint) then [`BitNetTensors::new`] | packed matrices as [`TernaryMatrix`]es, the embedding and gains as [`FloatTensor`]s |
//!
//! A `BitNet` differs from a Llama in its files where it differs in its
//! computation: the seven matrices of a layer are ternary, packed four
//! weights to a byte with one scale each, a layer has two gains more (one
//! inside attention and one inside the feed-forward part, the hidden
//! width wide), and the activation is `relu2`. The forward pass is not
//! this module's: it reads, checks and hands over.
//!
//! # The packed layout, and the evidence for it
//!
//! The files do not say how four weights sit in a byte. The layout
//! [`TernaryMatrix`] reads was established against the master weights of
//! the same model, as follows. The files compared are those of
//! `microsoft/bitnet-b1.58-2B-4T` at revision
//! `04c3b9ad9361b824064a1f25ea60a8be9599b127` (packed, 210 matrices
//! holding 2,084,044,800 weights) and of `microsoft/bitnet-b1.58-2B-4T-bf16`
//! at revision `276681394656abdadb8e80e5b2c3db5e5d7fcaff` (the master
//! weights in bf16), read with this crate's safetensors reader by a
//! program outside the repository; no code of either repository was read
//! or run. The 122 tensors the two files share unpacked (the embedding and
//! the gains) are equal in them bit for bit.
//!
//! * **The layout and the code map are established.** Of the 48 ways of
//!   placing four rows in a byte (the four quarters of the matrix one
//!   above the other, or four adjacent rows, times the 24 orders of the
//!   four two-bit fields), each with the code map that fits it best, one
//!   fits: row `k · rows / 4 + r` in bits `2k` of packed row `r`, codes
//!   0, 1, 2 for −1, 0, +1. Under every other, at least 31.7% of the
//!   weights of layer 0 disagree with the masters. The code 3 occurs
//!   nowhere in the file; the reader still refuses it, naming the matrix,
//!   the row and the column, since it stands for no weight.
//! * **The scale is the mean magnitude.** In all 210 matrices,
//!   `weight_scale` is the bf16 nearest the mean magnitude of the master
//!   matrix, not its reciprocal.
//! * **The packed file is the authority, and the masters agree with it on
//!   every weight they can decide.** Quantised by the absmean rule of the
//!   model card and the technical report, `RoundClip(W / weight_scale, −1,
//!   1)`, every master weight that is not exactly half the scale gives the
//!   stored weight: no disagreement in 2,084,044,800, and the sign agrees
//!   on every weight stored as ±1.
//! * **5.31% of the weights sit on a tie the bf16 masters cannot decide.**
//!   110,764,946 master weights are exactly `weight_scale / 2`, and 47.5%
//!   of them are stored as ±1, from 0.3% to 97.7% in a matrix: no rule on
//!   the bf16 values gives that. Masters finer than bf16 would: were each
//!   tied weight spread evenly over the interval that rounds to its bf16
//!   value, with the threshold at half the unrounded mean magnitude, the
//!   share stored as ±1 would be predicted per matrix, and the prediction
//!   correlates 0.994 with what is stored, over the 210 matrices. That is
//!   the reason to believe the ties were decided by masters this
//!   repository rounds; which rule made the packed file from them is not
//!   this reader's to state.

mod config;
mod tensors;
mod tensors_error;
mod ternary;

#[cfg(test)]
mod tests;

pub use config::{ARCHITECTURE, BitNetConfig, read_config, read_config_with};
pub use tensors::{
    BitNetLayer, BitNetMatrix, BitNetNorm, BitNetTensors, EMBEDDING, FINAL_NORM, FloatTensor,
    matrix_name, norm_name, scale_name,
};
pub use tensors_error::BitNetTensorsError;
pub use ternary::{Ternary, TernaryCounts, TernaryMatrix, TernaryScale};
