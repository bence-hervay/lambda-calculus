//! The tensors of a Llama checkpoint, matched to the weights of the model
//! its configuration describes: every tensor accounted for, each row
//! converted on demand, and each row of the model traced back to its row
//! in the file.

use super::checkpoint::Checkpoint;
use super::config::LlamaConfig;
use super::pairing;
use super::tensors_error::TensorsError;
use crate::model::{
    Classifier, FloatMatrix, FloatModel, FloatWeights, LayerWeights, Shape, Tensor,
};
use crate::safetensors::{FloatFormat, TensorView};

/// The weights of the model in the order this reader takes them: the
/// embedding, each layer's nine, the final norm, and the classifier if it
/// is not tied.
const LAYER_TENSORS: [Tensor; 9] = [
    Tensor::AttentionNorm,
    Tensor::Query,
    Tensor::Key,
    Tensor::Value,
    Tensor::Output,
    Tensor::FeedForwardNorm,
    Tensor::Gate,
    Tensor::Up,
    Tensor::Down,
];

/// The name a Hugging Face Llama checkpoint gives `tensor` of `layer`, if
/// it has one.
#[must_use]
pub fn file_name(tensor: Tensor, layer: Option<usize>) -> Option<String> {
    let in_layer = |part: &str| layer.map(|layer| format!("model.layers.{layer}.{part}.weight"));
    match tensor {
        Tensor::Embedding => Some("model.embed_tokens.weight".to_owned()),
        Tensor::AttentionNorm => in_layer("input_layernorm"),
        Tensor::Query => in_layer("self_attn.q_proj"),
        Tensor::Key => in_layer("self_attn.k_proj"),
        Tensor::Value => in_layer("self_attn.v_proj"),
        Tensor::Output => in_layer("self_attn.o_proj"),
        Tensor::FeedForwardNorm => in_layer("post_attention_layernorm"),
        Tensor::Gate => in_layer("mlp.gate_proj"),
        Tensor::Up => in_layer("mlp.up_proj"),
        Tensor::Down => in_layer("mlp.down_proj"),
        Tensor::FinalNorm => Some("model.norm.weight".to_owned()),
        Tensor::Classifier => Some("lm_head.weight".to_owned()),
        Tensor::RotaryCosines | Tensor::RotarySines => None,
    }
}

/// Where a row of the model's weights stands in the file: the tensor, by
/// the file's name for it, and the row of that tensor. A norm is one row,
/// the whole of its one-dimensional tensor.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RowOrigin<'a> {
    /// The tensor's name in the file.
    pub tensor: &'a str,
    /// The row of it: the index of its outermost dimension, 0 for a
    /// one-dimensional tensor.
    pub row: usize,
}

/// A weight of the model and the file's tensor it is read from.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Entry<'a> {
    tensor: Tensor,
    layer: Option<usize>,
    view: TensorView<'a>,
    format: FloatFormat,
    /// The file it is in, among the checkpoint's.
    file: usize,
}

/// The tensors of a checkpoint, matched to the model of a configuration.
///
/// Every tensor of the checkpoint is a weight of the model and every weight
/// is a tensor of the checkpoint, in whichever of its files, of the shape
/// the configuration asks for and of a floating-point type an `f32` holds
/// exactly. The tensors stay views of their files in their own type; a row
/// is converted when it is asked for, so that a model need not exist a
/// second time in `f32` to be read.
///
/// The rows of the query and key weights are reordered within each head
/// ([`pairing`](super::pairing)), so that the forward pass of this crate,
/// which turns adjacent pairs, turns the pairs the checkpoint was trained
/// to turn. [`origin`](Self::origin) traces each row of the model back to
/// its tensor, and [`Checkpoint::file_of`] the tensor to its file.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LlamaTensors<'a> {
    shape: Shape,
    tied: bool,
    /// The checkpoint's files.
    files: Vec<String>,
    /// In the order of [`LAYER_TENSORS`] within each layer, the embedding
    /// first and the final norm and classifier last.
    entries: Vec<Entry<'a>>,
}

impl<'a> LlamaTensors<'a> {
    /// Matches the tensors of `checkpoint` to the weights of the model
    /// `config` describes.
    ///
    /// # Errors
    ///
    /// Fails if a weight has no tensor (the first in the order above), if
    /// a tensor is no weight (the first in the checkpoint's order), or if a
    /// tensor's shape or type is not the one the weight needs.
    pub fn new(config: &LlamaConfig, checkpoint: &Checkpoint<'a>) -> Result<Self, TensorsError> {
        let shape = config.shape;
        let mut weights = vec![(Tensor::Embedding, None)];
        for layer in 0..shape.layers() {
            weights.extend(LAYER_TENSORS.iter().map(|&tensor| (tensor, Some(layer))));
        }
        weights.push((Tensor::FinalNorm, None));
        if !config.tied_embeddings {
            weights.push((Tensor::Classifier, None));
        }
        let mut names = Vec::with_capacity(weights.len());
        let mut entries = Vec::with_capacity(weights.len());
        for (tensor, layer) in weights {
            let name = file_name(tensor, layer).expect("every weight read has a name");
            let (file, view) = checkpoint
                .located(&name)
                .ok_or_else(|| TensorsError::Missing { name: name.clone() })?;
            let format = view.dtype().float_format().ok_or_else(|| TensorsError::NotFloat {
                name: name.clone(),
                dtype: view.dtype(),
            })?;
            let expected = file_shape(&shape, tensor);
            if view.shape() != expected.as_slice() {
                return Err(TensorsError::WrongShape {
                    name,
                    expected,
                    found: view.shape().to_vec(),
                });
            }
            entries.push(Entry { tensor, layer, view: view.clone(), format, file });
            names.push(name);
        }
        names.sort_unstable();
        if let Some((_, unread)) = checkpoint.tensors().find(|(_, view)| {
            names.binary_search_by(|name| name.as_str().cmp(view.name())).is_err()
        }) {
            return Err(TensorsError::Unread { name: unread.name().to_owned() });
        }
        let files = checkpoint.files().to_vec();
        Ok(Self { shape, tied: config.tied_embeddings, files, entries })
    }

    /// The shape of the model.
    #[must_use]
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The entry of `tensor` of `layer`; the embedding's for a tied
    /// classifier.
    fn entry(&self, tensor: Tensor, layer: Option<usize>) -> Option<&Entry<'a>> {
        let layers = self.shape.layers();
        let after_layers = 1 + LAYER_TENSORS.len() * layers;
        let index = match (tensor, layer) {
            (Tensor::Embedding, None) => 0,
            (Tensor::Classifier, None) if self.tied => 0,
            (Tensor::FinalNorm, None) => after_layers,
            (Tensor::Classifier, None) => after_layers + 1,
            (_, Some(layer)) if layer < layers => {
                let within = LAYER_TENSORS.iter().position(|&candidate| candidate == tensor)?;
                1 + LAYER_TENSORS.len() * layer + within
            }
            _ => return None,
        };
        let entry = &self.entries[index];
        debug_assert!(entry.layer == layer && (entry.tensor == tensor || self.tied));
        Some(entry)
    }

    /// The rows of `tensor` of `layer` as the model has them: a norm is one
    /// row. `None` if the model has no such weight.
    #[must_use]
    pub fn rows(&self, tensor: Tensor, layer: Option<usize>) -> Option<usize> {
        let entry = self.entry(tensor, layer)?;
        Some(if entry.view.shape().len() == 1 { 1 } else { entry.view.rows() })
    }

    /// Where row `row` of `tensor` of `layer`, as the model has it, stands
    /// in the file, or `None` if the model has no such row. The rows of the
    /// query and key weights are reordered within each head; every other
    /// row is the file's row of the same index, and a tied classifier's
    /// rows are the embedding's.
    #[must_use]
    pub fn origin(
        &self,
        tensor: Tensor,
        layer: Option<usize>,
        row: usize,
    ) -> Option<RowOrigin<'_>> {
        let entry = self.entry(tensor, layer)?;
        if row >= self.rows(tensor, layer)? {
            return None;
        }
        let file_row = match entry.tensor {
            Tensor::Query | Tensor::Key => pairing::file_row(row, self.shape.head_width()),
            _ => row,
        };
        Some(RowOrigin { tensor: entry.view.name(), row: file_row })
    }

    /// Converts row `row` of `tensor` of `layer`, as the model has it, into
    /// `output`.
    ///
    /// # Errors
    ///
    /// Fails if an element is infinite or not a number.
    ///
    /// # Panics
    ///
    /// Panics if the model has no such row, or `output` is not as long as
    /// the row.
    pub fn read_row(
        &self,
        tensor: Tensor,
        layer: Option<usize>,
        row: usize,
        output: &mut [f32],
    ) -> Result<(), TensorsError> {
        let origin = self.origin(tensor, layer, row).expect("a row of the model");
        let entry = self.entry(tensor, layer).expect("a weight of the model");
        let bytes = if entry.view.shape().len() == 1 {
            entry.view.bytes()
        } else {
            entry.view.row_bytes(origin.row)
        };
        entry.format.decode(bytes, output);
        match output.iter().position(|value| !value.is_finite()) {
            Some(column) => {
                let size = entry.format.dtype().size();
                let element = origin.row * output.len() + column;
                Err(TensorsError::NotFinite {
                    name: origin.tensor.to_owned(),
                    row: origin.row,
                    column,
                    file: self.files[entry.file].clone(),
                    offset: entry.view.offset() + (element * size) as u64,
                })
            }
            None => Ok(()),
        }
    }

    /// The whole of `tensor` of `layer` as a matrix of `f32`.
    fn matrix(&self, tensor: Tensor, layer: Option<usize>) -> Result<FloatMatrix, TensorsError> {
        let entry = self.entry(tensor, layer).expect("a weight of the model");
        let (rows, columns) = (entry.view.rows(), entry.view.columns());
        let mut entries = vec![0.0; rows * columns];
        for (row, output) in entries.chunks_exact_mut(columns).enumerate() {
            self.read_row(tensor, layer, row, output)?;
        }
        Ok(FloatMatrix::new(rows, columns, entries).expect("rows × columns"))
    }

    /// The whole of the norm `tensor` of `layer`.
    fn vector(&self, tensor: Tensor, layer: Option<usize>) -> Result<Vec<f32>, TensorsError> {
        let mut entries = vec![0.0; self.shape.width()];
        self.read_row(tensor, layer, 0, &mut entries)?;
        Ok(entries)
    }

    /// The model, every weight converted to `f32`, with the constants of
    /// `config`.
    ///
    /// # Errors
    ///
    /// Fails if an element is infinite or not a number.
    pub fn float_model(&self, config: &LlamaConfig) -> Result<FloatModel, TensorsError> {
        let layers = (0..self.shape.layers())
            .map(|layer| {
                let at = Some(layer);
                Ok(LayerWeights {
                    attention_norm: self.vector(Tensor::AttentionNorm, at)?,
                    query: self.matrix(Tensor::Query, at)?,
                    key: self.matrix(Tensor::Key, at)?,
                    value: self.matrix(Tensor::Value, at)?,
                    output: self.matrix(Tensor::Output, at)?,
                    feed_forward_norm: self.vector(Tensor::FeedForwardNorm, at)?,
                    gate: self.matrix(Tensor::Gate, at)?,
                    up: self.matrix(Tensor::Up, at)?,
                    down: self.matrix(Tensor::Down, at)?,
                })
            })
            .collect::<Result<Vec<_>, TensorsError>>()?;
        let weights = FloatWeights {
            embedding: self.matrix(Tensor::Embedding, None)?,
            layers,
            final_norm: self.vector(Tensor::FinalNorm, None)?,
            classifier: if self.tied {
                Classifier::Tied
            } else {
                Classifier::Separate(self.matrix(Tensor::Classifier, None)?)
            },
        };
        // Every tensor was held to the shape when the checkpoint was
        // indexed, so the weights fit it.
        Ok(FloatModel::new(self.shape, config.constants, weights)
            .expect("weights of the shapes the index checked"))
    }
}

/// The shape the file's tensor of `tensor` has in a model of `shape`.
fn file_shape(shape: &Shape, tensor: Tensor) -> Vec<usize> {
    let (width, hidden, key_value) = (shape.width(), shape.hidden(), shape.key_value_width());
    match tensor {
        Tensor::Embedding | Tensor::Classifier => vec![shape.vocabulary(), width],
        Tensor::AttentionNorm | Tensor::FeedForwardNorm | Tensor::FinalNorm => vec![width],
        Tensor::Query | Tensor::Output => vec![width, width],
        Tensor::Key | Tensor::Value => vec![key_value, width],
        Tensor::Gate | Tensor::Up => vec![hidden, width],
        Tensor::Down => vec![width, hidden],
        Tensor::RotaryCosines | Tensor::RotarySines => unreachable!("no file tensor"),
    }
}
