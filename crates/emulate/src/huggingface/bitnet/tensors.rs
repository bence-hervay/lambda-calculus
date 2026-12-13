//! The tensors of a `BitNet` checkpoint, matched to the model of its
//! configuration: the packed matrices as ternary weights with their
//! scales, the embedding and the gains as floats in the file's own type.

use std::fmt;

use super::super::checkpoint::Checkpoint;
use super::config::BitNetConfig;
use super::tensors_error::BitNetTensorsError;
use super::ternary::{TernaryMatrix, TernaryScale};
use crate::model::Shape;
use crate::safetensors::{Dtype, FloatFormat, TensorView};

/// A packed matrix of a layer.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum BitNetMatrix {
    /// `self_attn.q_proj`: the queries, width by width.
    Query,
    /// `self_attn.k_proj`: the keys, the key-value width by the width.
    Key,
    /// `self_attn.v_proj`: the values, the key-value width by the width.
    Value,
    /// `self_attn.o_proj`: the output of attention, width by width.
    Output,
    /// `mlp.gate_proj`: the gate, the hidden width by the width.
    Gate,
    /// `mlp.up_proj`: the hidden layer, the hidden width by the width.
    Up,
    /// `mlp.down_proj`: back to the width, the width by the hidden width.
    Down,
}

impl BitNetMatrix {
    /// Every packed matrix of a layer, in the order of their names in the
    /// file within each part.
    pub const ALL: [Self; 7] =
        [Self::Query, Self::Key, Self::Value, Self::Output, Self::Gate, Self::Up, Self::Down];

    /// The matrix's name in a layer of the file, before `.weight`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Query => "self_attn.q_proj",
            Self::Key => "self_attn.k_proj",
            Self::Value => "self_attn.v_proj",
            Self::Output => "self_attn.o_proj",
            Self::Gate => "mlp.gate_proj",
            Self::Up => "mlp.up_proj",
            Self::Down => "mlp.down_proj",
        }
    }

    /// The rows and columns of the matrix in a model of `shape`, unpacked.
    #[must_use]
    pub const fn size(self, shape: &Shape) -> (usize, usize) {
        match self {
            Self::Query | Self::Output => (shape.width(), shape.width()),
            Self::Key | Self::Value => (shape.key_value_width(), shape.width()),
            Self::Gate | Self::Up => (shape.hidden(), shape.width()),
            Self::Down => (shape.width(), shape.hidden()),
        }
    }
}

impl fmt::Display for BitNetMatrix {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.pad(self.name())
    }
}

/// A gain of a normalisation in a layer. A `BitNet` has four a layer where a
/// Llama has two: besides the norms before attention and before the
/// feed-forward part, one inside each, named `sub_norm`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum BitNetNorm {
    /// `input_layernorm`, the width wide.
    Input,
    /// `self_attn.attn_sub_norm`, the width wide.
    AttentionSub,
    /// `post_attention_layernorm`, the width wide.
    PostAttention,
    /// `mlp.ffn_sub_norm`, the hidden width wide.
    FeedForwardSub,
}

impl BitNetNorm {
    /// Every gain of a layer.
    pub const ALL: [Self; 4] =
        [Self::Input, Self::AttentionSub, Self::PostAttention, Self::FeedForwardSub];

    /// The gain's name in a layer of the file, before `.weight`.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Input => "input_layernorm",
            Self::AttentionSub => "self_attn.attn_sub_norm",
            Self::PostAttention => "post_attention_layernorm",
            Self::FeedForwardSub => "mlp.ffn_sub_norm",
        }
    }

    /// The gain's width in a model of `shape`.
    #[must_use]
    pub const fn width(self, shape: &Shape) -> usize {
        match self {
            Self::FeedForwardSub => shape.hidden(),
            Self::Input | Self::AttentionSub | Self::PostAttention => shape.width(),
        }
    }
}

impl fmt::Display for BitNetNorm {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.pad(self.name())
    }
}

/// The name of packed matrix `matrix` of layer `layer` in the file.
#[must_use]
pub fn matrix_name(matrix: BitNetMatrix, layer: usize) -> String {
    format!("model.layers.{layer}.{}.weight", matrix.name())
}

/// The name of the scale of packed matrix `matrix` of layer `layer`.
#[must_use]
pub fn scale_name(matrix: BitNetMatrix, layer: usize) -> String {
    format!("model.layers.{layer}.{}.weight_scale", matrix.name())
}

/// The name of gain `norm` of layer `layer` in the file.
#[must_use]
pub fn norm_name(norm: BitNetNorm, layer: usize) -> String {
    format!("model.layers.{layer}.{}.weight", norm.name())
}

/// The embedding's name in the file.
pub const EMBEDDING: &str = "model.embed_tokens.weight";

/// The final gain's name in the file.
pub const FINAL_NORM: &str = "model.norm.weight";

/// A tensor of floats kept in the file's own type: the embedding or a
/// gain. A row is converted to `f32` when it is asked for.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FloatTensor<'a> {
    view: TensorView<'a>,
    format: FloatFormat,
    /// The file of the checkpoint it is in.
    file: String,
}

impl<'a> FloatTensor<'a> {
    /// The tensor's name in the file.
    #[must_use]
    pub fn name(&self) -> &str {
        self.view.name()
    }

    /// The tensor as the file has it.
    #[must_use]
    pub const fn view(&self) -> &TensorView<'a> {
        &self.view
    }

    /// The type of its elements.
    #[must_use]
    pub const fn format(&self) -> FloatFormat {
        self.format
    }

    /// The file of the checkpoint it is in.
    #[must_use]
    pub fn file(&self) -> &str {
        &self.file
    }

    /// The rows: one for a gain.
    #[must_use]
    pub fn rows(&self) -> usize {
        if self.view.shape().len() == 1 { 1 } else { self.view.rows() }
    }

    /// The entries of a row.
    #[must_use]
    pub fn columns(&self) -> usize {
        self.view.shape().last().copied().unwrap_or(1)
    }

    /// Converts row `row` into `output`: for a gain, row 0 is all of it.
    ///
    /// # Errors
    ///
    /// Fails if an element is infinite or not a number.
    ///
    /// # Panics
    ///
    /// Panics if there is no such row, or `output` is not as long as a row.
    pub fn read_row(&self, row: usize, output: &mut [f32]) -> Result<(), BitNetTensorsError> {
        assert!(row < self.rows(), "a row of the tensor");
        let bytes =
            if self.view.shape().len() == 1 { self.view.bytes() } else { self.view.row_bytes(row) };
        self.format.decode(bytes, output);
        match output.iter().position(|value| !value.is_finite()) {
            Some(column) => {
                let element = row * output.len() + column;
                Err(BitNetTensorsError::NotFinite {
                    name: self.name().to_owned(),
                    row,
                    column,
                    file: self.file.clone(),
                    offset: self.view.offset() + (element * self.format.dtype().size()) as u64,
                })
            }
            None => Ok(()),
        }
    }
}

/// The weights of one layer: seven packed matrices and four gains.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BitNetLayer<'a> {
    /// In the order of [`BitNetMatrix::ALL`].
    matrices: Vec<TernaryMatrix<'a>>,
    /// In the order of [`BitNetNorm::ALL`].
    norms: Vec<FloatTensor<'a>>,
}

impl<'a> BitNetLayer<'a> {
    /// Packed matrix `matrix`.
    #[must_use]
    pub fn matrix(&self, matrix: BitNetMatrix) -> &TernaryMatrix<'a> {
        let index = BitNetMatrix::ALL.iter().position(|&each| each == matrix).expect("every");
        &self.matrices[index]
    }

    /// Gain `norm`.
    #[must_use]
    pub fn norm(&self, norm: BitNetNorm) -> &FloatTensor<'a> {
        let index = BitNetNorm::ALL.iter().position(|&each| each == norm).expect("every");
        &self.norms[index]
    }
}

/// The tensors of a `BitNet` checkpoint, matched to the model of its
/// configuration.
///
/// Every tensor of the checkpoint is a weight of the model and every
/// weight a tensor of the checkpoint, in whichever of its files, of the
/// shape and type the configuration asks for:
///
/// | tensor | type | shape |
/// |--------|------|-------|
/// | [`EMBEDDING`] | a float an `f32` holds | vocabulary × width |
/// | each layer's [`BitNetMatrix`], `….weight` | `U8`, four weights a byte | a quarter of the matrix's rows × its columns |
/// | each layer's [`BitNetMatrix`], `….weight_scale` | a float an `f32` holds | `[1]` |
/// | each layer's [`BitNetNorm`] | a float an `f32` holds | its width |
/// | [`FINAL_NORM`] | a float an `f32` holds | width |
///
/// The classifier is the embedding: the configuration's embeddings are
/// tied. The packed matrices become [`TernaryMatrix`]es, each byte checked
/// to hold no code 3 and each scale to be finite and not negative; nothing
/// is widened that need not be: the packed bytes and the floats stay those
/// of the file, and a row is decoded when it is asked for.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BitNetTensors<'a> {
    shape: Shape,
    embedding: FloatTensor<'a>,
    layers: Vec<BitNetLayer<'a>>,
    final_norm: FloatTensor<'a>,
}

/// Finds the tensor `name` of `checkpoint`, with its file's name.
fn find<'c, 'a>(
    checkpoint: &'c Checkpoint<'a>,
    name: &str,
) -> Result<(&'c TensorView<'a>, &'c str), BitNetTensorsError> {
    let (file, view) = checkpoint
        .located(name)
        .ok_or_else(|| BitNetTensorsError::Missing { name: name.to_owned() })?;
    Ok((view, checkpoint.files()[file].as_str()))
}

/// The float tensor `name` of `checkpoint`, of shape `shape`.
fn float_tensor<'a>(
    checkpoint: &Checkpoint<'a>,
    name: &str,
    shape: &[usize],
) -> Result<FloatTensor<'a>, BitNetTensorsError> {
    let (view, file) = find(checkpoint, name)?;
    let format = view.dtype().float_format().ok_or_else(|| BitNetTensorsError::NotFloat {
        name: name.to_owned(),
        dtype: view.dtype(),
    })?;
    if view.shape() != shape {
        return Err(BitNetTensorsError::WrongShape {
            name: name.to_owned(),
            expected: shape.to_vec(),
            found: view.shape().to_vec(),
        });
    }
    Ok(FloatTensor { view: view.clone(), format, file: file.to_owned() })
}

/// Packed matrix `matrix` of layer `layer` of `checkpoint`, with its scale.
fn ternary_matrix<'a>(
    checkpoint: &Checkpoint<'a>,
    shape: &Shape,
    matrix: BitNetMatrix,
    layer: usize,
) -> Result<TernaryMatrix<'a>, BitNetTensorsError> {
    let name = matrix_name(matrix, layer);
    let (rows, columns) = matrix.size(shape);
    let (view, file) = find(checkpoint, &name)?;
    if view.dtype() != Dtype::U8 {
        return Err(BitNetTensorsError::NotPacked { name, dtype: view.dtype() });
    }
    match *view.shape() {
        [found, found_columns] if found_columns == columns && found != rows / 4 => {
            return Err(BitNetTensorsError::NotAQuarter { name, matrix_rows: rows, found });
        }
        [found, found_columns] if found == rows / 4 && found_columns == columns => {}
        _ => {
            return Err(BitNetTensorsError::WrongShape {
                name,
                expected: vec![rows / 4, columns],
                found: view.shape().to_vec(),
            });
        }
    }
    let scale_tensor = float_tensor(checkpoint, &scale_name(matrix, layer), &[1])?;
    let scale = TernaryScale::new(scale_tensor.format, scale_tensor.view.bytes());
    let value = scale.value();
    if !value.is_finite() || value < 0.0 {
        return Err(BitNetTensorsError::InvalidScale {
            name: scale_tensor.name().to_owned(),
            value,
            file: scale_tensor.file,
            offset: scale_tensor.view.offset(),
        });
    }
    TernaryMatrix::new(rows, columns, view.bytes(), scale).map_err(|invalid| {
        BitNetTensorsError::NotTernary {
            name: name.clone(),
            row: invalid.row,
            column: invalid.column,
            file: file.to_owned(),
            offset: view.offset() + invalid.byte as u64,
        }
    })
}

impl<'a> BitNetTensors<'a> {
    /// Matches the tensors of `checkpoint` to the weights of the `BitNet`
    /// `config` describes.
    ///
    /// # Errors
    ///
    /// Fails if a weight has no tensor or a tensor is no weight; if a
    /// tensor's type or shape is not the one its weight needs, a packed
    /// matrix's rows in particular not a quarter of its matrix's; if a
    /// packed byte holds the code 3; or if a scale is not finite or is
    /// negative. Each error names the first such tensor: the embedding,
    /// then each layer's gains and matrices in their order, then the final
    /// gain, and for a tensor no weight, the first in the checkpoint.
    pub fn new(
        config: &BitNetConfig,
        checkpoint: &Checkpoint<'a>,
    ) -> Result<Self, BitNetTensorsError> {
        let shape = config.shape;
        let mut names = vec![EMBEDDING.to_owned(), FINAL_NORM.to_owned()];
        let embedding = float_tensor(checkpoint, EMBEDDING, &[shape.vocabulary(), shape.width()])?;
        let mut layers = Vec::with_capacity(shape.layers());
        for layer in 0..shape.layers() {
            let norms = BitNetNorm::ALL
                .iter()
                .map(|&norm| {
                    float_tensor(checkpoint, &norm_name(norm, layer), &[norm.width(&shape)])
                })
                .collect::<Result<Vec<_>, _>>()?;
            let matrices = BitNetMatrix::ALL
                .iter()
                .map(|&matrix| ternary_matrix(checkpoint, &shape, matrix, layer))
                .collect::<Result<Vec<_>, _>>()?;
            names.extend(BitNetNorm::ALL.iter().map(|&norm| norm_name(norm, layer)));
            for matrix in BitNetMatrix::ALL {
                names.push(matrix_name(matrix, layer));
                names.push(scale_name(matrix, layer));
            }
            layers.push(BitNetLayer { matrices, norms });
        }
        let final_norm = float_tensor(checkpoint, FINAL_NORM, &[shape.width()])?;
        names.sort_unstable();
        if let Some((_, unread)) = checkpoint.tensors().find(|(_, view)| {
            names.binary_search_by(|name| name.as_str().cmp(view.name())).is_err()
        }) {
            return Err(BitNetTensorsError::Unread { name: unread.name().to_owned() });
        }
        Ok(Self { shape, embedding, layers, final_norm })
    }

    /// The shape of the model.
    #[must_use]
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The embedding, which is also the classifier.
    #[must_use]
    pub const fn embedding(&self) -> &FloatTensor<'a> {
        &self.embedding
    }

    /// The layers, in order.
    #[must_use]
    pub fn layers(&self) -> &[BitNetLayer<'a>] {
        &self.layers
    }

    /// The gain of the final normalisation.
    #[must_use]
    pub const fn final_norm(&self) -> &FloatTensor<'a> {
        &self.final_norm
    }
}
