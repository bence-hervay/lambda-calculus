//! A `BitNet` as the pass reads it: the reader's tensors, the gains
//! decoded once and every float checked to be finite.

use crate::huggingface::bitnet::{
    BitNetConfig, BitNetMatrix, BitNetNorm, BitNetTensors, BitNetTensorsError, FloatTensor,
    TernaryMatrix,
};
use crate::model::{Constants, Shape};

/// The weights of one layer: seven ternary matrices, packed as the file
/// has them, and four gains in binary32.
#[derive(Clone, PartialEq, Debug)]
pub struct BitNetModelLayer<'a> {
    /// In the order of [`BitNetMatrix::ALL`].
    matrices: Vec<TernaryMatrix<'a>>,
    /// In the order of [`BitNetNorm::ALL`].
    gains: Vec<Vec<f32>>,
}

impl<'a> BitNetModelLayer<'a> {
    /// Matrix `matrix`.
    #[must_use]
    pub fn matrix(&self, matrix: BitNetMatrix) -> &TernaryMatrix<'a> {
        let index = BitNetMatrix::ALL.iter().position(|&each| each == matrix).expect("every");
        &self.matrices[index]
    }

    /// The gains of normalisation `norm`.
    #[must_use]
    pub fn gains(&self, norm: BitNetNorm) -> &[f32] {
        let index = BitNetNorm::ALL.iter().position(|&each| each == norm).expect("every");
        &self.gains[index]
    }
}

/// A `BitNet` b1.58 ready to be run: its shape and constants, each
/// layer's matrices and gains, the final gains, and the embedding, which
/// is also the classifier.
///
/// The packed matrices and the embedding stay the bytes of the file;
/// the gains are decoded to binary32 once. Every float of the model was
/// checked to be finite when it was made, so a row of the embedding is
/// decoded without a check when the pass asks for it.
#[derive(Clone, PartialEq, Debug)]
pub struct BitNetModel<'a> {
    shape: Shape,
    constants: Constants,
    layers: Vec<BitNetModelLayer<'a>>,
    final_gains: Vec<f32>,
    embedding: FloatTensor<'a>,
}

/// The entries of the one-row tensor `tensor`.
fn gains(tensor: &FloatTensor<'_>) -> Result<Vec<f32>, BitNetTensorsError> {
    let mut values = vec![0.0; tensor.columns()];
    tensor.read_row(0, &mut values)?;
    Ok(values)
}

impl<'a> BitNetModel<'a> {
    /// The model of `config` with the weights `tensors`.
    ///
    /// # Errors
    ///
    /// Fails, naming the tensor, row and column, if an entry of a gain or
    /// of the embedding is infinite or not a number.
    ///
    /// # Panics
    ///
    /// Panics unless `tensors` were matched to `config`.
    pub fn new(
        config: &BitNetConfig,
        tensors: &BitNetTensors<'a>,
    ) -> Result<Self, BitNetTensorsError> {
        assert_eq!(tensors.shape(), &config.shape, "tensors of the configuration's model");
        let layers = tensors
            .layers()
            .iter()
            .map(|layer| {
                Ok(BitNetModelLayer {
                    matrices: BitNetMatrix::ALL.iter().map(|&m| layer.matrix(m).clone()).collect(),
                    gains: BitNetNorm::ALL
                        .iter()
                        .map(|&norm| gains(layer.norm(norm)))
                        .collect::<Result<_, _>>()?,
                })
            })
            .collect::<Result<_, BitNetTensorsError>>()?;
        let final_gains = gains(tensors.final_norm())?;
        let embedding = tensors.embedding().clone();
        let mut row = vec![0.0; embedding.columns()];
        for index in 0..embedding.rows() {
            embedding.read_row(index, &mut row)?;
        }
        Ok(Self {
            shape: config.shape,
            constants: config.constants,
            layers,
            final_gains,
            embedding,
        })
    }

    /// The shape.
    #[must_use]
    pub const fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The normalisations' ε and the rotary base, as binary32.
    #[must_use]
    pub const fn constants(&self) -> Constants {
        self.constants
    }

    /// The layers, first to last.
    #[must_use]
    pub fn layers(&self) -> &[BitNetModelLayer<'a>] {
        &self.layers
    }

    /// The gains of the final normalisation.
    #[must_use]
    pub fn final_gains(&self) -> &[f32] {
        &self.final_gains
    }

    /// The embedding, in the file's own type.
    #[must_use]
    pub const fn embedding(&self) -> &FloatTensor<'a> {
        &self.embedding
    }

    /// Row `token` of the embedding in binary32, exactly.
    ///
    /// # Panics
    ///
    /// Panics if there is no such row, or `output` is not as long as one.
    pub fn embedding_row(&self, token: usize, output: &mut [f32]) {
        let view = self.embedding.view();
        self.embedding.format().decode(view.row_bytes(token), output);
    }
}
