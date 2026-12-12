//! llama2.c's legacy checkpoint: a header of seven sizes, then every
//! weight as a little-endian `f32`.
//!
//! The header is seven little-endian `i32`: the width, the hidden width,
//! the layers, the heads, the key-value heads, the vocabulary and the
//! context, in that order. A negative vocabulary says that the classifier
//! is a matrix of its own, stored last; a positive one that the embedding
//! scores the tokens. Then come the tensors, each of every layer one
//! after the other, a matrix row after row with a row an output:
//!
//! | tensor              | entries                          |
//! |---------------------|----------------------------------|
//! | embedding           | vocabulary × width               |
//! | attention norm      | layers × width                   |
//! | query               | layers × width × width           |
//! | key                 | layers × key-value width × width |
//! | value               | layers × key-value width × width |
//! | output              | layers × width × width           |
//! | feed-forward norm   | layers × width                   |
//! | gate (`w1`)         | layers × hidden × width          |
//! | down (`w2`)         | layers × width × hidden          |
//! | up (`w3`)           | layers × hidden × width          |
//! | final norm          | width                            |
//! | rotary cosines      | context × head width / 2         |
//! | rotary sines        | context × head width / 2         |
//! | classifier          | vocabulary × width, if separate  |
//!
//! The reader works out the length the header asks for, checks it against
//! the file's before it allocates anything, and refuses a weight that is
//! not finite, saying where it is.

use std::io::{self, Write};

use super::checkpoint_error::CheckpointError;
use super::cursor::Cursor;
use super::rotary::StoredRotary;
use crate::model::{
    Classifier, Constants, FloatMatrix, FloatModel, FloatWeights, LayerWeights, Shape, Size, Sizes,
    Tensor,
};

/// The bytes of the header: seven `i32`.
pub const HEADER_BYTES: usize = 28;

/// The first four bytes of llama2.c's versioned formats, read as a
/// little-endian `u32`: `"ak42"`.
const VERSIONED_MARK: u32 = 0x616b_3432;

/// A model read from a checkpoint, with the table of rotary positions the
/// file carries.
#[derive(Clone, PartialEq, Debug)]
pub struct Checkpoint {
    /// The model, with llama2.c's [`Constants::LLAMA`].
    pub model: FloatModel,
    /// The table of rotary positions stored in the file.
    pub rotary: StoredRotary,
}

/// Where a tensor's entries are, and how many.
#[derive(Clone, Copy)]
struct Extent {
    tensor: Tensor,
    /// Whether every layer has one, stored one after the other.
    per_layer: bool,
    rows: usize,
    columns: usize,
}

/// The tensors of a checkpoint of `shape`, in the order of the file.
fn layout(shape: &Shape, separate_classifier: bool) -> Vec<Extent> {
    let (width, hidden, key_value) = (shape.width(), shape.hidden(), shape.key_value_width());
    let pairs = shape.head_width() / 2;
    let layer = |tensor, rows, columns| Extent { tensor, per_layer: true, rows, columns };
    let once = |tensor, rows, columns| Extent { tensor, per_layer: false, rows, columns };
    let mut tensors = vec![
        once(Tensor::Embedding, shape.vocabulary(), width),
        layer(Tensor::AttentionNorm, 1, width),
        layer(Tensor::Query, width, width),
        layer(Tensor::Key, key_value, width),
        layer(Tensor::Value, key_value, width),
        layer(Tensor::Output, width, width),
        layer(Tensor::FeedForwardNorm, 1, width),
        layer(Tensor::Gate, hidden, width),
        layer(Tensor::Down, width, hidden),
        layer(Tensor::Up, hidden, width),
        once(Tensor::FinalNorm, 1, width),
        once(Tensor::RotaryCosines, shape.context(), pairs),
        once(Tensor::RotarySines, shape.context(), pairs),
    ];
    if separate_classifier {
        tensors.push(once(Tensor::Classifier, shape.vocabulary(), width));
    }
    tensors
}

/// The bytes a checkpoint of `shape` has, or `None` if a `u64` cannot
/// count them.
#[must_use]
pub fn checkpoint_length(shape: &Shape, separate_classifier: bool) -> Option<u64> {
    let layers = shape.layers() as u64;
    layout(shape, separate_classifier).iter().try_fold(HEADER_BYTES as u64, |length, extent| {
        let entries = (extent.rows as u64).checked_mul(extent.columns as u64)?;
        let entries = if extent.per_layer { entries.checked_mul(layers)? } else { entries };
        length.checked_add(entries.checked_mul(4)?)
    })
}

/// Reads the sizes of the header.
fn header(cursor: &mut Cursor<'_>, length: u64) -> Result<(Shape, bool), CheckpointError> {
    let mut values = [0_i32; 7];
    for value in &mut values {
        *value = cursor.i32().ok_or(CheckpointError::ShortHeader { length })?;
    }
    if u32::from_le_bytes(values[0].to_le_bytes()) == VERSIONED_MARK {
        return Err(CheckpointError::Versioned { version: Some(values[1]) });
    }
    let mut sizes = [0_usize; 7];
    let mut separate_classifier = false;
    for ((&size, &value), slot) in Size::ALL.iter().zip(&values).zip(&mut sizes) {
        let value = match (size, value) {
            (Size::Vocabulary, negative) if negative < 0 => {
                separate_classifier = true;
                negative.unsigned_abs()
            }
            (_, positive) if positive > 0 => positive.unsigned_abs(),
            (size, value) => return Err(CheckpointError::NotPositive { size, value }),
        };
        *slot = value as usize;
    }
    let [width, hidden, layers, heads, key_value_heads, vocabulary, context] = sizes;
    let shape =
        Shape::new(Sizes { width, hidden, layers, heads, key_value_heads, vocabulary, context })?;
    Ok((shape, separate_classifier))
}

/// Reads a checkpoint in llama2.c's legacy format.
///
/// # Errors
///
/// Fails if the header is short, marks a versioned file, or gives sizes
/// that are not positive or do not fit together; if the file is not
/// exactly as long as the sizes ask for; or if a weight is not finite.
pub fn read_checkpoint(bytes: &[u8]) -> Result<Checkpoint, CheckpointError> {
    let length = bytes.len() as u64;
    let mut cursor = Cursor::new(bytes);
    if bytes.len() >= 4 && Cursor::new(bytes).u32() == Some(VERSIONED_MARK) {
        let version = Cursor::new(&bytes[4..]).i32();
        return Err(CheckpointError::Versioned { version });
    }
    let (shape, separate_classifier) = header(&mut cursor, length)?;
    let expected =
        checkpoint_length(&shape, separate_classifier).ok_or(CheckpointError::TooLarge)?;
    if expected != length {
        return Err(CheckpointError::WrongLength { expected, found: length });
    }
    let mut tensors = Vec::new();
    for extent in layout(&shape, separate_classifier) {
        let copies = if extent.per_layer { shape.layers() } else { 1 };
        let mut matrices = Vec::with_capacity(copies);
        for layer in 0..copies {
            let layer = extent.per_layer.then_some(layer);
            matrices.push(matrix(&mut cursor, extent, layer)?);
        }
        tensors.push(matrices);
    }
    debug_assert_eq!(cursor.remaining(), 0, "the length was checked");
    let classifier = if separate_classifier {
        Classifier::Separate(single(tensors.pop()))
    } else {
        Classifier::Tied
    };
    let Ok(
        [
            embedding,
            attention_norm,
            query,
            key,
            value,
            output,
            feed_forward_norm,
            gate,
            down,
            up,
            final_norm,
            cosines,
            sines,
        ],
    ) = <[Vec<FloatMatrix>; 13]>::try_from(tensors)
    else {
        unreachable!("the layout has thirteen tensors besides the classifier")
    };
    let mut layers = Vec::with_capacity(shape.layers());
    let mut parts = (
        attention_norm.into_iter(),
        query.into_iter(),
        key.into_iter(),
        value.into_iter(),
        output.into_iter(),
        feed_forward_norm.into_iter(),
        gate.into_iter(),
        down.into_iter(),
        up.into_iter(),
    );
    for _ in 0..shape.layers() {
        let next = |matrices: &mut std::vec::IntoIter<FloatMatrix>| {
            matrices.next().unwrap_or_else(|| unreachable!("one matrix a layer"))
        };
        layers.push(LayerWeights {
            attention_norm: next(&mut parts.0).entries().to_vec(),
            query: next(&mut parts.1),
            key: next(&mut parts.2),
            value: next(&mut parts.3),
            output: next(&mut parts.4),
            feed_forward_norm: next(&mut parts.5).entries().to_vec(),
            gate: next(&mut parts.6),
            down: next(&mut parts.7),
            up: next(&mut parts.8),
        });
    }
    let final_norm = single(Some(final_norm)).entries().to_vec();
    let weights =
        FloatWeights { embedding: single(Some(embedding)), layers, final_norm, classifier };
    let model = FloatModel::new(shape, Constants::LLAMA, weights)
        .unwrap_or_else(|error| unreachable!("the tensors have the header's sizes: {error}"));
    let (cosines, sines) = (single(Some(cosines)), single(Some(sines)));
    let rotary = StoredRotary::new(
        shape.head_width() / 2,
        cosines.entries().to_vec(),
        sines.entries().to_vec(),
    )
    .unwrap_or_else(|error| unreachable!("the table has the header's sizes: {error}"));
    Ok(Checkpoint { model, rotary })
}

/// The one matrix of a tensor that is stored once.
fn single(matrices: Option<Vec<FloatMatrix>>) -> FloatMatrix {
    matrices
        .and_then(|mut matrices| matrices.pop())
        .unwrap_or_else(|| unreachable!("a tensor stored once is one matrix"))
}

/// Reads one matrix of `extent`, of layer `layer` if it has layers.
fn matrix(
    cursor: &mut Cursor<'_>,
    extent: Extent,
    layer: Option<usize>,
) -> Result<FloatMatrix, CheckpointError> {
    let count = extent.rows * extent.columns;
    let mut entries = Vec::with_capacity(count);
    for entry in 0..count {
        let offset = cursor.offset();
        let value = cursor.f32().unwrap_or_else(|| unreachable!("the length was checked"));
        if !value.is_finite() {
            return Err(CheckpointError::NotFinite {
                tensor: extent.tensor,
                layer,
                entry: entry as u64,
                offset,
                bits: value.to_bits(),
            });
        }
        entries.push(value);
    }
    Ok(FloatMatrix::new(extent.rows, extent.columns, entries)
        .unwrap_or_else(|error| unreachable!("as many entries as asked for: {error}")))
}

/// Writes `model` with the table `rotary` as a checkpoint in llama2.c's
/// legacy format, which [`read_checkpoint`] reads back as it was: what a
/// test builds its files with. The file has [`checkpoint_length`] bytes.
///
/// # Errors
///
/// Fails if the model's sizes do not fit in the header's `i32`, if the
/// table does not cover the model's context and pairs, or if writing
/// fails; the first two as [`io::ErrorKind::InvalidInput`].
pub fn write_checkpoint(
    model: &FloatModel,
    rotary: &StoredRotary,
    writer: &mut impl Write,
) -> io::Result<()> {
    let shape = model.shape();
    let invalid = |message: String| io::Error::new(io::ErrorKind::InvalidInput, message);
    if rotary.pairs() != shape.head_width() / 2 || rotary.positions() != shape.context() {
        return Err(invalid(format!(
            "a table of {} positions of {} pairs, for a model of {} positions of {} pairs",
            rotary.positions(),
            rotary.pairs(),
            shape.context(),
            shape.head_width() / 2
        )));
    }
    let weights = model.weights();
    let separate = matches!(weights.classifier, Classifier::Separate(_));
    for &size in &Size::ALL {
        let value = i32::try_from(shape.sizes().get(size))
            .map_err(|_| invalid(format!("the {size} does not fit in an i32")))?;
        let value = if size == Size::Vocabulary && separate { -value } else { value };
        writer.write_all(&value.to_le_bytes())?;
    }
    let mut floats = |entries: &[f32]| -> io::Result<()> {
        for entry in entries {
            writer.write_all(&entry.to_le_bytes())?;
        }
        Ok(())
    };
    floats(weights.embedding.entries())?;
    let each = |part: fn(&LayerWeights) -> &[f32]| weights.layers.iter().map(part);
    let parts: [fn(&LayerWeights) -> &[f32]; 9] = [
        |layer| &layer.attention_norm,
        |layer| layer.query.entries(),
        |layer| layer.key.entries(),
        |layer| layer.value.entries(),
        |layer| layer.output.entries(),
        |layer| &layer.feed_forward_norm,
        |layer| layer.gate.entries(),
        |layer| layer.down.entries(),
        |layer| layer.up.entries(),
    ];
    for part in parts {
        for entries in each(part) {
            floats(entries)?;
        }
    }
    floats(&weights.final_norm)?;
    floats(rotary.cosines())?;
    floats(rotary.sines())?;
    if let Classifier::Separate(classifier) = &weights.classifier {
        floats(classifier.entries())?;
    }
    Ok(())
}
