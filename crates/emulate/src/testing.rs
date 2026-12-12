//! What the tests of several modules build.

use crate::llama2c::{Piece, Pieces};
use crate::model::{
    Classifier, Constants, FloatMatrix, FloatModel, FloatWeights, LayerWeights, Shape, Sizes,
};
use crate::sampling::SplitMix64;

/// A random model of a small shape with weights of about the size trained
/// ones have.
pub(crate) fn random_model(seed: u64) -> FloatModel {
    let shape = Shape::new(Sizes {
        width: 16,
        hidden: 24,
        layers: 2,
        heads: 4,
        key_value_heads: 2,
        vocabulary: 20,
        context: 12,
    })
    .expect("fits");
    let mut generator = SplitMix64::new(seed);
    let mut draw = |rows: usize, columns: usize, size: f64| {
        let entries = (0..rows * columns)
            .map(|_| ((generator.next_unit() * 2.0 - 1.0) * size) as f32)
            .collect();
        FloatMatrix::new(rows, columns, entries).expect("rows × columns")
    };
    let layers = (0..2)
        .map(|_| LayerWeights {
            attention_norm: draw(1, 16, 1.0).entries().iter().map(|x| 1.0 + x / 2.0).collect(),
            query: draw(16, 16, 0.5),
            key: draw(8, 16, 0.5),
            value: draw(8, 16, 0.5),
            output: draw(16, 16, 0.3),
            feed_forward_norm: draw(1, 16, 1.0).entries().iter().map(|x| 1.0 + x / 2.0).collect(),
            gate: draw(24, 16, 0.4),
            up: draw(24, 16, 0.4),
            down: draw(16, 24, 0.3),
        })
        .collect();
    let weights = FloatWeights {
        embedding: draw(20, 16, 1.0),
        layers,
        final_norm: vec![1.0; 16],
        classifier: Classifier::Tied,
    };
    FloatModel::new(shape, Constants::LLAMA, weights).expect("weights that fit")
}

/// llama2.c's pieces: its three specials, the 256 bytes, then `texts`
/// from token 259 on.
pub(crate) fn pieces(texts: &[(&str, f32)]) -> Pieces {
    let piece = |bytes: &[u8], score| Piece { bytes: bytes.to_vec(), score };
    let mut all = vec![piece(b"<unk>", 0.0), piece(b"\n<s>\n", 0.0), piece(b"\n</s>\n", 0.0)];
    all.extend((0..=u8::MAX).map(|byte| piece(format!("<0x{byte:02X}>").as_bytes(), 0.0)));
    all.extend(texts.iter().map(|&(text, score)| piece(text.as_bytes(), score)));
    Pieces::new(all, 8).expect("pieces of one to eight bytes")
}

/// Token 259 is a space, then `a`, `b`, ` a`, `ab` and ` ab`.
pub(crate) const TEXTS: [(&str, f32); 6] =
    [(" ", -1.0), ("a", -2.0), ("b", -3.0), (" a", -0.5), ("ab", -0.7), (" ab", -0.6)];
