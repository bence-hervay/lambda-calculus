//! The readers on files the tests build: every part lands where it
//! belongs, and every way a file can be wrong is refused where it is
//! wrong.

use super::super::*;
use crate::model::{
    Classifier, Constants, FloatMatrix, FloatModel, FloatWeights, LayerWeights, Shape, ShapeError,
    Size, Sizes, Tensor, TokenId,
};

/// Two layers, two heads sharing one key-value head of width two, five
/// tokens, three positions.
const SIZES: Sizes = Sizes {
    width: 4,
    hidden: 6,
    layers: 2,
    heads: 2,
    key_value_heads: 1,
    vocabulary: 5,
    context: 3,
};

/// A matrix whose every entry says where it is: `tag + entry / 8`.
fn tagged(tag: f32, rows: usize, columns: usize) -> FloatMatrix {
    let entries = (0..rows * columns).map(|entry| tag + entry as f32 / 8.0).collect();
    FloatMatrix::new(rows, columns, entries).expect("rows × columns entries")
}

/// A model of `sizes` whose every weight is distinct, with a separate
/// classifier if asked.
fn model(sizes: Sizes, separate: bool) -> FloatModel {
    let shape = Shape::new(sizes).expect("sizes that fit");
    let (width, hidden, key_value) = (shape.width(), shape.hidden(), shape.key_value_width());
    let layers = (0..shape.layers())
        .map(|layer| {
            let tag = 100.0 * (layer + 1) as f32;
            LayerWeights {
                attention_norm: tagged(tag + 1.0, 1, width).entries().to_vec(),
                query: tagged(tag + 2.0, width, width),
                key: tagged(tag + 3.0, key_value, width),
                value: tagged(tag + 4.0, key_value, width),
                output: tagged(tag + 5.0, width, width),
                feed_forward_norm: tagged(tag + 6.0, 1, width).entries().to_vec(),
                gate: tagged(tag + 7.0, hidden, width),
                up: tagged(tag + 8.0, hidden, width),
                down: tagged(tag + 9.0, width, hidden),
            }
        })
        .collect();
    let classifier = if separate {
        Classifier::Separate(tagged(-50.0, shape.vocabulary(), width))
    } else {
        Classifier::Tied
    };
    let weights = FloatWeights {
        embedding: tagged(-10.0, shape.vocabulary(), width),
        layers,
        final_norm: tagged(-20.0, 1, width).entries().to_vec(),
        classifier,
    };
    FloatModel::new(shape, Constants::LLAMA, weights).expect("weights of the shape's sizes")
}

/// A table for `sizes` whose every entry is distinct.
fn rotary(sizes: Sizes) -> StoredRotary {
    let pairs = sizes.width / sizes.heads / 2;
    let count = pairs * sizes.context;
    let cosines = (0..count).map(|entry| entry as f32 / 4.0).collect();
    let sines = (0..count).map(|entry| -(entry as f32) / 4.0).collect();
    StoredRotary::new(pairs, cosines, sines).expect("whole rows")
}

/// The checkpoint file of `model` with `rotary`.
fn file(model: &FloatModel, rotary: &StoredRotary) -> Vec<u8> {
    let mut bytes = Vec::new();
    write_checkpoint(model, rotary, &mut bytes).expect("a model that fits the format");
    bytes
}

/// The header of `sizes` with the vocabulary's sign as given.
fn header(values: [i32; 7]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

#[test]
fn a_checkpoint_reads_back_as_it_was_written() {
    for separate in [false, true] {
        let model = model(SIZES, separate);
        let table = rotary(SIZES);
        let bytes = file(&model, &table);
        let shape = Shape::new(SIZES).expect("fits");
        assert_eq!(Some(bytes.len() as u64), checkpoint_length(&shape, separate));
        let read = read_checkpoint(&bytes).expect("a well-formed file");
        assert_eq!(read.model, model);
        assert_eq!(read.rotary, table);
    }
}

#[test]
fn the_header_and_the_tensors_are_where_the_format_puts_them() {
    let bytes = file(&model(SIZES, false), &rotary(SIZES));
    let word =
        |index: usize| i32::from_le_bytes(bytes[4 * index..4 * index + 4].try_into().unwrap());
    assert_eq!((0..7).map(word).collect::<Vec<_>>(), [4, 6, 2, 2, 1, 5, 3]);
    let float =
        |index: usize| f32::from_le_bytes(bytes[4 * index..4 * index + 4].try_into().unwrap());
    // The embedding first, then the attention gains of layer 0 and of
    // layer 1, then the queries of layer 0.
    assert_eq!(float(7), -10.0);
    assert_eq!(float(7 + 20), 101.0);
    assert_eq!(float(7 + 24), 201.0);
    assert_eq!(float(7 + 28), 102.0);
    // A separate classifier makes the vocabulary negative and comes last.
    let separate = file(&model(SIZES, true), &rotary(SIZES));
    assert_eq!(i32::from_le_bytes(separate[20..24].try_into().unwrap()), -5);
    let last = separate.len() - 4;
    assert_eq!(f32::from_le_bytes(separate[last..].try_into().unwrap()), -50.0 + 19.0 / 8.0);
}

#[test]
fn a_file_shorter_than_the_header_is_refused_with_its_length() {
    let bytes = file(&model(SIZES, false), &rotary(SIZES));
    for length in [0, 1, 4, 27] {
        assert_eq!(
            read_checkpoint(&bytes[..length]),
            Err(CheckpointError::ShortHeader { length: length as u64 })
        );
    }
}

#[test]
fn the_versioned_formats_are_refused_by_name() {
    let mut bytes = 0x616b_3432_u32.to_le_bytes().to_vec();
    assert_eq!(read_checkpoint(&bytes), Err(CheckpointError::Versioned { version: None }));
    bytes.extend_from_slice(&2_i32.to_le_bytes());
    bytes.extend_from_slice(&[0; 40]);
    assert_eq!(read_checkpoint(&bytes), Err(CheckpointError::Versioned { version: Some(2) }));
    assert!(read_checkpoint(&bytes).unwrap_err().to_string().contains("version 2"));
}

#[test]
fn a_size_that_is_not_positive_is_refused_by_name() {
    let good = [4, 6, 2, 2, 1, 5, 3];
    for (index, &size) in Size::ALL.iter().enumerate() {
        for value in [0, -1, i32::MIN] {
            if size == Size::Vocabulary && value != 0 {
                continue; // a negative vocabulary is a separate classifier
            }
            let mut values = good;
            values[index] = value;
            assert_eq!(
                read_checkpoint(&header(values)),
                Err(CheckpointError::NotPositive { size, value }),
                "{size} = {value}"
            );
        }
    }
}

#[test]
fn sizes_that_do_not_fit_together_are_refused() {
    let refused = |values| read_checkpoint(&header(values));
    assert_eq!(
        refused([6, 6, 2, 4, 1, 5, 3]),
        Err(CheckpointError::Shape(ShapeError::HeadsDoNotDivideWidth { width: 6, heads: 4 }))
    );
    assert_eq!(
        refused([12, 6, 2, 3, 2, 5, 3]),
        Err(CheckpointError::Shape(ShapeError::KeyValueHeadsDoNotDivideHeads {
            heads: 3,
            key_value_heads: 2
        }))
    );
    assert_eq!(
        refused([6, 6, 2, 2, 1, 5, 3]),
        Err(CheckpointError::Shape(ShapeError::OddHeadWidth { head_width: 3 }))
    );
}

#[test]
fn sizes_too_large_to_count_are_refused_before_anything_is_allocated() {
    let huge = i32::MAX;
    assert_eq!(
        read_checkpoint(&header([1 << 30, huge, huge, 2, 1, huge, huge])),
        Err(CheckpointError::TooLarge)
    );
    // Large but countable: the length is compared, and nothing allocated.
    let expected =
        checkpoint_length(&Shape::new(Sizes { width: 1 << 20, ..SIZES }).expect("fits"), false)
            .expect("countable");
    assert_eq!(
        read_checkpoint(&header([1 << 20, 6, 2, 2, 1, 5, 3])),
        Err(CheckpointError::WrongLength { expected, found: 28 })
    );
}

#[test]
fn a_file_of_the_wrong_length_is_refused_with_both_lengths() {
    let bytes = file(&model(SIZES, false), &rotary(SIZES));
    let expected = bytes.len() as u64;
    for length in [28, bytes.len() - 4, bytes.len() - 1] {
        assert_eq!(
            read_checkpoint(&bytes[..length]),
            Err(CheckpointError::WrongLength { expected, found: length as u64 })
        );
    }
    let mut longer = bytes.clone();
    longer.push(0);
    assert_eq!(
        read_checkpoint(&longer),
        Err(CheckpointError::WrongLength { expected, found: expected + 1 })
    );
    // A tied file whose header claims a separate classifier is too short.
    let mut claimed = bytes;
    claimed[20..24].copy_from_slice(&(-5_i32).to_le_bytes());
    assert!(matches!(read_checkpoint(&claimed), Err(CheckpointError::WrongLength { .. })));
}

#[test]
fn a_weight_that_is_not_finite_is_refused_with_its_tensor_layer_and_offset() {
    let bytes = file(&model(SIZES, true), &rotary(SIZES));
    // Entry 3 of the key of layer 1: past the header, the embedding (20),
    // the attention gains (8), the queries (32) and layer 0's key (8).
    let offset = 28 + 4 * (20 + 8 + 32 + 8 + 3);
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut broken = bytes.clone();
        broken[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        assert_eq!(
            read_checkpoint(&broken),
            Err(CheckpointError::NotFinite {
                tensor: Tensor::Key,
                layer: Some(1),
                entry: 3,
                offset: offset as u64,
                bits: value.to_bits(),
            })
        );
    }
    let last = bytes.len() - 4;
    let mut broken = bytes;
    broken[last..].copy_from_slice(&f32::NAN.to_le_bytes());
    let error = read_checkpoint(&broken).unwrap_err();
    assert!(matches!(
        error,
        CheckpointError::NotFinite { tensor: Tensor::Classifier, layer: None, entry: 19, .. }
    ));
    assert!(error.to_string().contains("entry 19 of the classifier"), "{error}");
}

#[test]
fn the_writer_refuses_a_table_that_does_not_cover_the_model() {
    let short = StoredRotary::new(1, vec![0.0; 2], vec![0.0; 2]).expect("whole rows");
    let error = write_checkpoint(&model(SIZES, false), &short, &mut Vec::new()).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
}

/// The pieces of the three specials, a byte and three texts.
fn small_pieces() -> Pieces {
    let piece = |text: &str, score: f32| Piece { bytes: text.as_bytes().to_vec(), score };
    Pieces::new(
        vec![
            piece("<unk>", 0.0),
            piece("\n<s>\n", 0.0),
            piece("\n</s>\n", 0.0),
            piece("<0x00>", 0.0),
            piece(" ", -1.0),
            piece("a", -2.0),
            piece(" a", -0.5),
        ],
        6,
    )
    .expect("pieces of one to six bytes")
}

fn tokenizer_file(pieces: &Pieces) -> Vec<u8> {
    let mut bytes = Vec::new();
    write_tokenizer(pieces, &mut bytes).expect("pieces that fit the format");
    bytes
}

#[test]
fn a_tokenizer_reads_back_as_it_was_written() {
    let pieces = small_pieces();
    let bytes = tokenizer_file(&pieces);
    assert_eq!(bytes.len() as u64, tokenizer_length(&pieces));
    assert_eq!(read_tokenizer(&bytes, 7), Ok(pieces));
    assert_eq!(&bytes[..4], &6_i32.to_le_bytes());
    assert_eq!(&bytes[4..8], &0.0_f32.to_le_bytes());
    assert_eq!(&bytes[8..12], &5_i32.to_le_bytes());
    assert_eq!(&bytes[12..17], b"<unk>");
}

/// The error `read_tokenizer` gives on `bytes` for seven tokens.
fn refusal(bytes: &[u8]) -> TokenizerError {
    read_tokenizer(bytes, 7).expect_err("a malformed file")
}

#[test]
fn a_truncated_tokenizer_is_refused_with_the_field_and_the_token() {
    let bytes = tokenizer_file(&small_pieces());
    let truncated = |length: usize| refusal(&bytes[..length]).kind;
    assert_eq!(
        truncated(0),
        TokenizerErrorKind::Truncated {
            field: TokenizerField::MaximumLength,
            token: None,
            needed: 4,
            remaining: 0
        }
    );
    assert_eq!(
        truncated(6),
        TokenizerErrorKind::Truncated {
            field: TokenizerField::Score,
            token: Some(TokenId::new(0)),
            needed: 4,
            remaining: 2
        }
    );
    assert_eq!(
        truncated(10),
        TokenizerErrorKind::Truncated {
            field: TokenizerField::Length,
            token: Some(TokenId::new(0)),
            needed: 4,
            remaining: 2
        }
    );
    assert_eq!(
        truncated(14),
        TokenizerErrorKind::Truncated {
            field: TokenizerField::Piece,
            token: Some(TokenId::new(0)),
            needed: 5,
            remaining: 2
        }
    );
    let error = refusal(&bytes[..bytes.len() - 1]);
    assert_eq!(error.offset, bytes.len() as u64 - 2);
    assert!(matches!(
        error.kind,
        TokenizerErrorKind::Truncated {
            field: TokenizerField::Piece,
            token: Some(token),
            ..
        } if token == TokenId::new(6)
    ));
    // Fewer tokens than the model's vocabulary is a truncation too.
    assert!(matches!(
        read_tokenizer(&bytes, 8).unwrap_err().kind,
        TokenizerErrorKind::Truncated {
            field: TokenizerField::Score,
            token: Some(token),
            ..
        } if token == TokenId::new(7)
    ));
}

#[test]
fn bytes_after_the_last_token_are_refused() {
    let mut bytes = tokenizer_file(&small_pieces());
    let end = bytes.len() as u64;
    bytes.extend_from_slice(b"xyz");
    assert_eq!(
        refusal(&bytes),
        TokenizerError { offset: end, kind: TokenizerErrorKind::TrailingBytes { count: 3 } }
    );
    // More tokens in the file than the model has is the same.
    let bytes = tokenizer_file(&small_pieces());
    assert!(matches!(
        read_tokenizer(&bytes, 6).unwrap_err().kind,
        TokenizerErrorKind::TrailingBytes { count: 10 }
    ));
}

#[test]
fn lengths_out_of_range_are_refused_with_the_token() {
    let bytes = tokenizer_file(&small_pieces());
    let mut negative = bytes.clone();
    negative[..4].copy_from_slice(&(-1_i32).to_le_bytes());
    assert_eq!(
        refusal(&negative),
        TokenizerError { offset: 0, kind: TokenizerErrorKind::NegativeMaximumLength { value: -1 } }
    );
    for length in [0, -3, 7, i32::MAX] {
        let mut broken = bytes.clone();
        broken[8..12].copy_from_slice(&length.to_le_bytes());
        assert_eq!(
            refusal(&broken),
            TokenizerError {
                offset: 8,
                kind: TokenizerErrorKind::PieceLength {
                    token: TokenId::new(0),
                    length,
                    maximum: 6
                }
            }
        );
    }
    // Lowering the maximum below a piece refuses that piece.
    let mut lowered = bytes;
    lowered[..4].copy_from_slice(&5_i32.to_le_bytes());
    assert_eq!(
        refusal(&lowered),
        TokenizerError {
            offset: 34,
            kind: TokenizerErrorKind::PieceLength { token: TokenId::new(2), length: 6, maximum: 5 }
        }
    );
}

#[test]
fn a_score_that_is_not_finite_is_refused_with_its_offset() {
    let bytes = tokenizer_file(&small_pieces());
    // The score of token 1: after the maximum (4) and token 0 (4 + 4 + 5).
    let offset = 17;
    let mut broken = bytes;
    broken[offset..offset + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert_eq!(
        refusal(&broken),
        TokenizerError {
            offset: offset as u64,
            kind: TokenizerErrorKind::NotFiniteScore {
                token: TokenId::new(1),
                bits: f32::NAN.to_bits()
            }
        }
    );
    assert!(refusal(&broken).to_string().starts_with("at byte 17: the score of token 1"));
}

#[test]
fn pieces_refuse_what_a_file_could_not_hold() {
    let piece = |bytes: &[u8], score| Piece { bytes: bytes.to_vec(), score };
    assert_eq!(
        Pieces::new(vec![piece(b"a", 0.0), piece(b"", 0.0)], 4),
        Err(PiecesError::EmptyPiece { token: TokenId::new(1) })
    );
    assert_eq!(
        Pieces::new(vec![piece(b"abc", 0.0)], 2),
        Err(PiecesError::PieceTooLong { token: TokenId::new(0), length: 3, maximum: 2 })
    );
    assert_eq!(
        Pieces::new(vec![piece(b"a", f32::INFINITY)], 2),
        Err(PiecesError::NotFiniteScore { token: TokenId::new(0) })
    );
}
