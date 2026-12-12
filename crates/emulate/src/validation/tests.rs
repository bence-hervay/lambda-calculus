//! Files of logits written, read back and refused, and comparisons.

use super::*;
use crate::model::{Position, TokenId};

fn record(token: u32, position: u32, logits: &[f32]) -> LogitsRecord {
    LogitsRecord {
        token: TokenId::new(token),
        position: Position(position),
        logits: logits.to_vec(),
    }
}

fn file() -> LogitsFile {
    LogitsFile {
        vocabulary: 3,
        records: vec![record(1, 0, &[0.5, -1.0, 2.0]), record(7, 1, &[3.0, 3.0, 1.0])],
    }
}

fn bytes(file: &LogitsFile) -> Vec<u8> {
    let mut bytes = Vec::new();
    write_logits(file, &mut bytes).expect("a file that fits the format");
    bytes
}

#[test]
fn a_file_of_logits_reads_back_as_it_was_written() {
    let written = bytes(&file());
    assert_eq!(written.len(), 12 + 2 * (8 + 12));
    assert_eq!(&written[..4], b"LGTS");
    assert_eq!(read_logits(&written), Ok(file()));
}

#[test]
fn malformed_files_of_logits_are_refused_with_where() {
    let written = bytes(&file());
    assert_eq!(read_logits(&written[..11]), Err(LogitsFileError::ShortHeader { length: 11 }));
    let mut marked = written.clone();
    marked[0] = b'X';
    assert_eq!(read_logits(&marked), Err(LogitsFileError::WrongMark { found: *b"XGTS" }));
    assert_eq!(
        read_logits(&written[..written.len() - 1]),
        Err(LogitsFileError::WrongLength { expected: 52, found: 51 })
    );
    let mut negative = written.clone();
    negative[32..36].copy_from_slice(&(-1_i32).to_le_bytes());
    assert_eq!(
        read_logits(&negative),
        Err(LogitsFileError::Negative { record: 1, offset: 32, value: -1 })
    );
    let mut infinite = written;
    infinite[48..52].copy_from_slice(&f32::INFINITY.to_le_bytes());
    assert_eq!(
        read_logits(&infinite),
        Err(LogitsFileError::NotFinite { record: 1, token: 2, offset: 48 })
    );
}

#[test]
fn a_record_that_does_not_score_the_vocabulary_is_not_written() {
    let mut broken = file();
    broken.records[1].logits.pop();
    let error = write_logits(&broken, &mut Vec::new()).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
}

#[test]
fn identical_files_agree_in_every_bit() {
    let comparison = compare(&file(), &file()).expect("one vocabulary");
    assert_eq!(comparison.records, 2);
    assert_eq!((comparison.scores, comparison.identical), (6, 6));
    assert_eq!((comparison.largest_difference, comparison.largest_ulps), (0.0, 0));
    assert_eq!((comparison.same_choice, comparison.first_difference), (2, None));
}

#[test]
fn differences_are_measured_in_value_and_in_ulps() {
    let mut other = file();
    other.records[0].logits[0] = f32::from_bits(0.5_f32.to_bits() + 3);
    other.records[1].logits[1] = 4.0;
    let comparison = compare(&file(), &other).expect("one vocabulary");
    assert_eq!(comparison.identical, 4);
    assert_eq!(comparison.largest_difference, 1.0);
    assert_eq!(comparison.same_choice, 1);
    let ulps = compare(
        &LogitsFile { vocabulary: 1, records: vec![record(0, 0, &[-0.0])] },
        &LogitsFile { vocabulary: 1, records: vec![record(0, 0, &[f32::from_bits(1)])] },
    )
    .expect("one vocabulary");
    assert_eq!(ulps.largest_ulps, 1, "zero's two signs are one place");
}

#[test]
fn comparison_stops_where_the_tokens_part() {
    let mut other = file();
    other.records[1].token = TokenId::new(8);
    let comparison = compare(&file(), &other).expect("one vocabulary");
    assert_eq!((comparison.records, comparison.first_difference), (1, Some(1)));
    let mut shorter = file();
    shorter.records.pop();
    let comparison = compare(&file(), &shorter).expect("one vocabulary");
    assert_eq!((comparison.records, comparison.first_difference), (1, Some(1)));
    assert_eq!(
        compare(&file(), &LogitsFile { vocabulary: 4, records: vec![] }),
        Err(DifferentVocabularies { reference: 3, candidate: 4 })
    );
}
