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

fn ids(numbers: &[u32]) -> Vec<TokenId> {
    numbers.iter().copied().map(TokenId::new).collect()
}

#[test]
fn a_case_s_ids_are_its_prompt_s_and_the_generated_ones() {
    let read = parse_case_ids(b"1, 2 3\n4,5\n").expect("ids");
    assert_eq!(read, CaseIds { prompt: ids(&[1, 2, 3]), generated: ids(&[4, 5]) });
    let alone = parse_case_ids(b"7").expect("a prompt alone");
    assert_eq!(alone, CaseIds { prompt: ids(&[7]), generated: Vec::new() });
}

#[test]
fn malformed_ids_are_refused_with_their_line() {
    assert!(matches!(parse_case_ids(b""), Err(CaseProblem::NoPrompt)));
    assert!(matches!(parse_case_ids(b"\n1 2\n"), Err(CaseProblem::NoPrompt)));
    assert!(matches!(parse_case_ids(b"1 \xff"), Err(CaseProblem::NotUtf8)));
    let bad = parse_case_ids(b"1 2\n3 x 4\n");
    assert!(matches!(bad, Err(CaseProblem::NotAnId { line: 2, ref word }) if word == "x"));
    let large = parse_case_ids(b"4294967296\n");
    assert!(matches!(large, Err(CaseProblem::NotAnId { line: 1, .. })));
    let negative = parse_case_ids(b"-1\n");
    assert!(matches!(negative, Err(CaseProblem::NotAnId { line: 1, .. })));
}

#[test]
fn rows_are_read_in_either_precision() {
    let single = [1.5_f32, -2.0, 0.25, 8.0];
    let bytes: Vec<u8> = single.iter().flat_map(|number| number.to_le_bytes()).collect();
    let shape = RowsShape { rows: 2, columns: 2, precision: Precision::Single };
    assert_eq!(parse_rows(&bytes, shape).expect("rows"), [[1.5, -2.0], [0.25, 8.0]]);
    let double = [0.1_f64, 1e300, -3.0];
    let bytes: Vec<u8> = double.iter().flat_map(|number| number.to_le_bytes()).collect();
    let shape = RowsShape { rows: 1, columns: 3, precision: Precision::Double };
    assert_eq!(parse_rows(&bytes, shape).expect("rows"), [double]);
    let empty = RowsShape { rows: 0, columns: 3, precision: Precision::Double };
    assert!(parse_rows(&[], empty).expect("no rows").is_empty());
}

#[test]
fn rows_of_another_length_or_beyond_counting_are_refused() {
    let shape = RowsShape { rows: 2, columns: 3, precision: Precision::Single };
    let short = parse_rows(&[0; 23], shape);
    assert!(matches!(short, Err(CaseProblem::WrongLength { bytes: 23, .. })));
    assert!(matches!(parse_rows(&[0; 25], shape), Err(CaseProblem::WrongLength { .. })));
    let huge = RowsShape { rows: usize::MAX, columns: 3, precision: Precision::Double };
    assert!(matches!(parse_rows(&[], huge), Err(CaseProblem::TooLarge { .. })));
    let wide = RowsShape { rows: 1, columns: usize::MAX, precision: Precision::Single };
    assert!(matches!(parse_rows(&[], wide), Err(CaseProblem::TooLarge { .. })));
}

#[test]
fn a_reference_s_cases_are_read_from_their_directories_and_say_which_file_failed() {
    let reference = std::env::temp_dir().join(format!("reference-{}", std::process::id()));
    let write = |path: &str, bytes: &[u8]| {
        let path = reference.join(path);
        std::fs::create_dir_all(path.parent().expect("a directory")).expect("a directory");
        std::fs::write(path, bytes).expect("a scratch file");
    };
    write("case-01/ids.txt", b"1 2\n3\n");
    write("case-01/prompt.txt", b"Once upon\n");
    write("case-01/steps.f32", &[0; 8]);
    write("case-00/ids.txt", b"1 y\n");
    write("notes.txt", b"not a case");
    let cases = reference_cases(&reference, None).expect("the cases");
    let names: Vec<String> = cases.iter().map(ReferenceCase::name).collect();
    assert_eq!(names, ["case-00", "case-01"]);
    let chosen = reference_cases(&reference, Some(&["case-01".to_owned()])).expect("one case");
    assert_eq!(chosen, [cases[1].clone()]);
    let case = &cases[1];
    assert_eq!(case.ids().expect("ids").generated, ids(&[3]));
    assert_eq!(case.prompt().expect("the prompt"), "Once upon");
    let shape = RowsShape { rows: 1, columns: 2, precision: Precision::Single };
    assert_eq!(case.rows("steps.f32", shape).expect("rows"), [[0.0, 0.0]]);
    assert!(case.has("steps.f32") && !case.has("steps.f64"));
    let missing = case.rows("steps.f64", shape).expect_err("no such file");
    assert!(missing.is_unreadable() && missing.path.ends_with("case-01/steps.f64"));
    let malformed = cases[0].ids().expect_err("a word that is no id");
    assert!(!malformed.is_unreadable());
    assert!(malformed.to_string().ends_with("case-00/ids.txt: line 1: `y` is no id"));
    let nowhere = reference_cases(&reference.join("nowhere"), None).expect_err("no directory");
    assert!(nowhere.is_unreadable());
    std::fs::remove_dir_all(&reference).expect("the scratch directory removed");
}
