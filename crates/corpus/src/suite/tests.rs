use std::collections::HashSet;
use std::io::Write;

use flate2::Compression;
use flate2::write::GzEncoder;
use lambda_syntax::LineNumber;
use lambda_term::TermStore;

use super::*;
use crate::external::pairs::{PairsError, PairsErrorKind};
use crate::text::ReadErrorKind;
use crate::{Case, CaseError, Error, Mark};

/// A hand-written suite with the given text, for the errors no embedded
/// suite has.
fn written(source: &'static str) -> Suite {
    Suite {
        name: "broken",
        description: "for a test",
        case_count: 2,
        content: Content::Written(source),
    }
}

/// An external suite of the given lines.
fn pairs(lines: &str) -> Suite {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(lines.as_bytes()).expect("writing to memory succeeds");
    let compressed = encoder.finish().expect("writing to memory succeeds");
    let compressed: &'static [u8] = Box::leak(compressed.into_boxed_slice());
    Suite {
        name: "broken",
        description: "for a test",
        case_count: 3,
        content: Content::Pairs(compressed),
    }
}

#[test]
fn the_suites_are_the_collections_then_the_external_suite() {
    let (written, external) = SUITES.split_at(COLLECTIONS.len());
    for (suite, collection) in written.iter().zip(&COLLECTIONS) {
        assert_eq!(suite.name(), collection.name());
        assert_eq!(suite.origin(), Origin::HandWritten);
        assert!(suite.content == Content::Written(collection.source()), "{}", suite.name());
    }
    let [external] = external else {
        panic!("one external suite: {external:?}");
    };
    assert_eq!(external.name(), strong_reduction_tests::NAME);
    assert_eq!(external.origin(), Origin::External);
    assert_eq!(external.case_count(), strong_reduction_tests::CASE_COUNT);

    let names: HashSet<&str> = SUITES.iter().map(Suite::name).collect();
    assert_eq!(names.len(), SUITES.len(), "no name is used twice");
    for suite in &SUITES {
        assert!(!suite.description().is_empty(), "{}", suite.name());
        assert!(!suite.description().ends_with('.'), "a description is a phrase");
    }
}

#[test]
fn suites_are_found_by_name() {
    for expected in &SUITES {
        assert_eq!(Suite::named(expected.name()), Some(expected));
    }
    for unknown in ["", "numbers", "Combinators", "strong-reduction-tests:1"] {
        assert_eq!(Suite::named(unknown), None, "{unknown:?}");
    }
}

#[test]
fn every_suite_yields_as_many_cases_as_it_counts_and_each_knows_its_suite() {
    for suite in &SUITES {
        let mut cases = suite.cases();
        assert_eq!(cases.suite(), suite);
        let mut names = HashSet::new();
        let mut count = 0;
        for case in &mut cases {
            let case = case.unwrap_or_else(|error| panic!("{error}"));
            assert_eq!(case.suite(), suite.name(), "{}", case.name());
            assert!(names.insert(case.name().to_owned()), "{}: {}", suite.name(), case.name());
            count += 1;
        }
        assert_eq!(count, suite.case_count(), "{}", suite.name());
        assert!(cases.next().is_none(), "the cases end for good");
    }
}

#[test]
fn a_hand_written_suite_yields_the_cases_of_its_collection() {
    for (suite, collection) in SUITES.iter().zip(&COLLECTIONS) {
        let cases: Vec<Case> = suite.cases().collect::<Result<_, _>>().unwrap();
        assert_eq!(cases, collection.cases(), "{}", suite.name());
    }
    let external = Suite::named(strong_reduction_tests::NAME).expect("the suite is embedded");
    let first: Vec<Case> = external.cases().take(5).collect::<Result<_, _>>().unwrap();
    let expected: Vec<Case> =
        strong_reduction_tests::cases().take(5).collect::<Result<_, _>>().unwrap();
    assert_eq!(first, expected);
}

/// The rows of the table of hand-written suites in `corpus/README.md`:
/// file, count and topic.
fn readme_rows() -> Vec<(String, usize, String)> {
    let readme = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../corpus/README.md"));
    readme
        .lines()
        .filter(|line| line.starts_with("| `") && line.contains(".txt`"))
        .map(|line| {
            let cells: Vec<&str> = line.split('|').map(str::trim).collect();
            let file = cells[1].trim_matches('`').trim_end_matches(".txt").to_owned();
            let count = cells[2].parse().expect("the count is a number");
            (file, count, cells[3].to_owned())
        })
        .collect()
}

#[test]
fn the_readme_lists_every_hand_written_suite_as_the_code_does() {
    let listed: Vec<(String, usize, String)> = SUITES
        .iter()
        .filter(|suite| suite.origin() == Origin::HandWritten)
        .map(|suite| (suite.name().to_owned(), suite.case_count(), suite.description().to_owned()))
        .collect();
    assert_eq!(readme_rows(), listed);
}

#[test]
fn every_case_of_the_strategies_is_marked_beyond_applicative_order_as_the_readme_says() {
    let strategies = Suite::named("strategies").expect("the suite is embedded");
    for case in strategies.cases() {
        let case = case.unwrap_or_else(|error| panic!("{error}"));
        assert!(case.marks().contains(&Mark::BeyondApplicativeOrder), "{}", case.name());
    }
}

#[test]
fn a_hand_written_suite_that_does_not_read_yields_one_error() {
    let suite = written("case one\nterm λx. y\nnormal λx. x\n");
    let mut cases = suite.cases();
    let error = cases.next().expect("an error").expect_err("the suite does not read");
    assert!(cases.next().is_none());
    assert_eq!(error.suite, suite);
    let SuiteErrorKind::Read(read) = &error.kind else {
        panic!("a hand-written suite fails to read: {error:?}");
    };
    assert!(matches!(read.kind, ReadErrorKind::Syntax(_)), "{read:?}");
    assert_eq!(error.to_string(), "broken:2:10: unbound variable `y`\nterm λx. y\n         ^");
}

#[test]
fn an_external_suite_reports_a_bad_line_and_goes_on() {
    let suite = pairs("0010 0010\n0010\n0100100010 0010\n");
    let cases: Vec<Result<Case, SuiteError>> = suite.cases().collect();
    assert_eq!(cases.len(), 3);
    assert_eq!(cases[0].as_ref().map(Case::name), Ok("broken:1"));
    assert_eq!(cases[2].as_ref().map(Case::name), Ok("broken:3"));
    assert_eq!(cases[2].as_ref().map(Case::suite), Ok("broken"));
    let error = cases[1].clone().unwrap_err();
    assert_eq!(
        error.kind,
        SuiteErrorKind::Pairs(PairsError {
            line: LineNumber::new(2),
            kind: PairsErrorKind::FieldCount(1),
        })
    );
    assert_eq!(
        error.to_string(),
        "broken: line 2: expected two fields, a term and its normal form, found 1"
    );
}

#[test]
fn an_external_suite_that_cannot_be_decompressed_ends_with_an_error() {
    let suite = Suite { content: Content::Pairs(b"not gzip at all"), ..pairs("") };
    let cases: Vec<Result<Case, SuiteError>> = suite.cases().collect();
    let [Err(SuiteError { kind: SuiteErrorKind::Pairs(error), .. })] = cases.as_slice() else {
        panic!("one error: {cases:?}");
    };
    assert!(matches!(error.kind, PairsErrorKind::Input { .. }), "{error:?}");
}

#[test]
fn both_stages_fail_into_the_crate_error() {
    fn decode_all(suite: &Suite) -> Result<usize, Error> {
        let mut decoded = 0;
        for case in suite.cases() {
            case?.decode(&mut TermStore::new())?;
            decoded += 1;
        }
        Ok(decoded)
    }
    assert_eq!(decode_all(&SUITES[0]), Ok(36));
    let unreadable = written("case one\n");
    assert!(matches!(decode_all(&unreadable), Err(Error::Suite(_))));
    // Bits are taken on trust until a case is decoded.
    let undecodable = pairs("0010 0010\n001 0010\n");
    let Err(Error::Case(CaseError { case, .. })) = decode_all(&undecodable) else {
        panic!("the second case does not decode");
    };
    assert_eq!(case, "broken:2");
    let error = decode_all(&undecodable).unwrap_err();
    assert!(
        error.to_string().starts_with("broken: case `broken:2` (line 2): the term does not decode")
    );
}

#[test]
fn a_suite_is_shown_without_its_content() {
    let shown = format!("{:?}", SUITES[0]);
    assert_eq!(shown, "Suite { name: \"combinators\", origin: HandWritten, case_count: 36, .. }");
    let external = format!("{:?}", SUITES[COLLECTIONS.len()]);
    assert!(external.len() < 100, "{external}");
}
