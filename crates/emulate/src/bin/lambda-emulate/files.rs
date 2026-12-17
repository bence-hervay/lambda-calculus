//! Files every family reads: a file's bytes, ids, ledgers, and a
//! reference's cases and the scores they hold.

use std::path::Path;

use lambda_emulate::TokenId;
use lambda_emulate::evidence::Ledger;
use lambda_emulate::validation::{ReferenceCase, ReferenceCaseError, RowsShape, reference_cases};

use crate::failure::{Failure, file_failed, refused};

/// The bytes of the file at `path`.
pub fn read(path: &Path) -> Result<Vec<u8>, Failure> {
    std::fs::read(path).map_err(|error| file_failed!("{}: {error}", path.display()))
}

/// The bytes of the file `name` of `directory`.
pub fn read_file(directory: &str, name: &str) -> Result<Vec<u8>, Failure> {
    read(&Path::new(directory).join(name))
}

/// Ids written as numbers between commas or white space.
pub fn parse_ids(text: &str) -> Result<Vec<TokenId>, String> {
    text.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|word| !word.is_empty())
        .map(|word| word.parse().map(TokenId::new).map_err(|_| format!("`{word}` is no id")))
        .collect()
}

/// A reference's case failing: a file that cannot be read, or one that is
/// refused.
fn case_failure(error: &ReferenceCaseError) -> Failure {
    if error.is_unreadable() { Failure::file(error.to_string()) } else { refused!("{error}") }
}

/// The two lines of a case's `ids.txt`: the prompt's ids, never none, and
/// the generated ones.
pub fn read_ids(case: &str) -> Result<(Vec<TokenId>, Vec<TokenId>), Failure> {
    let ids = ReferenceCase::new(case).ids().map_err(|error| case_failure(&error))?;
    Ok((ids.prompt, ids.generated))
}

/// The text of a case's `prompt.txt`, without the line's end it closes
/// with.
pub fn read_prompt_text(case: &str) -> Result<String, Failure> {
    ReferenceCase::new(case).prompt().map_err(|error| case_failure(&error))
}

/// The rows of scores of `shape` in the file `name` of a case.
pub fn read_rows(case: &str, name: &str, shape: RowsShape) -> Result<Vec<Vec<f64>>, Failure> {
    ReferenceCase::new(case).rows(name, shape).map_err(|error| case_failure(&error))
}

/// The paths and names of the `case-*` directories of `reference`, by
/// name; only those of `chosen`, if it is given.
pub fn case_directories(
    reference: &str,
    chosen: Option<&[String]>,
) -> Result<Vec<(String, String)>, Failure> {
    let cases =
        reference_cases(Path::new(reference), chosen).map_err(|error| case_failure(&error))?;
    Ok(cases.iter().map(|case| (case.directory().display().to_string(), case.name())).collect())
}

/// The evidence of the ledgers at `paths`, added together. A file that
/// cannot be read is a failure of a file; one that is no ledger is refused.
pub fn read_ledgers<'a>(paths: impl IntoIterator<Item = &'a str>) -> Result<Ledger, Failure> {
    let mut evidence = Ledger::new();
    for path in paths {
        let text =
            std::fs::read_to_string(path).map_err(|error| file_failed!("{path}: {error}"))?;
        evidence.absorb(&Ledger::read(&text).map_err(|error| refused!("{path}: {error}"))?);
    }
    Ok(evidence)
}

/// The ledger at `path` that a run adds its evidence to: the file's, or an
/// empty one if there is no file yet.
pub fn stored_ledger(path: &str) -> Result<Ledger, Failure> {
    if Path::new(path).exists() { read_ledgers([path]) } else { Ok(Ledger::new()) }
}

#[cfg(test)]
mod tests {
    use super::{Ledger, read_ledgers, stored_ledger};
    use crate::failure::Status;

    #[test]
    fn a_missing_ledger_fails_as_a_file_and_a_malformed_one_is_refused() {
        let directory = std::env::temp_dir().join(format!("ledgers-{}", std::process::id()));
        std::fs::create_dir_all(&directory).expect("a scratch directory");
        let path = |name: &str| directory.join(name).to_str().expect("a Unicode path").to_owned();
        let (missing, malformed, empty) = (path("missing.tsv"), path("bad.tsv"), path("empty.tsv"));
        std::fs::write(&malformed, "not a ledger\n").expect("a scratch file");
        let mut written = Vec::new();
        Ledger::new().write(&mut written).expect("a written ledger");
        std::fs::write(&empty, written).expect("a scratch file");
        let missed = read_ledgers([missing.as_str()]).expect_err("a missing file");
        assert_eq!(missed.status, Status::File);
        let refused = read_ledgers([empty.as_str(), malformed.as_str()]).expect_err("refused");
        assert_eq!(refused.status, Status::Refused);
        assert!(refused.message.starts_with(&malformed), "{}", refused.message);
        assert!(read_ledgers([empty.as_str(), empty.as_str()]).is_ok());
        assert!(stored_ledger(&missing).is_ok());
        std::fs::remove_dir_all(&directory).expect("the scratch directory removed");
    }
}
