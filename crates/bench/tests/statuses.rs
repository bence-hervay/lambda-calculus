//! The exit statuses of `lambda-bench` are those of `lambda`: one number
//! for each kind of ending, whichever of the two programs ends that way.

use std::io;

use lambda_bench::Error;
use lambda_bench::command::{NoMatch, Status, parse};
use lambda_bench::compare::Record;
use lambda_bench::reference::{ReferenceError, ReferenceFailure};
use lambda_cli::ExitStatus;

#[test]
fn a_run_ends_with_the_status_lambda_gives_the_same_ending() {
    assert_eq!(Status::Succeeded.code(), ExitStatus::Success.code());
    // A workload that gave the wrong result is a check that did not hold.
    assert_eq!(Status::WorkloadsFailed.code(), ExitStatus::CheckFailed.code());
}

#[test]
fn a_failure_ends_with_the_status_lambda_gives_the_same_kind_of_problem() {
    let file = || io::Error::new(io::ErrorKind::NotFound, "gone");
    let path = || "report.json".to_owned();
    let not_a_report = Record::read("not JSON").expect_err("no report");
    let arguments = parse(["--fast".to_owned()]).expect_err("no such option");
    let cases = [
        (Error::Arguments(arguments), ExitStatus::Usage),
        (
            Error::Selection(NoMatch { filter: "x".to_owned(), known: Vec::new() }),
            ExitStatus::Usage,
        ),
        (Error::Write { destination: path(), error: file() }, ExitStatus::InputOutput),
        (Error::Read { path: path(), error: file() }, ExitStatus::InputOutput),
        (Error::Record { path: path(), error: not_a_report }, ExitStatus::Refused),
        (
            Error::Reference(ReferenceError::Failed {
                path: "nf".to_owned(),
                failure: ReferenceFailure::Start("not found".to_owned()),
            }),
            ExitStatus::InputOutput,
        ),
        (
            Error::Reference(ReferenceError::NotNf {
                path: "nf".to_owned(),
                printed: "hello".to_owned(),
            }),
            ExitStatus::Refused,
        ),
    ];
    for (error, status) in cases {
        assert_eq!(error.code(), status.code(), "{error:?}");
    }
}
