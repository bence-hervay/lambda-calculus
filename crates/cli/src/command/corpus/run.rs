//! `lambda corpus run`: an engine checked against the cases of suites.

use clap::Args;
use lambda_corpus::{Case, Decoded, Expectation, SUITES, Suite};
use lambda_term::TermStore;
use lambda_term::option::named_option;

use crate::engine::{Ending, Engine, EngineArguments, Task};
use crate::error::Error;
use crate::help::{with_default, wrap};
use crate::limit::Limit;
use crate::report::{JsonWriter, Record, Table, Value};
use crate::status::ExitStatus;
use crate::stream::Streams;

/// The fuel of a case that is said to have no normal form, when none is
/// asked for: such a case passes by using all of it.
const DEFAULT_DIVERGENCE_FUEL: u64 = 500;

/// What `lambda corpus run --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Reduce the cases of suites with an engine and report which pass.\n\n\
         A case with a normal form passes if the engine arrives at exactly that term, \
         fails if it arrives at another, and is unfinished if the fuel, or the steps \
         the machine may take reading back, run out first, which says nothing about \
         the engine. A case that is said to have no normal \
         form passes if the engine is still reducing when the divergence fuel runs \
         out, and fails if it finishes.\n\n\
         The report counts the cases of each suite by verdict and then lists the cases \
         that did not pass, or with --cases every case. The exit status is 5 if a case \
         failed, 3 if none failed and one is unfinished, and 0 if all passed.",
    )
}

/// The command line of `lambda corpus run`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda corpus run combinators booleans\n\
                  \x20\x20suite        cases  passed  failed  unfinished\n\
                  \x20\x20combinators     36      36       0           0\n\
                  \x20\x20booleans        31      31       0           0\n\
                  \x20\x20total           67      67       0           0")]
pub struct Arguments {
    /// The suites to run, by the names `lambda corpus list` shows; without any, every suite
    #[arg(value_name = "SUITE")]
    pub suites: Vec<String>,

    /// Which engine reduces the cases.
    #[command(flatten)]
    pub engine: EngineArguments,

    /// The most beta-steps a case with a normal form may take, or `unlimited`.
    #[arg(long, value_name = "STEPS", help = fuel_help(), help_heading = "Reduction")]
    pub fuel: Option<Limit>,

    /// The beta-steps a case without a normal form must still be reducing after
    #[arg(
        long,
        value_name = "STEPS",
        default_value_t = Limit::AtMost(DEFAULT_DIVERGENCE_FUEL),
        help_heading = "Reduction"
    )]
    pub divergence_fuel: Limit,

    /// List every case with its verdict, not only the cases that did not pass
    #[arg(long, help_heading = "Output")]
    pub cases: bool,

    /// Report as JSON
    #[arg(long, help_heading = "Output")]
    pub json: bool,
}

/// The help of `--fuel`, with the defaults the engines really have.
fn fuel_help() -> String {
    with_default(
        "The most beta-steps a case with a normal form may take, or `unlimited`",
        Engine::default_fuels(),
    )
}

/// What a case says about the engine.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Verdict {
    /// The engine did what the case expects.
    Passed,
    /// The engine did something else: it is wrong, or the case is.
    Failed,
    /// The engine did not get to the end of the case within its fuel, or
    /// within the bounds the specification is run in. No verdict.
    Unfinished,
}

named_option! {
    Verdict: "verdict" {
        Passed => "passed",
        Failed => "failed",
        Unfinished => "unfinished",
    }
}

/// How many cases there are of each verdict.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct Tally {
    passed: u64,
    failed: u64,
    unfinished: u64,
}

impl Tally {
    fn count(&mut self, verdict: Verdict) {
        match verdict {
            Verdict::Passed => self.passed += 1,
            Verdict::Failed => self.failed += 1,
            Verdict::Unfinished => self.unfinished += 1,
        }
    }

    fn add(&mut self, other: Self) {
        self.passed += other.passed;
        self.failed += other.failed;
        self.unfinished += other.unfinished;
    }

    const fn cases(self) -> u64 {
        self.passed + self.failed + self.unfinished
    }

    /// The exit status of a run with these counts: a case that failed
    /// decides it before a case that is unfinished.
    const fn status(self) -> ExitStatus {
        if self.failed > 0 {
            ExitStatus::CheckFailed
        } else if self.unfinished > 0 {
            ExitStatus::Unfinished
        } else {
            ExitStatus::Success
        }
    }

    /// The counts, in the order of the columns of the report.
    fn values(self) -> [Value; 4] {
        [self.cases(), self.passed, self.failed, self.unfinished].map(Value::Count)
    }
}

/// The two tasks a case can set: one for a term with a normal form, one
/// for a term without.
struct Tasks {
    normal_form: Task,
    divergence: Task,
}

/// Carries out `lambda corpus run`.
///
/// # Errors
///
/// Fails if a suite is not known or does not read, or if the report
/// cannot be written. Cases that fail or do not finish are no errors:
/// they are the report, and the exit status.
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    // What is wrong with the options is said before anything is run.
    let selection = arguments.engine.selection()?;
    if !selection.reaches_normal_forms() {
        return Err(Error::usage(format!(
            "the corpus states normal forms, and the {selection} stops before it has reached \
             one: choose a strategy that reduces everywhere"
        )));
    }
    let suites: Vec<&Suite> = match arguments.suites.as_slice() {
        [] => SUITES.iter().collect(),
        names => names.iter().map(|name| suite(name)).collect::<Result<_, _>>()?,
    };
    let tasks = Tasks {
        normal_form: Task::new(selection, arguments.fuel),
        divergence: Task::new(selection, Some(arguments.divergence_fuel)),
    };

    let mut by_suite = Table::new(["suite", "cases", "passed", "failed", "unfinished"]);
    let mut listed = Table::new(["verdict", "beta_steps", "suite", "case"]);
    let mut total = Tally::default();
    for suite in suites {
        let mut tally = Tally::default();
        for case in suite.cases() {
            let case = case?;
            let (verdict, beta_steps) = judge(&case, &tasks)?;
            tally.count(verdict);
            if arguments.cases || verdict != Verdict::Passed {
                listed.push([
                    Value::text(verdict.name()),
                    beta_steps.map_or(Value::Absent, Value::Count),
                    Value::text(suite.name()),
                    Value::text(case.name()),
                ]);
            }
        }
        let [cases, passed, failed, unfinished] = tally.values();
        by_suite.push([Value::text(suite.name()), cases, passed, failed, unfinished]);
        total.add(tally);
    }

    if arguments.json {
        let mut json = JsonWriter::new(&mut *streams.output);
        json.begin_object()?;
        tasks.normal_form.record(&Value::Absent).write_members(&mut json)?;
        json.key("divergence_fuel")?;
        match arguments.divergence_fuel {
            Limit::AtMost(steps) => json.number(steps)?,
            Limit::Unlimited => json.null()?,
        }
        json.key("suites")?;
        by_suite.write_json(&mut json)?;
        json.key("total")?;
        let [cases, passed, failed, unfinished] = total.values();
        Record::new()
            .with("cases", cases)
            .with("passed", passed)
            .with("failed", failed)
            .with("unfinished", unfinished)
            .write_json(&mut json)?;
        json.key("cases")?;
        listed.write_json(&mut json)?;
        json.end_object()?;
    } else {
        let [cases, passed, failed, unfinished] = total.values();
        by_suite.push([Value::text("total"), cases, passed, failed, unfinished]);
        by_suite.write_text(streams.output)?;
        if !listed.is_empty() {
            writeln!(streams.output)?;
            listed.write_text(streams.output)?;
        }
    }
    Ok(total.status())
}

/// The suite with the given name.
///
/// # Errors
///
/// Fails, listing the names there are, if no suite has that name.
fn suite(name: &str) -> Result<&'static Suite, Error> {
    Suite::named(name).ok_or_else(|| Error::UnknownSuite {
        given: name.to_owned(),
        known: SUITES.iter().map(Suite::name).collect(),
    })
}

/// Reduces one case in a store of its own and says what that showed,
/// with the number of beta-steps the engine took if it ran.
fn judge(case: &Case, tasks: &Tasks) -> Result<(Verdict, Option<u64>), Error> {
    let mut store = TermStore::new();
    let Decoded { term, expectation } = case.decode(&mut store)?;
    let task = match expectation {
        Expectation::NormalForm(_) => tasks.normal_form,
        Expectation::Diverges => tasks.divergence,
    };
    let run = match task.reduce(&mut store, term, None) {
        Ok(run) => run,
        // The specification is run within bounds: a case outside them is
        // one it does not get to the end of.
        Err(Error::SpecificationRefused { .. }) => return Ok((Verdict::Unfinished, None)),
        Err(error) => return Err(error),
    };
    let verdict = match (expectation, run.ending) {
        (Expectation::NormalForm(expected), Ending::Finished) if run.term == expected => {
            Verdict::Passed
        }
        (Expectation::NormalForm(_), Ending::Finished) => Verdict::Failed,
        (Expectation::NormalForm(_), Ending::OutOfFuel) => Verdict::Unfinished,
        (Expectation::Diverges, Ending::OutOfFuel) => Verdict::Passed,
        (Expectation::Diverges, Ending::Finished) => Verdict::Failed,
        // A term that grows out of the specification's bounds was not seen
        // to the end either way: neither its normal form nor the end of
        // the fuel that stands for divergence.
        (Expectation::NormalForm(_) | Expectation::Diverges, Ending::Outgrown { .. }) => {
            Verdict::Unfinished
        }
        // Nor was a term whose normal form the machine stopped reading back.
        (Expectation::NormalForm(_) | Expectation::Diverges, Ending::OutOfReadBack) => {
            Verdict::Unfinished
        }
    };
    Ok((verdict, Some(run.metrics.beta_steps())))
}

#[cfg(test)]
mod tests {
    use lambda_corpus::text;

    use super::*;
    use crate::engine::{Fuel, ReadBackLimit, Selection, fuel};

    fn tasks(selection: Selection) -> Tasks {
        Tasks {
            normal_form: Task { selection, fuel: fuel(Limit::AtMost(100)) },
            divergence: Task { selection, fuel: fuel(Limit::AtMost(50)) },
        }
    }

    /// The verdict on the one case `source` describes.
    fn verdict(source: &str, selection: Selection) -> (Verdict, Option<u64>) {
        let cases = text::read(source, "examples")
            .unwrap_or_else(|error| panic!("{}", error.render(source)));
        let [case] = cases.as_slice() else { panic!("one case, not {}", cases.len()) };
        judge(case, &tasks(selection)).unwrap()
    }

    const PASSES: &str = "case identity applied\nterm (λx. x) (λy. y)\nnormal λy. y\n";
    const WRONG: &str = "case wrong on purpose\nterm (λx. x) (λy. y)\nnormal λy z. y\n";
    const DIVERGES: &str = "case omega\nterm (λx. x x) (λx. x x)\ndiverges\n";
    const ENDS: &str = "case said to diverge\nterm (λx. x) (λy. y)\ndiverges\n";

    #[test]
    fn every_engine_gives_the_same_verdicts() {
        for selection in Selection::all(ReadBackLimit::DEFAULT)
            .into_iter()
            .filter(|engine| engine.reaches_normal_forms())
        {
            assert_eq!(verdict(PASSES, selection), (Verdict::Passed, Some(1)), "{selection}");
            assert_eq!(verdict(WRONG, selection), (Verdict::Failed, Some(1)), "{selection}");
            assert_eq!(verdict(DIVERGES, selection), (Verdict::Passed, Some(50)), "{selection}");
            assert_eq!(verdict(ENDS, selection), (Verdict::Failed, Some(1)), "{selection}");
        }
    }

    #[test]
    fn a_case_that_needs_more_fuel_is_unfinished() {
        // Church three to the power of four takes more than a hundred steps.
        let source = "case a long one\n\
                      term (λm n. n m) (λf x. f (f (f x))) (λf x. f (f (f (f (f x)))))\n\
                      normal λx. x\n";
        let machine = Selection::Machine(ReadBackLimit::DEFAULT);
        assert_eq!(verdict(source, machine).0, Verdict::Unfinished);
    }

    #[test]
    fn a_case_whose_normal_form_is_not_read_back_is_unfinished_whatever_was_expected() {
        let stopped = Selection::Machine(ReadBackLimit::steps(1));
        for expectation in ["normal λf x. f (f (f (f x)))", "diverges"] {
            let source = format!(
                "case two to the two\nterm (λf x. f (f x)) (λf x. f (f x))\n{expectation}\n"
            );
            assert_eq!(verdict(&source, stopped).0, Verdict::Unfinished, "{expectation}");
            let machine = Selection::Machine(ReadBackLimit::DEFAULT);
            let finished =
                if expectation == "diverges" { Verdict::Failed } else { Verdict::Passed };
            assert_eq!(verdict(&source, machine).0, finished, "{expectation}");
        }
    }

    #[test]
    fn a_case_that_outgrows_the_specification_is_unfinished_whatever_was_expected() {
        // The term gains a copy of the function at every step and passes
        // the size the specification is run on after 283 of them: neither
        // a normal form nor the end of the fuel was seen.
        let grows = Tasks {
            normal_form: Task { selection: Selection::Specification, fuel: Fuel::UNLIMITED },
            divergence: Task { selection: Selection::Specification, fuel: Fuel::UNLIMITED },
        };
        for expectation in ["normal λx. x", "diverges"] {
            let source = format!("case growing\nterm (λx. x x x) (λx. x x x)\n{expectation}\n");
            let cases = text::read(&source, "examples").unwrap();
            let [case] = cases.as_slice() else { panic!("one case, not {}", cases.len()) };
            assert_eq!(
                judge(case, &grows).unwrap(),
                (Verdict::Unfinished, Some(283)),
                "{expectation}"
            );
        }
        // With the fuel of a divergence test it is seen to run that long.
        let source = "case growing\nterm (λx. x x x) (λx. x x x)\ndiverges\n";
        assert_eq!(verdict(source, Selection::Specification), (Verdict::Passed, Some(50)));
    }

    #[test]
    fn an_unknown_suite_is_answered_with_the_names_there_are() {
        assert_eq!(suite("booleans").map(Suite::name).ok(), Some("booleans"));
        let error = suite("numbers").unwrap_err();
        assert_eq!(error.status(), ExitStatus::Refused);
        let message = error.to_string();
        assert!(message.starts_with("the corpus has no suite `numbers`: expected combinators, "));
        assert!(message.ends_with(" or strong-reduction-tests"), "{message}");
    }

    #[test]
    fn a_tally_counts_by_verdict() {
        let mut tally = Tally::default();
        for verdict in [Verdict::Passed, Verdict::Passed, Verdict::Failed, Verdict::Unfinished] {
            tally.count(verdict);
        }
        assert_eq!(tally, Tally { passed: 2, failed: 1, unfinished: 1 });
        assert_eq!(tally.cases(), 4);
        let mut total = tally;
        total.add(tally);
        assert_eq!(total.values(), [8, 4, 2, 2].map(Value::Count));
    }

    #[test]
    fn a_failed_case_decides_the_status_before_an_unfinished_one() {
        let tally = |passed, failed, unfinished| Tally { passed, failed, unfinished };
        assert_eq!(tally(3, 1, 1).status(), ExitStatus::CheckFailed);
        assert_eq!(tally(0, 1, 0).status(), ExitStatus::CheckFailed);
        assert_eq!(tally(3, 0, 1).status(), ExitStatus::Unfinished);
        assert_eq!(tally(3, 0, 0).status(), ExitStatus::Success);
        assert_eq!(Tally::default().status(), ExitStatus::Success);
    }

    #[test]
    fn the_default_fuel_of_the_machine_covers_the_longest_case_of_the_corpus() {
        // The longest case of the external suite takes 118,499 beta-steps.
        assert!(Engine::Machine.default_fuel().get() > 118_499);
        for engine in Engine::ALL {
            assert!(engine.default_fuel().get() > DEFAULT_DIVERGENCE_FUEL, "{engine}");
        }
    }
}
