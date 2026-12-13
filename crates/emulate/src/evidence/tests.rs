//! The ledger of a run of the library's Llama, and the policy made of it.

use lambda_library::StandardLibrary;
use lambda_library::components::model::llama::components::{Choose, Residual};
use lambda_library::components::model::llama::{ModelForward, ModelWeights};
use lambda_library::evaluation::{ComponentIdentity, Evaluator, Stage, Staged, StagedError};
use lambda_library::{Integer, Library};
use lambda_reduce::Fuel;

use super::*;
use crate::integer::{IntegerModel, QuantiseOptions};
use crate::model::{Position, TokenId};
use crate::testing::random_model;

/// The weights of a small random model in the library's terms.
fn weights() -> ModelWeights {
    let integer = IntegerModel::quantise(&random_model(2), QuantiseOptions::DEFAULT).expect("fits");
    integer.model_weights().expect("the library takes the model")
}

/// The rows of a product compared, every product descended into, the rest
/// native.
fn rows_compared(component: &ComponentIdentity) -> Stage {
    match component.name {
        "model_llama_apply" => Stage::Descend,
        "integer_matrix_row_apply" | "model_llama_rescale" => Stage::Compare,
        _ => Stage::Native,
    }
}

/// The identity of the component named `name` in `library`.
fn identity(library: &Library, name: &'static str) -> ComponentIdentity {
    let term = library.lookup(name).expect("defined");
    ComponentIdentity { name, digest: lambda_term::term_digest(library.store(), term) }
}

/// Runs `tokens` through `weights` with `policy`, the ledger told each
/// position, and gives the ledger and the last logits.
fn run(
    library: &mut Library,
    weights: &ModelWeights,
    policy: impl lambda_library::evaluation::Policy,
    tokens: &[u32],
) -> (Ledger, Vec<Integer>) {
    let mut staged = Staged::with_observer(library, policy, Ledger::new(), Fuel::UNLIMITED);
    let mut forward = ModelForward::new(weights);
    let mut logits = Vec::new();
    for (position, &token) in tokens.iter().enumerate() {
        staged.observer().set_position(Position(u32::try_from(position).expect("small")));
        logits = forward.step_with(&mut staged, TokenId::new(token)).expect("agrees");
    }
    (staged.into_observer(), logits)
}

/// The rows a step of the model computes: every matrix's, and the
/// classifier's.
fn rows_a_step(weights: &ModelWeights) -> u64 {
    let shape = weights.shape();
    // Query, output and down have a row an entry of the stream; key and
    // value one of the keys; gate and up one of the hidden layer.
    let block = 3 * shape.width() + 2 * shape.key_value_width() + 2 * shape.hidden();
    (shape.layers() * block + shape.vocabulary()) as u64
}

#[test]
fn a_ledger_counts_every_comparison_and_its_position() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let (ledger, _) = run(&mut library, &weights, rows_compared, &[3, 1, 4]);
    let dot = ledger.get(&identity(&library, "integer_matrix_row_apply")).expect("applied");
    let rows = rows_a_step(&weights);
    assert_eq!((dot.agreements, dot.later_agreements), (3 * rows, 2 * rows));
    assert_eq!(dot.positions.iter().map(|p| p.0).collect::<Vec<_>>(), [0, 1, 2]);
    assert_eq!((dot.disagreements, dot.reduced, dot.native), (0, 3 * rows, 0));
    assert!(dot.beta_steps > 0 && dot.instructions > dot.beta_steps);
    // A normalisation was computed natively, its children unseen.
    let normalise = ledger.get(&identity(&library, "model_llama_normalise")).expect("applied");
    assert_eq!((normalise.native, normalise.agreements, normalise.reduced), (3 * 5, 0, 0));
    assert!(ledger.get(&identity(&library, "binary_square_root")).is_none());
    // A product descended into is neither compared nor native.
    let apply = ledger.get(&identity(&library, "model_llama_apply")).expect("applied");
    assert_eq!((apply.applications, apply.agreements, apply.native), (3 * 15, 0, 0));
    assert!(ledger.to_string().contains("| integer_matrix_row_apply |"));
}

#[test]
fn the_first_position_is_no_evidence_for_the_cache() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let dot = identity(&library, "integer_matrix_row_apply");
    let (first, _) = run(&mut library, &weights, rows_compared, &[3]);
    assert!(first.get(&dot).expect("applied").agreements > 0);
    assert!(!Requirement::DEFAULT.met_by(first.get(&dot).expect("applied")));
    let (two, _) = run(&mut library, &weights, rows_compared, &[3, 1]);
    assert!(Requirement::DEFAULT.met_by(two.get(&dot).expect("applied")));
    let two_later = Requirement { agreements: 1, later_positions: 2 };
    assert!(!two_later.met_by(two.get(&dot).expect("applied")));
}

#[test]
fn a_component_applied_at_one_position_a_run_is_asked_no_later_comparison() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let residual = identity(&library, "model_llama_residual");
    let choose = identity(&library, "model_llama_choose");
    let (x, y) = (vec![Integer::from(2), Integer::from(-1)], vec![Integer::from(3); 2]);
    let logits = vec![Integer::from(1), Integer::from(4), Integer::from(-2)];
    // A sum at the first position only, a choice at every position, each
    // compared, and the ledger and its file afterwards.
    let run_of = |library: &mut Library, positions: u32| {
        let compare = |_: &ComponentIdentity| Stage::Compare;
        let mut staged = Staged::with_observer(library, compare, Ledger::new(), Fuel::UNLIMITED);
        for position in 0..positions {
            staged.observer().set_position(Position(position));
            if position == 0 {
                staged.apply::<Residual>((&x, &y)).expect("agrees");
            }
            staged.apply::<Choose>((&logits,)).expect("agrees");
        }
        staged.into_observer()
    };
    let shown = |ledger: &Ledger, component| {
        let evidence = ledger.get(component).expect("applied");
        (evidence.positions_in_a_run, Requirement::DEFAULT.met_by(evidence))
    };
    // A run of one position shows of neither whether it recurs, and the
    // first position is evidence for no later one.
    let one = run_of(&mut library, 1);
    assert_eq!(shown(&one, &residual), (PositionsInARun::Unknown, false));
    assert_eq!(shown(&one, &choose), (PositionsInARun::Unknown, false));
    // A run of three shows the sum applied at one position of it: its
    // agreement at the first is enough. The choice agreed later too.
    let mut three = run_of(&mut library, 3);
    assert_eq!(shown(&three, &residual), (PositionsInARun::One, true));
    assert_eq!(shown(&three, &choose), (PositionsInARun::Several, true));
    // Asking for more later positions than the run had asks it of the
    // choice alone.
    let three_later = Requirement { agreements: 1, later_positions: 3 };
    assert!(three_later.met_by(three.get(&residual).expect("applied")));
    assert!(!three_later.met_by(three.get(&choose).expect("applied")));
    // It is kept in the ledger's file, and a ledger added to it keeps
    // the most it shows.
    let mut written = Vec::new();
    three.write(&mut written).expect("written");
    let read = Ledger::read(&String::from_utf8(written).expect("text")).expect("read");
    assert_eq!(read.components(), three.components());
    three.absorb(&one);
    assert_eq!(shown(&three, &residual), (PositionsInARun::One, true));
    // A sum applied at two positions of one run is asked for a later
    // agreement like any other, and a ledger that showed it at one keeps
    // the most it is shown.
    let compare = |_: &ComponentIdentity| Stage::Compare;
    let mut staged = Staged::with_observer(&mut library, compare, Ledger::new(), Fuel::UNLIMITED);
    for position in 0..2 {
        staged.observer().set_position(Position(position));
        staged.apply::<Residual>((&x, &y)).expect("agrees");
    }
    three.absorb(&staged.into_observer());
    let evidence = three.get(&residual).expect("applied");
    assert_eq!(evidence.positions_in_a_run, PositionsInARun::Several);
    assert!(Requirement::DEFAULT.met_by(evidence));
    let at_first = Evidence { positions: [Position::ZERO].into(), ..evidence.clone() };
    assert!(!Requirement::DEFAULT.met_by(&at_first));
}

#[test]
fn a_policy_from_a_ledger_computes_natively_only_what_has_evidence() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let tokens = [3, 1, 4];
    let (evidence, _) = run(&mut library, &weights, rows_compared, &tokens);
    let (dot, rescale) =
        (identity(&library, "integer_matrix_row_apply"), identity(&library, "model_llama_rescale"));
    // Without evidence everything else would be native: it is compared.
    let otherwise = |component: &ComponentIdentity| match component.name {
        "model_llama_apply" => Stage::Descend,
        _ => Stage::Native,
    };
    let policy = EvidencePolicy::new(&evidence, Requirement::DEFAULT, otherwise);
    assert!(policy.has_evidence(&dot) && policy.has_evidence(&rescale));
    let (second, logits) = run(&mut library, &weights, policy, &tokens);
    for (component, seen) in second.components() {
        if *component == dot || *component == rescale {
            assert_eq!((seen.agreements, seen.native), (0, seen.applications), "{component}");
        } else if component.name == "model_llama_apply" {
            assert_eq!((seen.agreements, seen.native), (0, 0));
        } else {
            assert_eq!((seen.agreements, seen.native), (seen.applications, 0), "{component}");
        }
    }
    let mut native = ModelForward::new(&weights);
    let mut expected = Vec::new();
    for &token in &tokens {
        expected = native.step(TokenId::new(token)).expect("fits");
    }
    assert_eq!(logits, expected);
}

#[test]
fn a_disagreement_takes_the_evidence_away() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let (mut ledger, _) = run(&mut library, &weights, rows_compared, &[3, 1]);
    let dot = identity(&library, "integer_matrix_row_apply");
    assert!(Requirement::DEFAULT.met_by(ledger.get(&dot).expect("applied")));
    ledger.set_position(Position(2));
    ledger.record_error(&StagedError::Disagreement {
        component: dot,
        reduced: "1".to_owned(),
        native: "2".to_owned(),
    });
    let evidence = ledger.get(&dot).expect("applied");
    assert_eq!(evidence.disagreements, 1);
    assert_eq!(evidence.first_disagreement.as_ref().map(|(p, _)| *p), Some(Position(2)));
    assert!(!Requirement::DEFAULT.met_by(evidence));
    // Another error is no evidence either way.
    ledger.record_error(&StagedError::Undefined { name: "nothing" });
    assert_eq!(ledger.get(&dot).expect("applied").disagreements, 1);
}

#[test]
fn evidence_belongs_to_the_term_and_ledgers_add_up() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let (mut first, _) = run(&mut library, &weights, rows_compared, &[3, 1]);
    let dot = identity(&library, "integer_matrix_row_apply");
    let other = identity(&library, "model_llama_rescale").digest;
    let changed = ComponentIdentity { name: dot.name, digest: other };
    assert!(first.get(&changed).is_none());
    let policy =
        EvidencePolicy::new(&first, Requirement::DEFAULT, |_: &ComponentIdentity| Stage::Native);
    assert!(policy.has_evidence(&dot) && !policy.has_evidence(&changed));
    let agreements = first.get(&dot).expect("applied").agreements;
    let (second, _) = run(&mut library, &weights, rows_compared, &[2]);
    first.absorb(&second);
    let both = first.get(&dot).expect("applied");
    assert_eq!(both.agreements, agreements + second.get(&dot).expect("applied").agreements);
    assert_eq!(both.positions.len(), 2);
}

#[test]
fn a_ledger_written_and_read_back_is_the_same_and_its_evidence_counts_again() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = weights();
    let (mut ledger, _) = run(&mut library, &weights, rows_compared, &[3, 1]);
    let dot = identity(&library, "integer_matrix_row_apply");
    let rescale = identity(&library, "model_llama_rescale");
    ledger.set_position(Position(4));
    ledger.record_error(&StagedError::Disagreement {
        component: rescale,
        reduced: "a\ttab, a line\nbreak and a \\".to_owned(),
        native: "2".to_owned(),
    });
    let mut written = Vec::new();
    ledger.write(&mut written).expect("written");
    let text = String::from_utf8(written).expect("text");
    let read = Ledger::read(&text).expect("read");
    assert_eq!(read.components(), ledger.components());
    let policy =
        EvidencePolicy::new(&read, Requirement::DEFAULT, |_: &ComponentIdentity| Stage::Native);
    assert!(policy.has_evidence(&dot) && !policy.has_evidence(&rescale));
    // Read back and added to a new run's, it is as if one run had shown
    // both.
    let (mut next, _) = run(&mut library, &weights, rows_compared, &[2]);
    let agreements = next.get(&dot).expect("applied").agreements;
    next.absorb(&read);
    let both = next.get(&dot).expect("applied").agreements;
    assert_eq!(both, agreements + ledger.get(&dot).expect("applied").agreements);
}

#[test]
fn a_malformed_ledger_says_which_line_and_what_is_wrong() {
    let digest = "0123456789abcdef0123456789abcdef";
    let line = |fields: &[&str]| fields.join("\t");
    let good =
        ["dot", digest, "4", "2", "1", "0,1", "several", "0", "2", "100", "300", "2", "500", "-"];
    let with = |index: usize, value: &'static str| {
        let mut fields = good;
        fields[index] = value;
        format!("lambda-emulate ledger 1\n{}\n", line(&fields))
    };
    let read = |text: &str| Ledger::read(text).map(|ledger| ledger.components().len());
    assert_eq!(read(&format!("lambda-emulate ledger 1\n{}\n", line(&good))), Ok(1));
    assert_eq!(read("lambda-emulate ledger 1\n"), Ok(0));
    let fails = |text: &str, line: usize, problem: LedgerProblem| {
        assert_eq!(read(text), Err(LedgerFileError { line, problem }), "{text}");
    };
    fails("", 1, LedgerProblem::NotALedger);
    fails("lambda-emulate ledger 2\n", 1, LedgerProblem::NotALedger);
    fails("lambda-emulate ledger 1\ndot\t1\n", 2, LedgerProblem::FieldCount { found: 2 });
    fails(&with(0, ""), 2, LedgerProblem::EmptyName);
    fails(&with(1, "0123"), 2, LedgerProblem::Digest { text: "0123".to_owned() });
    let wide = "0123456789abcdef0123456789abcdeg";
    fails(&with(1, wide), 2, LedgerProblem::Digest { text: wide.to_owned() });
    let number = |field, text: &str| LedgerProblem::Number { field, text: text.to_owned() };
    fails(&with(2, "-4"), 2, number("applications", "-4"));
    fails(&with(5, "0,x"), 2, number("position", "x"));
    fails(&with(12, "1e3"), 2, number("nanoseconds", "1e3"));
    let twice = LedgerProblem::PositionsInARun { text: "twice".to_owned() };
    fails(&with(6, "twice"), 2, twice);
    fails(&with(0, "a\\q"), 2, LedgerProblem::Escape { text: "a\\q".to_owned() });
    fails(&with(13, "3:a\\"), 2, LedgerProblem::Escape { text: "a\\".to_owned() });
    fails(&with(13, "three"), 2, LedgerProblem::Disagreement { text: "three".to_owned() });
    let twice = format!("lambda-emulate ledger 1\n{}\n{}\n", line(&good), line(&good));
    fails(&twice, 3, LedgerProblem::Repeated { component: format!("dot {digest}") });
}
