//! Arguments with a definition named at run time applied to them: held as
//! long as their value is.

use lambda_reduce::{CompactionPolicy, Fuel};

use super::super::{
    Application, AppliedBy, AppliedValue, Component, Evaluator, Held, HeldName, Lifetime, Observer,
    Output, Passed, Passing, SharedValue, Stage, Staged, TermCell, native,
};
use super::{Add, Journal, always};
use crate::number::Integer;
use crate::typed::{List, Signed};
use crate::{Library, StandardLibrary};

/// `integer_add p y` with `p` applied by a definition named at run time:
/// `p + y`.
struct AddApplied;

impl Component for AddApplied {
    const NAME: &'static str = "integer_add";
    type Arguments = (AppliedBy<Signed>, Signed);
    type Result = Signed;

    fn native<E: Evaluator>(_: &mut E, (p, y): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(p.value() + y)
    }
}

/// `integer_add (r) y` with `r` a row with a definition applied to it that
/// takes its first entry: `row₀ + y`.
struct AddFirst;

impl Component for AddFirst {
    const NAME: &'static str = "integer_add";
    type Arguments = (AppliedBy<List<Signed>>, Signed);
    type Result = Signed;

    fn native<E: Evaluator>(_: &mut E, (row, y): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(&row.value()[0] + y)
    }
}

/// The standard library with `test_two x` and `test_three x`, which are `x`
/// after two and three beta-steps of their own, and `test_first l`, the
/// first entry of `l` after two of its own.
fn library() -> Library {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    library.define("test_two", "λx. (λy. y) ((λy. y) x)").expect("a definition");
    library.define("test_three", "λx. (λy. y) ((λy. y) ((λy. y) x))").expect("a definition");
    library
        .define("test_first", "λl. (λy. y) ((λy. y) (l integer_zero (λh t. h)))")
        .expect("a definition");
    library
}

/// Every application reduced, in order.
#[derive(Default)]
struct Reduced(Vec<Application>);

impl Observer for Reduced {
    fn entered<C: Component>(&mut self, _: &Application, _: &Passed<'_, C>) {}

    fn finished<C: Component>(&mut self, application: &Application, _: &Output<C>) {
        self.0.push(*application);
    }
}

fn beta_steps(application: &Application) -> u64 {
    application.reduction.expect("reduced").beta_steps
}

#[test]
fn a_definition_named_at_run_time_is_applied_once_and_forced_once() {
    let mut library = library();
    let x = Integer::from(5);
    let one = Integer::from(1);
    let cells = [TermCell::new(), TermCell::new(), TermCell::new(), TermCell::new()];
    let two = AppliedValue::new("test_two", SharedValue::new(&x, &cells[0]), &cells[1]);
    let three = AppliedValue::new("test_three", SharedValue::new(&x, &cells[2]), &cells[3]);
    assert_eq!(native::<AddApplied>((two, &one)), Integer::from(6));
    let fuel = Fuel::steps(100_000);
    let mut staged =
        Staged::with_observer(&mut library, always(Stage::Compare), Reduced::default(), fuel);
    // A sum with nothing applied forces what the sum's own root holds.
    assert_eq!(staged.apply::<Add>((&x, &one)), Ok(Integer::from(6)));
    for applied in [two, two, three, three] {
        assert_eq!(staged.apply::<AddApplied>((applied, &one)), Ok(Integer::from(6)));
    }
    // Two values, each with its application, to the end of the step.
    assert_eq!(staged.roots_held_for_the_step(), 4);
    staged.finish_step();
    assert_eq!(staged.roots_held_for_the_step(), 0);
    let applications = staged.into_observer().0;
    // The first of each makes the application, the second finds it.
    let passings: Vec<Option<Passing>> = applications[1..]
        .iter()
        .map(|done| done.passings.and_then(|passings| passings.get(0)))
        .collect();
    let (made, root) = (Some(Passing::Made), Some(Passing::Root));
    assert_eq!(passings, [made, root, made, root]);
    // The second of each finds the application forced: fewer beta-steps
    // by what applying the definition takes, its own two or three and the
    // one that binds the value.
    let steps: Vec<u64> = applications[1..].iter().map(beta_steps).collect();
    assert_eq!((steps[0] - steps[1], steps[2] - steps[3]), (3, 4));
}

/// The beta-steps and the first argument's passing of every application
/// over three steps of a sum of 2 with the first entry of each of two rows
/// of a constant held for `lifetime`, after a sum that forces the sum's own
/// root, and the nodes the library's store gained.
fn rows_over_steps(lifetime: Lifetime) -> (Vec<(u64, Passing)>, usize) {
    let mut library = library();
    let rows = vec![vec![Integer::from(7), Integer::from(-3)], vec![Integer::from(-9)]];
    let matrix = Held::with_lifetime(HeldName::new("m"), rows, lifetime);
    let made = [TermCell::new(), TermCell::new()];
    let before = library.store().len();
    let mut staged = Staged::with_observer(
        &mut library,
        always(Stage::Reduce),
        Reduced::default(),
        Fuel::steps(100_000),
    );
    let y = Integer::from(2);
    assert_eq!(staged.apply::<Add>((&y, &y)), Ok(Integer::from(4)));
    for _ in 0..3 {
        for (row, made) in made.iter().enumerate() {
            let held_row = matrix.row(row);
            let first = AppliedValue::new("test_first", held_row.shared(), made);
            let expected = &matrix.value()[row][0] + &y;
            assert_eq!(staged.apply::<AddFirst>((first, &y)), Ok(expected));
        }
        staged.finish_step();
    }
    let applications = staged.into_observer().0;
    let growth = library.store().len() - before;
    let applied = applications[1..]
        .iter()
        .map(|done| {
            let passing = done.passings.and_then(|passings| passings.get(0)).expect("reduced");
            (beta_steps(done), passing)
        })
        .collect();
    (applied, growth)
}

#[test]
fn a_row_with_a_definition_applied_is_kept_for_the_session_or_made_for_each_application() {
    // Held for the session, each row is made once and found made at every
    // later step; entered for each application, it is made every time,
    // and the library's store keeps nothing of it.
    let (held, _) = rows_over_steps(Lifetime::Session);
    let (entered, growth) = rows_over_steps(Lifetime::Application);
    assert_eq!(growth, 0);
    // Made at the first step, two rows, and found at the later ones.
    assert!(held[..2].iter().all(|&(_, passing)| passing == Passing::Made));
    assert!(held[2..].iter().all(|&(_, passing)| passing == Passing::Root));
    assert!(entered.iter().all(|&(_, passing)| passing == Passing::Entered));
    for row in 0..2 {
        let made = |steps: &[(u64, Passing)], step: usize| steps[2 * step + row].0;
        // The first step forces what the session keeps of the sum and
        // the definition for either; held, the row is made then too, and
        // later steps find it made, where entered they make it again.
        assert_eq!(made(&entered, 0), made(&held, 0));
        assert!(made(&held, 0) > made(&held, 1), "{held:?}");
        assert_eq!(made(&held, 1), made(&held, 2));
        assert_eq!(made(&entered, 1), made(&entered, 2));
        assert!(made(&entered, 1) > made(&held, 1), "{entered:?} against {held:?}");
    }
}

#[test]
fn a_journal_is_shown_an_applied_value_by_the_definition_named() {
    let mut library = library();
    let x = Integer::from(5);
    let (value, applied) = (TermCell::new(), TermCell::new());
    let three = AppliedValue::new("test_three", SharedValue::new(&x, &value), &applied);
    let mut staged = Staged::with_observer(
        &mut library,
        always(Stage::Native),
        Journal::default(),
        Fuel::steps(100),
    );
    let _ = staged.apply::<AddApplied>((three, &Integer::from(1))).expect("a sum");
    let journal = staged.into_observer();
    assert_eq!(journal.entered[0].2, ["shared value prepared by test_three", "value"]);
}

#[test]
fn rows_made_for_one_application_are_given_back_however_many_applications_take_them() {
    // A made-up model of more rows than fill the session's first
    // compaction, held for one application, each taken once with a
    // definition applied to it: the session stays under a bound that does
    // not grow with the applications, and a row costs what its first pass
    // did on the second.
    const ROWS: usize = 1_536;
    const COLUMNS: usize = 2_048;
    let mut library = library();
    let rows: Vec<Vec<Integer>> = (0..ROWS)
        .map(|row| {
            let entry = |column: usize| ((row * 31 + column * 17) % 4_001) as i64 - 2_000;
            (0..COLUMNS).map(|column| Integer::from(entry(column))).collect()
        })
        .collect();
    let matrix = Held::with_lifetime(HeldName::new("m"), rows, Lifetime::Application);
    let made: Vec<TermCell> = (0..ROWS).map(|_| TermCell::new()).collect();
    let mut staged = Staged::with_observer(
        &mut library,
        always(Stage::Reduce),
        Reduced::default(),
        Fuel::steps(100_000),
    )
    .compacting(CompactionPolicy::DEFAULT);
    let y = Integer::from(2);
    let (mut nodes, mut instructions) = (0, 0);
    for (row, made) in made.iter().enumerate() {
        let held_row = matrix.row(row);
        let first = AppliedValue::new("test_first", held_row.shared(), made);
        let expected = &matrix.value()[row][0] + &y;
        assert_eq!(staged.apply::<AddFirst>((first, &y)), Ok(expected));
        let size = staged.session_size();
        (nodes, instructions) = (nodes.max(size.nodes), instructions.max(size.instructions));
    }
    // The rows take some three times the first compaction's four million
    // nodes; the session compacts at it and keeps none of them.
    assert!(staged.compactions() >= 2);
    assert!(nodes < 5 << 20 && instructions < 5 << 20, "{nodes} nodes, {instructions}");
}
