//! Arguments prepared by a definition: one root a step, forced by the
//! first application that takes it.

use lambda_reduce::{CompactionPolicy, Fuel};

use super::super::{
    Application, Component, Evaluator, Observer, Output, Passed, Passing, Passings, Preparation,
    PreparedBy, PreparedValue, SharedValue, Stage, Staged, StagedError, TermCell, native,
};
use super::{Add, Journal, always};
use crate::encoding::Encoding;
use crate::number::Integer;
use crate::typed::Signed;
use crate::{Arguments, Library, StandardLibrary};

/// `test_prepare x`: `x`, after two beta-steps of its own.
struct Delayed;

impl Preparation for Delayed {
    const NAME: &'static str = "test_prepare";
    type Input = Signed;
}

/// `integer_add p y` with `p` prepared: `p + y`.
struct AddPrepared;

impl Component for AddPrepared {
    const NAME: &'static str = "integer_add";
    type Arguments = (PreparedBy<Delayed>, Signed);
    type Result = Signed;

    fn native<E: Evaluator>(_: &mut E, (p, y): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(p.value() + y)
    }
}

/// A preparation the library lacks.
struct Missing;

impl Preparation for Missing {
    const NAME: &'static str = "no_such_preparation";
    type Input = Signed;
}

/// `integer_add p y` with `p` prepared by a definition the library lacks.
struct AddMissing;

impl Component for AddMissing {
    const NAME: &'static str = "integer_add";
    type Arguments = (PreparedBy<Missing>, Signed);
    type Result = Signed;

    fn native<E: Evaluator>(_: &mut E, (p, y): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(p.value() + y)
    }
}

/// The standard library with the preparation [`Delayed`] defined.
fn library() -> Library {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    library.define(Delayed::NAME, "λx. (λy. y) ((λy. y) x)").expect("a definition");
    library
}

/// The metrics and the passings of every application reduced, in order.
#[derive(Default)]
struct Reduced(Vec<Application>);

impl Observer for Reduced {
    fn entered<C: Component>(&mut self, _: &Application, _: &Passed<'_, C>) {}

    fn finished<C: Component>(&mut self, application: &Application, _: &Output<C>) {
        self.0.push(*application);
    }
}

#[test]
fn a_prepared_value_is_one_root_whose_preparation_the_first_application_forces() {
    let mut library = library();
    let x = Integer::from(5);
    let (value, prepared) = (TermCell::new(), TermCell::new());
    let p = PreparedValue::new(SharedValue::new(&x, &value), &prepared);
    let one = Integer::from(1);
    assert_eq!(native::<AddPrepared>((p, &one)), Integer::from(6));
    let fuel = Fuel::steps(100_000);
    let mut staged =
        Staged::with_observer(&mut library, always(Stage::Compare), Reduced::default(), fuel);
    // A sum with nothing prepared forces what the sum's own root holds.
    assert_eq!(staged.apply::<Add>((&x, &one)), Ok(Integer::from(6)));
    assert_eq!(staged.apply::<AddPrepared>((p, &one)), Ok(Integer::from(6)));
    assert_eq!(staged.apply::<AddPrepared>((p, &one)), Ok(Integer::from(6)));
    // The value and its preparation, both to the end of the step.
    assert_eq!(staged.roots_held_for_the_step(), 2);
    staged.finish_step();
    assert_eq!(staged.roots_held_for_the_step(), 0);
    let applications = staged.into_observer().0;
    // The first makes the preparation, the second finds it.
    let passings = |passing| Some(Passings::new(&[passing, Passing::Entered]));
    assert_eq!(applications[1].passings, passings(Passing::Made));
    assert_eq!(applications[2].passings, passings(Passing::Root));
    let (first, second) =
        (applications[1].reduction.expect("reduced"), applications[2].reduction.expect("reduced"));
    // The second, the same application again, finds the preparation
    // forced: it takes fewer beta-steps by what the preparation takes
    // alone, which is the definition applied to the value.
    let terms =
        <<AddPrepared as Component>::Arguments as Arguments>::encode(&(p, &one), &mut library);
    let alone = library.normalize(terms[0], fuel).expect("five");
    assert_eq!(alone.term, Signed::encode(&x, library.store_mut()).term());
    assert!(alone.metrics.beta_steps > 0);
    assert_eq!(first.beta_steps - second.beta_steps, alone.metrics.beta_steps);
}

#[test]
fn a_preparation_the_library_lacks_is_named_in_the_error() {
    let mut library = library();
    let x = Integer::from(5);
    let (value, prepared) = (TermCell::new(), TermCell::new());
    let p = PreparedValue::new(SharedValue::new(&x, &value), &prepared);
    let mut staged = Staged::new(&mut library, always(Stage::Reduce), Fuel::steps(100_000));
    assert_eq!(
        staged.apply::<AddMissing>((p, &Integer::from(1))),
        Err(StagedError::Undefined { name: Missing::NAME })
    );
    // The evaluator goes on.
    let q = PreparedValue::new(SharedValue::new(&x, &value), &prepared);
    assert_eq!(staged.apply::<AddPrepared>((q, &Integer::from(1))), Ok(Integer::from(6)));
}

#[test]
fn a_journal_is_shown_a_prepared_value_by_its_preparation() {
    let mut library = library();
    let x = Integer::from(5);
    let (value, prepared) = (TermCell::new(), TermCell::new());
    let p = PreparedValue::new(SharedValue::new(&x, &value), &prepared);
    let mut staged = Staged::with_observer(
        &mut library,
        always(Stage::Native),
        Journal::default(),
        Fuel::steps(100),
    );
    let _ = staged.apply::<AddPrepared>((p, &Integer::from(1))).expect("a sum");
    let journal = staged.into_observer();
    assert_eq!(journal.entered[0].2, ["shared value prepared by test_prepare", "value"]);
}

/// `test_table x`: the list of `33x, 32x, …, 2x, x`, each entry the one
/// after it plus `x`: a table some hundreds of objects large once forced.
struct Table;

impl Preparation for Table {
    const NAME: &'static str = "test_table";
    type Input = Signed;
}

/// `test_against t y`: the sum of the table of `x` and `y`, `561x + y`.
struct Against;

impl Component for Against {
    const NAME: &'static str = "test_against";
    type Arguments = (PreparedBy<Table>, Signed);
    type Result = Signed;

    fn native<E: Evaluator>(_: &mut E, (t, y): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(t.value() * Integer::from(561) + y)
    }
}

/// The largest heap of a session over `layers` layers, each a table
/// prepared from one value and summed against three others, all in one
/// step or each layer a step of its own, the cells of every layer dropped
/// at its end or kept to the end of the run; and the beta-steps of every
/// application. The session compacts, and so collects, at every run, so
/// that its heap after an application is what was alive before it and
/// what the application made.
fn layers_of_tables(layers: usize, steps: bool, kept: bool) -> (usize, Vec<u64>) {
    let mut library = library();
    let twice = format!("λf z. {}z{}", "f (".repeat(32), ")".repeat(32));
    library
        .define(
            Table::NAME,
            &format!("λx. ({twice}) (λl. cons (integer_add x (l x (λh t. h))) l) (cons x nil)"),
        )
        .expect("a definition");
    library
        .define(Against::NAME, "λt y. integer_add (fold integer_add integer_zero t) y")
        .expect("a definition");
    let fuel = Fuel::steps(1_000_000);
    let mut staged =
        Staged::with_observer(&mut library, always(Stage::Reduce), Reduced::default(), fuel)
            .compacting(CompactionPolicy::STRESS);
    let x = Integer::from(5);
    let mut largest = 0;
    let mut cells = Vec::new();
    for _ in 0..layers {
        let (value, prepared) = (TermCell::new(), TermCell::new());
        let t = PreparedValue::new(SharedValue::new(&x, &value), &prepared);
        for y in 1..4 {
            let y = Integer::from(y);
            assert_eq!(staged.apply::<Against>((t, &y)), Ok(native::<Against>((t, &y))));
            largest = largest.max(staged.session_size().heap_objects);
        }
        if kept {
            cells.push((value, prepared));
        }
        if steps {
            staged.finish_step();
        }
    }
    let applications = staged.into_observer().0;
    let steps = applications.iter().map(|done| done.reduction.expect("reduced").beta_steps);
    (largest, steps.collect())
}

#[test]
fn a_step_holds_the_heap_of_the_preparations_its_natives_still_hold() {
    // A layer's cells are dropped at its end, and the roots they held are
    // given up before the next application, so that a step of twelve
    // layers holds at its largest the heap of a step of two, and of a
    // step a layer, with the same beta-steps.
    let (few, few_steps) = layers_of_tables(2, false, false);
    let (many, many_steps) = layers_of_tables(12, false, false);
    let (stepped, stepped_steps) = layers_of_tables(12, true, false);
    assert_eq!((many, stepped), (few, few));
    assert_eq!(many_steps, stepped_steps);
    assert_eq!(many_steps[..few_steps.len()], few_steps);
    // Kept to the end of the run, the cells hold every layer's table:
    // eleven tables more than the bounded step at twelve layers, where at
    // two there is one more.
    let (held_few, _) = layers_of_tables(2, false, true);
    let (held, held_steps) = layers_of_tables(12, false, true);
    assert_eq!(held_steps, many_steps);
    let table = held_few - few;
    assert!(table > 0 && held - many >= 10 * table, "{held} and {held_few} against {few}");
}
