//! A value one application returns, carried to the next: passed as the
//! root of the application that returned it while its cell lives, across
//! the ends of steps, and let go of once the cell is dropped; entered
//! again unless the policy carries the component's results.

use lambda_reduce::{CollectionPolicy, CompactionPolicy, Fuel, MachineOptions, SessionOptions};

use super::super::{
    Application, Carried, CarriedValue, Carrying, Component, ComponentIdentity, Evaluator, Native,
    Observer, Output, Passed, Passing, Policy, Stage, Staged, TermCell,
};
use super::always;
use crate::number::Integer;
use crate::typed::Signed;
use crate::{Library, StandardLibrary};

/// `integer_add sum x`, the sum carried from the application before.
struct Accumulate;

impl Component for Accumulate {
    const NAME: &'static str = "integer_add";
    type Arguments = (Carried<Signed>, Signed);
    type Result = Signed;

    fn native<E: Evaluator>(_: &mut E, (sum, x): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(sum.value() + x)
    }
}

/// [`Accumulate`] measured to carry its sums as roots.
struct RootAccumulate;

impl Component for RootAccumulate {
    const NAME: &'static str = "integer_add";
    type Arguments = (Carried<Signed>, Signed);
    type Result = Signed;
    const CARRYING: Carrying = Carrying::Root;

    fn native<E: Evaluator>(_: &mut E, (sum, x): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(sum.value() + x)
    }
}

/// Every application at the stage, and every result carried as a root.
struct CarriedAt(Stage);

impl Policy for CarriedAt {
    fn stage(&mut self, _: &ComponentIdentity) -> Stage {
        self.0
    }

    fn carrying(&mut self, _: &ComponentIdentity, _: Carrying) -> Carrying {
        Carrying::Root
    }
}

/// How each application passed its carried sum, in order.
#[derive(Default)]
struct Passes(Vec<Option<Passing>>);

impl Observer for Passes {
    fn entered<C: Component>(&mut self, _: &Application, _: &Passed<'_, C>) {}

    fn finished<C: Component>(&mut self, application: &Application, _: &Output<C>) {
        self.0.push(application.passings.and_then(|passings| passings.get(0)));
    }
}

/// Adds `values` one by one to `sum` through `evaluator`, carrying each
/// sum to the next, a step an addition: the last sum and its cell.
fn accumulate<E: Evaluator>(
    evaluator: &mut E,
    mut sum: Integer,
    mut cell: TermCell,
    values: &[i64],
) -> (Integer, TermCell) {
    for &value in values {
        let next = TermCell::new();
        let carried = CarriedValue::new(&sum, &cell);
        let x = Integer::from(value);
        sum = evaluator
            .apply_carried::<Accumulate>((carried, &x), &next)
            .unwrap_or_else(|_| panic!("a sum"));
        cell = next;
        evaluator.finish_step();
    }
    (sum, cell)
}

#[test]
fn a_carried_sum_is_passed_as_the_root_of_the_addition_that_returned_it() {
    // The first sum is entered; every later one is the root of the
    // addition before, held across the end of its step until the cell is
    // dropped, so that only the last is held at the end.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    for stage in [Stage::Reduce, Stage::Compare] {
        let mut staged = Staged::with_observer(
            &mut library,
            CarriedAt(stage),
            Passes::default(),
            Fuel::steps(1_000_000),
        );
        let (sum, cell) = accumulate(&mut staged, Integer::from(5), TermCell::new(), &[3, -9, 4]);
        assert_eq!(sum, Integer::from(3), "{stage:?}");
        assert_eq!(staged.roots_carried(), 1, "{stage:?}");
        assert_eq!(staged.roots_held_for_the_step(), 0, "{stage:?}");
        // Dropped, the cell's root is let go of at the end of the step.
        drop(cell);
        staged.finish_step();
        assert_eq!(staged.roots_carried(), 0, "{stage:?}");
        let (entered, returned) = (Some(Passing::Entered), Some(Passing::Returned));
        assert_eq!(staged.into_observer().0, [entered, returned, returned], "{stage:?}");
    }
}

#[test]
fn a_cell_given_again_lets_go_of_the_root_it_held_and_a_dropped_one_before_the_next_reduction() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let fuel = Fuel::steps(1_000_000);
    let mut staged =
        Staged::with_observer(&mut library, CarriedAt(Stage::Reduce), Passes::default(), fuel);
    let (zero, one, cell) = (Integer::from(0), Integer::from(1), TermCell::new());
    let empty = TermCell::new();
    for _ in 0..3 {
        let carried = CarriedValue::new(&zero, &empty);
        let sum = staged.apply_carried::<Accumulate>((carried, &one), &cell).expect("a sum");
        assert_eq!((sum, staged.roots_carried()), (Integer::from(1), 1));
    }
    drop(cell);
    let carried = CarriedValue::new(&zero, &empty);
    let sum = staged.apply::<Accumulate>((carried, &one)).expect("a sum");
    assert_eq!((sum, staged.roots_carried()), (Integer::from(1), 0));
}

#[test]
fn a_sum_no_session_reduced_is_entered_for_its_addition() {
    // Native definitions keep nothing in the cell, nor does an addition
    // a staged evaluator computes natively or descends into: the sum they
    // return is entered for the next addition alone.
    let (sum, _) = accumulate(&mut Native, Integer::from(2), TermCell::new(), &[7, 1]);
    assert_eq!(sum, Integer::from(10));
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let fuel = Fuel::steps(1_000_000);
    for producer in [Stage::Native, Stage::Descend] {
        let (sum, after) = {
            let mut staged =
                Staged::with_observer(&mut library, always(producer), Passes::default(), fuel);
            let (sum, after) = accumulate(&mut staged, sum.clone(), TermCell::new(), &[1]);
            assert_eq!(staged.roots_carried(), 0, "{producer:?}");
            (sum, after)
        };
        let mut reducing =
            Staged::with_observer(&mut library, CarriedAt(Stage::Reduce), Passes::default(), fuel);
        let (sum, _) = accumulate(&mut reducing, sum, after, &[-4]);
        assert_eq!(sum, Integer::from(7), "{producer:?}");
        assert_eq!(reducing.into_observer().0, [Some(Passing::Entered)], "{producer:?}");
    }
}

#[test]
fn a_component_not_measured_to_carry_has_every_carried_sum_entered() {
    // The default: a policy chooses the stage alone, the addition carries
    // its sums as it was measured to, entered, and the root of the one
    // before is let go of.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let fuel = Fuel::steps(1_000_000);
    let mut staged =
        Staged::with_observer(&mut library, always(Stage::Reduce), Passes::default(), fuel);
    let (sum, _cell) = accumulate(&mut staged, Integer::from(5), TermCell::new(), &[3, -9, 4]);
    assert_eq!((sum, staged.roots_carried()), (Integer::from(3), 0));
    assert_eq!(staged.into_observer().0, [Some(Passing::Entered); 3]);
}

#[test]
fn a_carried_sum_keeps_as_much_after_hundreds_of_additions_as_after_dozens() {
    // A root held from one addition to the next reaches the sum and
    // nothing before it: collected often, the session keeps the same at
    // its peak however many sums were carried, and no more than with
    // every sum entered again but the few objects of the held root.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let collection =
        CollectionPolicy { minimum_objects: 256, growth_factor: 2, young_objects: usize::MAX };
    let options = SessionOptions {
        machine: MachineOptions { collection, ..MachineOptions::DEFAULT },
        compaction: CompactionPolicy::DEFAULT,
    };
    let mut peaks = Vec::new();
    for carries in [true, false] {
        for additions in [50, 400] {
            let mut staged = Staged::with_observer(
                &mut library,
                CarriedAt(Stage::Reduce),
                Passes::default(),
                Fuel::steps(100_000_000),
            )
            .in_session(options);
            let values: Vec<i64> = (0..additions).map(|i| [1, -1][i % 2]).collect();
            let (sum, cell) = if carries {
                accumulate(&mut staged, Integer::from(5), TermCell::new(), &values)
            } else {
                // A sum given with a cell that holds nothing: entered.
                values.iter().fold((Integer::from(5), TermCell::new()), |(sum, _), &value| {
                    accumulate(&mut staged, sum, TermCell::new(), &[value])
                })
            };
            assert_eq!(sum, Integer::from(5));
            // The cells dropped are let go of at the end of the step, the
            // last one's root alone held.
            staged.finish_step();
            assert_eq!(staged.roots_carried(), 1);
            drop(cell);
            peaks.push(staged.session_metrics().peak_survivors);
        }
    }
    let [carried_dozens, carried_hundreds, entered_dozens, entered_hundreds] = peaks[..] else {
        unreachable!("four runs")
    };
    assert_eq!(carried_dozens, carried_hundreds);
    assert_eq!(entered_dozens, entered_hundreds);
    assert!(carried_hundreds <= entered_hundreds + 8, "{peaks:?}");
}

#[test]
fn a_component_measured_to_carry_is_carried_unless_the_policy_enters_it() {
    // A policy that chooses the stage alone carries as the component was
    // measured to; one that says otherwise has every sum entered.
    struct Entering;

    impl Policy for Entering {
        fn stage(&mut self, _: &ComponentIdentity) -> Stage {
            Stage::Reduce
        }

        fn carrying(&mut self, _: &ComponentIdentity, _: Carrying) -> Carrying {
            Carrying::Entered
        }
    }

    fn passings(library: &mut Library, policy: impl Policy) -> Vec<Option<Passing>> {
        let fuel = Fuel::steps(1_000_000);
        let mut staged = Staged::with_observer(library, policy, Passes::default(), fuel);
        let (mut sum, mut cell, one) = (Integer::from(0), TermCell::new(), Integer::from(1));
        for _ in 0..3 {
            let next = TermCell::new();
            let carried = CarriedValue::new(&sum, &cell);
            sum = staged.apply_carried::<RootAccumulate>((carried, &one), &next).expect("a sum");
            cell = next;
            staged.finish_step();
        }
        assert_eq!(sum, Integer::from(3));
        staged.into_observer().0
    }

    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let (entered, returned) = (Some(Passing::Entered), Some(Passing::Returned));
    assert_eq!(passings(&mut library, always(Stage::Reduce)), [entered, returned, returned]);
    assert_eq!(passings(&mut library, Entering), [entered; 3]);
}
