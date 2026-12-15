//! The terms: the design's examples, the specification, the count of
//! nodes, normal forms.

use lambda_diagram::{Column, Position, Row};
use lambda_reduce::{Fuel, Outcome, ReadBackLimit, Stepper, Strategy, normalize};
use lambda_term::{NodeLimit, TermStore, TermTree};

use super::super::{LitRun, Pair, cycle, specification};
use super::{EXAMPLE_B, SMALL_DISPLAYS, bits, built, every_display, layout, small_layouts};
use crate::components::display::grid;

/// `R(h, b)`, written out.
fn rod(height: u32, binder: u32) -> TermTree {
    (0..height).fold(TermTree::var(height - 1 - binder), |body, _| TermTree::abs(body))
}

fn app(function: TermTree, argument: TermTree) -> TermTree {
    TermTree::app(function, argument)
}

/// `d`, bound around the whole display.
fn d() -> TermTree {
    TermTree::var(0)
}

/// `d r₁ r₂ …`, applied from the left.
fn cycle_of(rods: Vec<TermTree>) -> TermTree {
    rods.into_iter().fold(d(), app)
}

/// `Bal`, as the design defines it.
fn balanced(mut terms: Vec<TermTree>) -> TermTree {
    if terms.len() == 1 {
        return terms.pop().unwrap();
    }
    let rest = terms.split_off(terms.len() / 2);
    app(balanced(terms), balanced(rest))
}

#[test]
fn the_derived_quantities_of_the_designs_examples_are_its_own() {
    let sides = |layout: super::super::Layout| {
        let dimensions = layout.dimensions();
        (dimensions.width.get(), dimensions.height.get())
    };
    let measures = |layout: super::super::Layout| {
        (
            layout.intervals().0,
            layout.cycle_side().0,
            layout.pixel_side().0,
            layout.rod_height().0,
            layout.padding().0,
            layout.margin().0,
        )
    };
    let a = layout(1, 1, 1);
    assert_eq!(measures(a), (1, 12, 12, 7, 3, 11));
    assert_eq!(sides(a), (23, 23));
    let b = layout(4, 4, 2);
    assert_eq!(measures(b), (2, 20, 40, 82, 6, 23));
    assert_eq!(b.cycle_count().0, 8);
    assert_eq!(sides(b), (183, 183));
    assert_eq!(b.display_dimensions().width.get(), 160);
    assert_eq!(b.display_origin(), Position::new(Column::new(0), Row::new(2)));
    let cell = b.cell(grid::Position { column: 1, row: 2 });
    assert_eq!(cell.corner, Position::new(Column::new(40), Row::new(82)));
    assert_eq!((cell.dimensions.width.get(), cell.dimensions.height.get()), (40, 40));
    let fine = layout(4, 4, 64);
    assert_eq!(fine.pixel_side().0, 1280);
    assert_eq!(sides(fine), (5151, 5151));
    // Not square: as much wider than the grid as it is higher.
    assert_eq!(sides(layout(3, 2, 1)), (36 + 15, 24 + 15));
}

#[test]
fn example_a_is_the_designs_term_off_and_on() {
    let layout = layout(1, 1, 1);
    let padding = app(d(), app(d(), d()));
    let off = TermTree::abs(app(cycle_of(vec![rod(7, 6), rod(7, 6)]), padding.clone()));
    let on = TermTree::abs(app(cycle_of(vec![rod(7, 0), rod(6, 0)]), padding));
    for (pixel, expected) in [("0", off), ("1", on)] {
        let (mut store, term) = built(&bits(layout, &[pixel]));
        assert_eq!(store.insert_tree(&expected), term, "the pixel {pixel}");
    }
}

#[test]
fn example_b_is_the_designs_term() {
    let layout = layout(4, 4, 2);
    let z = || rod(82, 81);
    // The design's four cycles.
    let cycles = [
        cycle_of(vec![rod(82, 0), rod(80, 0), z(), z()]),
        cycle_of(vec![rod(82, 0), rod(20, 0), rod(82, 40), rod(60, 40)]),
        cycle_of(vec![rod(82, 40), rod(80, 40), z(), z()]),
        cycle_of(vec![rod(82, 40), rod(60, 40), z(), z()]),
    ];
    let leaves = cycles.iter().flat_map(|cycle| [cycle.clone(), cycle.clone()]).collect();
    let expected = TermTree::abs(app(balanced(leaves), balanced(vec![d(); 6])));
    let (mut store, term) = built(&bits(layout, &EXAMPLE_B));
    assert_eq!(store.insert_tree(&expected), term);
}

#[test]
fn a_columns_cycle_is_its_runs_from_the_top_then_neutral_slots() {
    let display = bits(layout(4, 4, 2), &EXAMPLE_B);
    let run = |top, bottom| Pair::Run(LitRun { top, bottom });
    assert_eq!(cycle(&display, 0), [run(0, 4), Pair::Neutral]);
    assert_eq!(cycle(&display, 1), [run(0, 1), run(2, 3)]);
    assert_eq!(cycle(&display, 3), [run(2, 3), Pair::Neutral]);
    let five = bits(layout(1, 5, 1), &["1", "0", "1", "0", "1"]);
    assert_eq!(cycle(&five, 0), [run(0, 1), run(2, 3), run(4, 5)]);
}

#[test]
fn every_small_display_is_its_specification_and_counts_its_nodes() {
    let mut checked = 0;
    for layout in small_layouts() {
        let mut store = TermStore::new();
        for display in every_display(layout) {
            let term = display.term(&mut store, NodeLimit::UNLIMITED).unwrap().term();
            let expected = specification::term(&display);
            assert_eq!(store.extract_tree(term), expected, "{layout}: {:?}", display.bits());
            let mut fresh = TermStore::new();
            display.term(&mut fresh, NodeLimit::UNLIMITED).unwrap();
            assert_eq!(fresh.len() as u64, display.term_nodes(), "{layout}: {:?}", display.bits());
            checked += 1;
        }
    }
    assert_eq!(checked, SMALL_DISPLAYS);
}

#[test]
fn a_display_is_a_normal_form_that_the_machine_and_the_stepper_leave_alone() {
    let mut checked = 0;
    for layout in small_layouts() {
        for display in every_display(layout).step_by(3) {
            let (mut store, term) = built(&display);
            assert!(store.is_normal(term), "{layout}: {:?}", display.bits());
            assert!(Stepper::new(Strategy::NormalOrder).step(&mut store, term).unwrap().is_none());
            let reduction =
                normalize(&mut store, term, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED).unwrap();
            let Outcome::Finished(normal) = reduction.outcome else { panic!("{layout}") };
            assert_eq!(normal, term, "{layout}: {:?}", display.bits());
            assert_eq!(reduction.metrics.beta_steps, 0);
            checked += 1;
        }
    }
    assert!(checked > SMALL_DISPLAYS / 3);
}

/// The eta-redexes of `tree`, `λ. M 0` with `0` not free in `M`.
fn eta_redexes(tree: &TermTree) -> usize {
    /// Whether the variable bound `depth` binders up is free in `tree`.
    fn free(tree: &TermTree, depth: u32) -> bool {
        match tree {
            TermTree::Var(index) => index.get() == depth,
            TermTree::Abs(body) => free(body, depth + 1),
            TermTree::App(function, argument) => free(function, depth) || free(argument, depth),
        }
    }
    match tree {
        TermTree::Var(_) => 0,
        TermTree::Abs(body) => {
            let redex = matches!(&**body, TermTree::App(function, argument)
                if matches!(&**argument, TermTree::Var(index) if index.get() == 0)
                    && !free(function, 0));
            usize::from(redex) + eta_redexes(body)
        }
        TermTree::App(function, argument) => eta_redexes(function) + eta_redexes(argument),
    }
}

#[test]
fn a_display_has_no_eta_redex() {
    // The check finds one where there is one.
    let redex = TermTree::abs(app(rod(2, 0), d()));
    assert_eq!(eta_redexes(&redex), 1);
    assert_eq!(eta_redexes(&TermTree::abs(app(d(), d()))), 0);
    for layout in small_layouts() {
        for display in every_display(layout) {
            let (store, term) = built(&display);
            assert_eq!(eta_redexes(&store.extract_tree(term)), 0, "{layout}");
        }
    }
}
