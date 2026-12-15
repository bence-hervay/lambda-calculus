//! The terms: the design's examples, the specification, the count of
//! nodes, normal forms.

use lambda_reduce::{Fuel, Outcome, ReadBackLimit, Stepper, Strategy, normalize};
use lambda_term::{NodeLimit, TermStore, TermTree};

use super::super::{Form, LitRun, Pair, cycle, specification};
use super::{EXAMPLE_B, bits, built, every_display, layout, small_layouts};

/// `R(h, b)`, written out.
fn rod(height: u32, binder: u32) -> TermTree {
    (0..height).fold(TermTree::var(height - 1 - binder), |body, _| TermTree::abs(body))
}

fn app(function: TermTree, argument: TermTree) -> TermTree {
    TermTree::app(function, argument)
}

/// `d first second`, with `d` bound just above the tree of pairs.
fn given(first: TermTree, second: TermTree) -> TermTree {
    app(app(TermTree::var(0), first), second)
}

#[test]
fn the_derived_quantities_of_the_designs_examples_are_its_own() {
    let a = layout(Form::Picture, 1, 1, 1);
    assert_eq!(
        (a.intervals().0, a.cycle_side().0, a.pixel_side().0, a.rod_height().0, a.padding().0),
        (1, 8, 8, 5, 2)
    );
    let b = layout(Form::Picture, 4, 4, 2);
    assert_eq!(
        (b.intervals().0, b.cycle_side().0, b.pixel_side().0, b.rod_height().0, b.padding().0),
        (2, 16, 32, 65, 4)
    );
    assert_eq!(b.pairs().0, 16);
    let sides = |layout: super::super::Layout| {
        let dimensions = layout.dimensions();
        (dimensions.width.get(), dimensions.height.get())
    };
    assert_eq!(sides(a), (15, 15));
    assert_eq!(sides(b), (143, 143));
    assert_eq!(b.display_dimensions().width.get(), 128);
    // A value's pairs are twelve columns: the same rows, wider pixels, one
    // more leaf of padding.
    let a = layout(Form::Value, 1, 1, 1);
    assert_eq!(
        (a.intervals().0, a.cycle_side().0, a.pixel_side().0, a.rod_height().0, a.padding().0),
        (1, 12, 12, 7, 3)
    );
    assert_eq!(sides(a), (23, 23));
    let b = layout(Form::Value, 4, 4, 2);
    assert_eq!((b.pixel_side().0, b.rod_height().0, b.padding().0), (48, 97, 5));
    assert_eq!(sides(b), (211, 211));
}

#[test]
fn example_a_is_the_designs_term_off_and_on() {
    let layout = layout(Form::Picture, 1, 1, 1);
    let identities = app(rod(1, 0), rod(1, 0));
    let off = app(app(rod(5, 4), rod(5, 4)), identities.clone());
    let on = app(app(rod(4, 0), rod(5, 0)), identities);
    for (pixel, expected) in [("0", off), ("1", on)] {
        let (mut store, term) = built(&bits(layout, &[pixel]));
        assert_eq!(store.insert_tree(&expected), term, "the pixel {pixel}");
    }
}

#[test]
fn example_b_is_the_designs_term() {
    let layout = layout(Form::Picture, 4, 4, 2);
    let neutral = || app(rod(65, 64), rod(65, 64));
    let run = |top: u32, bottom: u32| app(rod(16 * bottom, 16 * top), rod(65, 16 * top));
    // The design's table: each column's cycle, top to bottom.
    let cycles = [
        [run(0, 4), neutral()],
        [run(0, 1), run(2, 3)],
        [run(2, 4), neutral()],
        [run(2, 3), neutral()],
    ];
    assert_eq!(run(0, 1), app(rod(16, 0), rod(65, 0)));
    assert_eq!(run(2, 3), app(rod(48, 32), rod(65, 32)));
    let pairs: Vec<TermTree> =
        cycles.iter().flat_map(|cycle| cycle.iter().chain(cycle.iter()).cloned()).collect();
    let identities = vec![rod(1, 0); 4];
    let expected = app(balanced(pairs), balanced(identities));
    let (mut store, term) = built(&bits(layout, &EXAMPLE_B));
    assert_eq!(store.insert_tree(&expected), term);
}

#[test]
fn the_examples_as_values_are_their_pairs_given_to_d() {
    let layout_a = layout(Form::Value, 1, 1, 1);
    let padding = app(TermTree::var(0), app(TermTree::var(0), TermTree::var(0)));
    let off = TermTree::abs(app(given(rod(7, 6), rod(7, 6)), padding.clone()));
    let on = TermTree::abs(app(given(rod(7, 0), rod(6, 0)), padding));
    for (pixel, expected) in [("0", off), ("1", on)] {
        let (mut store, term) = built(&bits(layout_a, &[pixel]));
        assert_eq!(store.insert_tree(&expected), term, "the pixel {pixel}");
    }
    let layout_b = layout(Form::Value, 4, 4, 2);
    let neutral = || given(rod(97, 96), rod(97, 96));
    let run = |top: u32, bottom: u32| given(rod(97, 24 * top), rod(24 * bottom, 24 * top));
    let cycles = [
        [run(0, 4), neutral()],
        [run(0, 1), run(2, 3)],
        [run(2, 4), neutral()],
        [run(2, 3), neutral()],
    ];
    let pairs: Vec<TermTree> =
        cycles.iter().flat_map(|cycle| cycle.iter().chain(cycle.iter()).cloned()).collect();
    let expected = TermTree::abs(app(balanced(pairs), balanced(vec![TermTree::var(0); 5])));
    let (mut store, term) = built(&bits(layout_b, &EXAMPLE_B));
    assert_eq!(store.insert_tree(&expected), term);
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
fn a_columns_cycle_is_its_runs_from_the_top_then_neutral_pairs() {
    let display = bits(layout(Form::Picture, 4, 4, 2), &EXAMPLE_B);
    let run = |top, bottom| Pair::Run(LitRun { top, bottom });
    assert_eq!(cycle(&display, 0), [run(0, 4), Pair::Neutral]);
    assert_eq!(cycle(&display, 1), [run(0, 1), run(2, 3)]);
    assert_eq!(cycle(&display, 3), [run(2, 3), Pair::Neutral]);
    let five = bits(layout(Form::Picture, 1, 5, 1), &["1", "0", "1", "0", "1"]);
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
    assert_eq!(checked, 2 * 2 * 682);
}

#[test]
fn a_value_is_a_normal_form_that_the_machine_and_the_stepper_leave_alone() {
    for layout in small_layouts().filter(|layout| layout.form() == Form::Value) {
        for display in every_display(layout).step_by(5) {
            let (mut store, term) = built(&display);
            assert!(Stepper::new(Strategy::NormalOrder).step(&mut store, term).unwrap().is_none());
            let reduction =
                normalize(&mut store, term, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED).unwrap();
            let Outcome::Finished(normal) = reduction.outcome else { panic!("{layout}") };
            assert_eq!(normal, term, "{layout}: {:?}", display.bits());
            assert_eq!(reduction.metrics.beta_steps, 0);
        }
    }
}

#[test]
fn a_picture_is_no_value_every_pair_is_a_redex() {
    let (mut store, term) = built(&bits(layout(Form::Picture, 1, 1, 1), &["0"]));
    let reduction = normalize(&mut store, term, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED).unwrap();
    let Outcome::Finished(normal) = reduction.outcome else { panic!("a normal form") };
    // `(R(5, 4) R(5, 4)) (I I)` comes to three binders and the innermost.
    let three = TermTree::abs(TermTree::abs(TermTree::abs(TermTree::var(0))));
    assert_eq!(normal, store.insert_tree(&three));
}
