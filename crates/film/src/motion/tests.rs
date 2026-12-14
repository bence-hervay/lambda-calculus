use lambda_diagram::{Layouter, Role, Style, draw};
use lambda_reduce::{Step, Stepper, Strategy};
use lambda_syntax::named::parse;
use lambda_term::{TermId, TermStore};

use super::*;
use crate::colour::{Hue, Rgb};
use crate::picture::PictureBox;
use crate::raster::Accumulator;
use crate::storyboard::{CopyTint, Held, Motion};
use crate::time::Seconds;

const TERMS: [&str; 6] = [
    "λx. x",
    "λf x. f (f x)",
    "(λx. x x) (λy. y)",
    "λa b c. a (b c) (λd. d a)",
    "λz. (λx. x x) (λy. z y)",
    "(λx. λy. y) (λw. w w)",
];

fn tree(store: &TermStore, term: TermId) -> Tree {
    let mut layouter = Layouter::new(Style::Standard);
    Tree::new(&mut layouter, store, term, TreeLimit::DEFAULT).unwrap()
}

fn step(store: &mut TermStore, term: TermId) -> Step {
    Stepper::new(Strategy::NormalOrder).step(store, term).unwrap().expect("a redex")
}

fn colours() -> StepColours {
    let hue = |degrees| Some(Rgb::of_hue(Hue::new(degrees).unwrap()));
    StepColours {
        plain: Rgb::grey(0.6),
        redex: hue(330.0),
        argument: hue(190.0),
        contractum: hue(55.0),
        terms: Vec::new(),
        copies: CopyTint::Keep,
        carried: None,
    }
}

/// The rectangles of lines with area and colour, in a fixed order.
fn sorted(rectangles: impl Iterator<Item = PictureBox>) -> Vec<[f64; 4]> {
    let mut rectangles: Vec<[f64; 4]> = rectangles
        .filter(|rectangle| rectangle.left < rectangle.right && rectangle.top < rectangle.bottom)
        .map(|rectangle| [rectangle.left, rectangle.top, rectangle.right, rectangle.bottom])
        .collect();
    rectangles.sort_by(|first, second| first.partial_cmp(second).unwrap());
    rectangles
}

/// The lines drawn whole, each with its colour, in order.
fn coloured(tween: &Tween, within: f64, timing: &Timing) -> Vec<([f64; 4], [u8; 3])> {
    let mut inks = Vec::new();
    tween.inks(within, timing, &mut inks);
    let mut lines: Vec<([f64; 4], [u8; 3])> = inks
        .iter()
        .filter(|ink| ink.opacity == 1.0)
        .map(|ink| {
            let rectangle = ink.segment.rectangle().expect("a line straight down or across");
            (
                [rectangle.left, rectangle.top, rectangle.right, rectangle.bottom],
                ink.colour.to_srgb8(),
            )
        })
        .filter(|([left, top, right, bottom], _)| left < right && top < bottom)
        .collect();
    lines.sort_by(|first, second| first.partial_cmp(second).unwrap());
    lines
}

fn drawn(tween: &Tween, within: f64, timing: &Timing) -> Vec<[f64; 4]> {
    let mut inks = Vec::new();
    tween.inks(within, timing, &mut inks);
    assert!(inks.iter().all(|ink| ink.opacity == 1.0), "nothing half there at {within}");
    sorted(inks.iter().map(|ink| ink.segment.rectangle().expect("a line down or across")))
}

/// The inks painted one picture pixel to one pixel, as the diagram is
/// printed: `#` where they cover a pixel, `.` where they do not.
fn printed(inks: &[Ink], whole: PictureBox) -> String {
    let (width, height) = (whole.right as u32, whole.bottom as u32);
    let mut accumulator = Accumulator::new(width, height);
    paint(inks, Mapping { left: 0.0, top: 0.0, across: 1.0, down: 1.0 }, &mut accumulator);
    let mut printed = String::new();
    for row in 0..height {
        for column in 0..width {
            let (_, cover) = accumulator.pixel(column, row);
            assert!(cover.abs() < 1e-6 || (cover - 1.0).abs() < 1e-6, "{cover} at {column},{row}");
            printed.push(if cover > 0.5 { '#' } else { '.' });
        }
        printed.push('\n');
    }
    printed
}

/// Every step of the normal-order reduction of `text`, with the trees
/// before and after it and its provenance.
fn steps(store: &mut TermStore, text: &str) -> Vec<(Tree, Tree, Provenance)> {
    let mut term = parse(text, store).unwrap();
    let mut stepper = Stepper::new(Strategy::NormalOrder);
    let mut steps = Vec::new();
    while let Some(step) = stepper.step(store, term).unwrap() {
        let (before, after) = (tree(store, term), tree(store, step.term));
        let provenance = Provenance::new(&before, &after, step.redex, step.contractum).unwrap();
        steps.push((before, after, provenance));
        term = step.term;
    }
    steps
}

/// The pairs of the step from `before` to `after`.
fn pairs_of(before: &Tree, after: &Tree, provenance: &Provenance) -> Vec<Pair> {
    let (from, to) = (node_segments(before), node_segments(after));
    pairs((before, &from), (after, &to), provenance)
}

#[test]
fn every_position_has_its_own_lines_in_preorder() {
    let mut store = TermStore::new();
    for text in TERMS {
        let term = parse(text, &mut store).unwrap();
        let tree = tree(&store, term);
        let mut layouter = Layouter::new(Style::Standard);
        assert_eq!(tree.strokes().len() as u64, layouter.extent(&store, term).segments, "{text}");
        for (index, place) in tree.places().iter().enumerate() {
            let strokes = tree.strokes_of(Position(index as u32));
            assert!(strokes.iter().all(|stroke| stroke.position.index() == index));
            match place.shape {
                Shape::Var(_) => {
                    assert_eq!(strokes.len(), 1, "{text}");
                    assert_eq!(strokes[0].role, Role::VariableStem);
                    assert_eq!(strokes[0].rectangle.left, place.left as f64 + 1.0, "{text}");
                }
                Shape::Abs => {
                    assert_eq!(strokes.len(), 1);
                    assert_eq!(strokes[0].role, Role::AbstractionLine);
                    assert_eq!(strokes[0].rectangle.left, place.left as f64);
                    assert_eq!(strokes[0].rectangle.top, 2.0 * f64::from(place.depth));
                }
                Shape::App { argument } => {
                    assert_eq!(strokes.last().unwrap().role, Role::ApplicationLink);
                    assert!(argument.index() > index + 1);
                    assert_eq!(tree.place(Position(index as u32).next()).end, argument);
                }
            }
        }
        assert_eq!(tree.places()[0].end.index(), tree.places().len());
    }
}

#[test]
fn a_tree_past_its_limit_is_an_error_before_it_is_built() {
    let mut store = TermStore::new();
    let term = parse("λf x. f (f x)", &mut store).unwrap();
    let mut layouter = Layouter::new(Style::Standard);
    let error = Tree::new(&mut layouter, &store, term, TreeLimit::positions(6)).unwrap_err();
    assert_eq!(error, TreeError::TooLarge { positions: 7, limit: TreeLimit::positions(6) });
}

#[test]
fn a_picture_held_still_is_painted_exactly_as_the_diagram() {
    let mut store = TermStore::new();
    for text in TERMS {
        let term = parse(text, &mut store).unwrap();
        let tree = tree(&store, term);
        let colours = colours();
        let still = Tween::still(&tree, &colours.arrived(&tree, None), &colours);
        let mut inks = Vec::new();
        still.inks(0.5, &Timing::new(Motion::DEFAULT, Seconds::ZERO), &mut inks);
        assert!(inks.iter().all(|ink| !ink.moving));
        let printed = printed(&inks, tree.whole());
        assert_eq!(printed, draw(&store, term).unwrap().to_string(), "{text}");
    }
}

#[test]
fn a_step_sends_a_copy_of_its_argument_to_every_occurrence() {
    let mut store = TermStore::new();
    let term = parse("λz. (λx. x x) (λy. z y)", &mut store).unwrap();
    let step = step(&mut store, term);
    let (before, after) = (tree(&store, term), tree(&store, step.term));
    let provenance = Provenance::new(&before, &after, step.redex, step.contractum).unwrap();
    assert_eq!(
        (provenance.redex(), provenance.argument(), provenance.copies()),
        (Position(1), Position(6), 2)
    );
    let departures = provenance.departures();
    assert_eq!(departures[0], Departure::Context);
    assert_eq!(&departures[1..4], [Departure::Redex, Departure::Redex, Departure::Body]);
    assert_eq!(
        &departures[4..6],
        [Departure::Occurrence { copy: 0 }, Departure::Occurrence { copy: 1 }]
    );
    assert!(departures[6..].iter().all(|departure| *departure == Departure::Argument));
    let origin = |position, arrival| Origin { position: Position(position), arrival };
    let origins = provenance.origins();
    assert_eq!(origins[0], origin(0, Arrival::Context));
    assert_eq!(origins[1], origin(3, Arrival::Body));
    assert_eq!(origins[2], origin(6, Arrival::Copy { copy: 0 }));
    assert_eq!(origins[5], origin(9, Arrival::Copy { copy: 0 }));
    assert_eq!(origins[6], origin(6, Arrival::Copy { copy: 1 }));
    assert_eq!(origins[9], origin(9, Arrival::Copy { copy: 1 }));
}

#[test]
fn an_argument_with_no_occurrence_goes() {
    let mut store = TermStore::new();
    let term = parse("(λx. λy. y) (λw. w w)", &mut store).unwrap();
    let step = step(&mut store, term);
    let (before, after) = (tree(&store, term), tree(&store, step.term));
    let provenance = Provenance::new(&before, &after, step.redex, step.contractum).unwrap();
    assert_eq!(provenance.copies(), 0);
    assert_eq!(provenance.departures()[4..], [Departure::Argument; 4]);
    let arrivals: Vec<Arrival> = provenance.arrivals().collect();
    assert_eq!(arrivals, [Arrival::Body, Arrival::Body]);
}

#[test]
fn a_step_that_leaves_the_term_as_it_was_contracts_its_first_redex() {
    let mut store = TermStore::new();
    let term = parse("λz. z ((λx. x x) (λx. x x))", &mut store).unwrap();
    let step = step(&mut store, term);
    assert_eq!(step.term, term);
    let tree = tree(&store, term);
    let provenance = Provenance::new(&tree, &tree, step.redex, step.contractum).unwrap();
    assert_eq!((provenance.redex(), provenance.copies()), (Position(3), 2));
}

#[test]
fn trees_that_differ_outside_the_redex_have_no_provenance() {
    let mut store = TermStore::new();
    let term = parse("(λx. x) (λy. y)", &mut store).unwrap();
    let step = step(&mut store, term);
    let other = parse("λa b. a", &mut store).unwrap();
    let (before, after) = (tree(&store, term), tree(&store, other));
    assert!(Provenance::new(&before, &after, step.redex, step.contractum).is_err());
    let unrelated = parse("λq. q", &mut store).unwrap();
    assert_eq!(
        Provenance::new(&before, &tree(&store, step.term), unrelated, step.contractum).unwrap_err(),
        ProvenanceError::NoRedex
    );
}

#[test]
fn a_step_starts_as_the_diagram_before_and_ends_as_the_diagram_after() {
    let mut store = TermStore::new();
    let timing = Timing::new(Motion::DEFAULT, Seconds::new(2.0).unwrap());
    let texts = [
        "(λx. x x) (λy. y)",
        "λz. (λx. x x) (λy. z y)",
        "(λx. λy. y) (λw. w w)",
        "(λf x. f (f x)) (λf x. f x)",
        "λa. (λx y. y x x) (λb. a b)",
    ];
    for text in texts {
        let mut terms = vec![parse(text, &mut store).unwrap()];
        let mut steps = Vec::new();
        let mut stepper = Stepper::new(Strategy::NormalOrder);
        while let Some(step) = stepper.step(&mut store, *terms.last().unwrap()).unwrap() {
            terms.push(step.term);
            steps.push(step);
        }
        let trees: Vec<Tree> = terms.iter().map(|&term| tree(&store, term)).collect();
        let provenances: Vec<Provenance> = steps
            .iter()
            .enumerate()
            .map(|(index, step)| {
                Provenance::new(&trees[index], &trees[index + 1], step.redex, step.contractum)
                    .unwrap()
            })
            .collect();
        let colours = colours();
        let mut ending = None;
        for (index, provenance) in provenances.iter().enumerate() {
            let (before, after) = (&trees[index], &trees[index + 1]);
            let arrived = colours.arrived(before, index.checked_sub(1).map(|at| &provenances[at]));
            let next = provenances.get(index + 1);
            let tween = Tween::new((before, after), (provenance, next), &arrived, &colours);
            let lines = |tree: &Tree| {
                sorted(node_segments(tree).iter().map(|segment| segment.rectangle().unwrap()))
            };
            assert_eq!(drawn(&tween, 0.0, &timing), lines(before), "{text} before");
            assert_eq!(drawn(&tween, 1.0, &timing), lines(after), "{text} after");
            for (within, tree, term) in
                [(0.0, before, terms[index]), (1.0, after, terms[index + 1])]
            {
                let mut inks = Vec::new();
                tween.inks(within, &timing, &mut inks);
                let expected = draw(&store, term).unwrap().to_string();
                assert_eq!(printed(&inks, tree.whole()), expected, "{text} at {within}");
            }
            let bounds = tween.bounds();
            assert!(bounds.right >= before.whole().right && bounds.right >= after.whole().right);
            // Each step starts in the colours the step before settled in.
            if let Some(ending) = ending.replace(coloured(&tween, 1.0, &timing)) {
                assert_eq!(coloured(&tween, 0.0, &timing), ending, "{text} colours at {index}");
            }
        }
    }
}

#[test]
fn colours_are_full_as_the_lines_move_and_what_goes_dims_in_the_redex_colour() {
    let mut store = TermStore::new();
    let term = parse("(λx. x x) (λy. y)", &mut store).unwrap();
    let step = step(&mut store, term);
    let (before, after) = (tree(&store, term), tree(&store, step.term));
    let provenance = Provenance::new(&before, &after, step.redex, step.contractum).unwrap();
    let colours = colours();
    let arrived = colours.arrived(&before, None);
    let tween = Tween::new((&before, &after), (&provenance, None), &arrived, &colours);
    let (redex, argument) = (colours.redex.unwrap(), colours.argument.unwrap());
    let contractum = colours.contractum.unwrap();
    let mut inks = Vec::new();
    // Held after, the step's parts are at full colour as the morph starts,
    // and what goes dims in the redex's colour as everything moves.
    let timing = Timing::new(Motion::DEFAULT, Seconds::new(2.0).unwrap());
    assert!(timing.leads());
    tween.inks(0.0, &timing, &mut inks);
    assert!(inks.iter().any(|ink| ink.colour == redex));
    assert!(inks.iter().any(|ink| ink.colour == argument));
    let lit = [redex, argument, contractum, colours.plain];
    assert!(inks.iter().all(|ink| lit.contains(&ink.colour)));
    inks.clear();
    tween.inks(timing.end / 2.0, &timing, &mut inks);
    assert!(inks.iter().any(|ink| ink.colour == redex));
    assert!(inks.iter().all(|ink| ink.opacity == 1.0), "nothing fades: it collapses");
    // After the step, `(λy. y) (λy. y)`, the application is the body's
    // and the rest is the copies', through the hold when no step follows.
    for within in [timing.end, 1.0] {
        inks.clear();
        tween.inks(within, &timing, &mut inks);
        let links = inks.iter().filter(|ink| !ink.segment.vertical() && ink.segment.start.1 > 0.5);
        assert!(links.into_iter().all(|ink| ink.colour == contractum));
        assert!(inks.iter().all(|ink| ink.colour == contractum || ink.colour == argument));
    }
    let arrived = colours.arrived(&after, Some(&provenance));
    assert_eq!(arrived[0], contractum);
    assert!(arrived[1..].iter().all(|colour| *colour == argument));
    // With no hold the colours turn as the lines move.
    let quick = Timing::new(Motion::DEFAULT, Motion::DEFAULT.hold);
    assert!(!quick.leads());
    inks.clear();
    tween.inks(0.5, &quick, &mut inks);
    let half = colours.plain.blended(redex, 0.5);
    assert!(inks.iter().any(|ink| ink.colour == half));
    // Held first, the redex lights up while nothing moves, and what goes
    // shrinks away in its colour.
    let first = Motion { held: Held::Before, ..Motion::DEFAULT };
    let timing = Timing::new(first, Seconds::new(2.0).unwrap());
    assert!(!timing.leads());
    inks.clear();
    tween.inks(timing.start / 2.0, &timing, &mut inks);
    let lighting = first.easing.apply(0.5) as f32;
    assert!(inks.iter().any(|ink| ink.colour == colours.plain.blended(redex, lighting)));
    assert_eq!(drawn(&tween, timing.start / 2.0, &timing), drawn(&tween, 0.0, &timing));
    inks.clear();
    tween.inks((timing.start + 1.0) / 2.0, &timing, &mut inks);
    assert!(inks.iter().any(|ink| ink.colour == redex));
}

#[test]
fn the_next_redex_lights_up_while_a_step_settles() {
    let mut store = TermStore::new();
    // `(λx. x) ((λy. y) (λz. z))` steps to `(λy. y) (λz. z)`, a redex
    // made of the step's argument.
    let term = parse("(λx. x) ((λy. y) (λz. z))", &mut store).unwrap();
    let first = step(&mut store, term);
    let second = step(&mut store, first.term);
    let trees = [tree(&store, term), tree(&store, first.term), tree(&store, second.term)];
    let provenance = |index: usize, step: &Step| {
        Provenance::new(&trees[index], &trees[index + 1], step.redex, step.contractum).unwrap()
    };
    let (now, next) = (provenance(0, &first), provenance(1, &second));
    let colours = colours();
    let arrived = colours.arrived(&trees[0], None);
    let tween = Tween::new((&trees[0], &trees[1]), (&now, Some(&next)), &arrived, &colours);
    let timing = Timing::new(Motion::DEFAULT, Seconds::new(2.0).unwrap());
    let (redex, argument) = (colours.redex.unwrap(), colours.argument.unwrap());
    // As the morph ends, the copy is in the argument's colour; half way
    // through the hold, the next step's redex and argument are lit.
    let mut inks = Vec::new();
    tween.inks(timing.end, &timing, &mut inks);
    assert!(inks.iter().all(|ink| ink.colour == argument));
    inks.clear();
    tween.inks((timing.end + 1.0) / 2.0, &timing, &mut inks);
    assert!(inks.iter().any(|ink| ink.colour == redex));
    assert!(inks.iter().any(|ink| ink.colour == argument));
    assert_eq!(drawn(&tween, (timing.end + 1.0) / 2.0, &timing), drawn(&tween, 1.0, &timing));
}

#[test]
fn copies_can_land_as_a_mix_of_the_argument_and_the_variable() {
    let mut store = TermStore::new();
    let term = parse("(λx. x x) (λy. y)", &mut store).unwrap();
    let step = step(&mut store, term);
    let (before, after) = (tree(&store, term), tree(&store, step.term));
    let provenance = Provenance::new(&before, &after, step.redex, step.contractum).unwrap();
    let colours = StepColours { copies: CopyTint::Mix, ..colours() };
    let arrived = colours.arrived(&before, None);
    let tween = Tween::new((&before, &after), (&provenance, None), &arrived, &colours);
    let timing = Timing::new(Motion::DEFAULT, Seconds::new(2.0).unwrap());
    let mixed = colours.argument.unwrap().blended(colours.redex.unwrap(), 0.5);
    let mut inks = Vec::new();
    tween.inks(1.0, &timing, &mut inks);
    let contractum = colours.contractum.unwrap();
    assert!(inks.iter().all(|ink| ink.colour == contractum || ink.colour == mixed));
    assert!(inks.iter().any(|ink| ink.colour == mixed));
    // And the copies stay so.
    let arrived = colours.arrived(&after, Some(&provenance));
    assert!(arrived[1..].iter().all(|colour| *colour == mixed));
}

#[test]
fn copies_fan_out_from_the_argument_as_everything_else_moves() {
    let mut store = TermStore::new();
    let term = parse("λz. (λx. x (z x)) (λy. y)", &mut store).unwrap();
    let step = step(&mut store, term);
    let (before, after) = (tree(&store, term), tree(&store, step.term));
    let provenance = Provenance::new(&before, &after, step.redex, step.contractum).unwrap();
    assert_eq!(provenance.copies(), 2);
    let colours = colours();
    let arrived = colours.arrived(&before, None);
    let tween = Tween::new((&before, &after), (&provenance, None), &arrived, &colours);
    let timing = Timing::new(Motion::DEFAULT, Seconds::new(2.0).unwrap());
    let (from, to) = (node_segments(&before), node_segments(&after));
    for within in [timing.start + 0.01, timing.landing() / 2.0, 0.9] {
        let progress = timing.progress(within);
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        // Every segment of every copy is on its way from the argument's
        // segment, both its ends as far along as the morph, and whole.
        let mut seen = [false; 2];
        for (index, origin) in provenance.origins().iter().enumerate() {
            let Arrival::Copy { copy } = origin.arrival else { continue };
            let way = from[origin.position.index()].mixed(to[index], progress);
            let ink = inks
                .iter()
                .find(|ink| ink.segment.travel(way).1 < 1e-9)
                .unwrap_or_else(|| panic!("copy {copy} at {within}"));
            assert_eq!(ink.opacity, 1.0);
            seen[copy as usize] = true;
        }
        assert_eq!(seen, [true, true]);
    }
}

#[test]
fn every_segment_of_both_diagrams_is_accounted_for_exactly_once() {
    let mut store = TermStore::new();
    let texts = [
        "(λx. x x) (λy. y)",
        "λz. (λx. x x) (λy. z y)",
        "(λx. λy. y) (λw. w w)",
        "(λf x. f (f x)) (λf x. f x)",
        "λa. (λx y. y x x) (λb. a b)",
        "(λm n f x. m f (n f x)) (λf x. f (f x)) (λf x. f x)",
        "λa b. (λx y. x) a b",
    ];
    for text in texts {
        for (index, (before, after, provenance)) in steps(&mut store, text).iter().enumerate() {
            let (from, to) = (node_segments(before), node_segments(after));
            let pairs = pairs((before, &from), (after, &to), provenance);
            let mut ends = vec![0; to.len()];
            let mut starts = vec![0; from.len()];
            for pair in &pairs {
                assert_eq!(pair.from, from[pair.before.index()], "{text} step {index}");
                match pair.pairing {
                    Pairing::Same | Pairing::Split => {
                        let after = pair.after.unwrap();
                        assert_eq!(pair.to, to[after.index()], "{text} step {index}");
                        ends[after.index()] += 1;
                    }
                    Pairing::Becomes => {
                        assert_eq!(pair.to, to[pair.after.unwrap().index()]);
                    }
                    Pairing::Collapses => assert_eq!(pair.to.length(), 0.0),
                    Pairing::FadesOut => assert_eq!(pair.to, pair.from),
                }
                if pair.pairing != Pairing::Split {
                    starts[pair.before.index()] += 1;
                }
            }
            assert!(ends.iter().all(|&count| count == 1), "{text} step {index}: {ends:?}");
            assert!(starts.iter().all(|&count| count == 1), "{text} step {index}: {starts:?}");
            // Only what nothing becomes fades.
            let fading = pairs.iter().filter(|pair| pair.pairing == Pairing::FadesOut).count();
            if provenance.copies() > 0 {
                assert_eq!(fading, 0, "{text} step {index}");
            }
        }
    }
}

#[test]
fn a_copying_step_splits_the_argument_and_each_occurrence_becomes_its_copy() {
    let mut store = TermStore::new();
    // `(λx. x x) (λy. y)`: the application, `λx`, the body's application,
    // its two occurrences of `x`, and the argument, `λy` and `y`.
    let steps = steps(&mut store, "(λx. x x) (λy. y)");
    let (before, after, provenance) = &steps[0];
    let pairs = pairs_of(before, after, provenance);
    let (from, to) = (node_segments(before), node_segments(after));
    let find = |at: u32, pairing: Pairing| {
        pairs
            .iter()
            .find(|pair| pair.before == Position(at) && pair.pairing == pairing)
            .unwrap_or_else(|| panic!("{pairing:?} from {at}"))
    };
    // The argument goes to the first copy and splits off to the second.
    assert_eq!(find(5, Pairing::Same).after, Some(Position(1)));
    assert_eq!(find(5, Pairing::Split).after, Some(Position(3)));
    assert_eq!(find(6, Pairing::Split).after, Some(Position(4)));
    // Each occurrence becomes the line of `λy` of the copy that takes its
    // place, the first the first and the second the second.
    let first = find(3, Pairing::Becomes);
    assert_eq!((first.after, first.to), (Some(Position(1)), to[1]));
    let second = find(4, Pairing::Becomes);
    assert_eq!((second.after, second.to), (Some(Position(3)), to[3]));
    assert!(from[3].vertical() && !to[1].vertical());
    // The body's application stays; the redex's link shrinks to the foot of
    // the contractum's leftmost line, and `λx` to where that line crosses
    // the top row, on the line of the first copy's `λy`.
    assert_eq!(find(2, Pairing::Same).after, Some(Position(0)));
    let link = find(0, Pairing::Collapses);
    assert_eq!(link.to, Segment::point(to[2].end));
    let line = find(1, Pairing::Collapses);
    assert_eq!(line.to, Segment::point((to[2].start.0, 0.5)));
    assert_eq!(pairs.len(), after.places().len() + 4);
}

#[test]
fn an_erasing_step_fades_only_the_argument_it_drops() {
    let mut store = TermStore::new();
    // `λa b. K a b` steps to `λa b. (λy. a) b`, and then drops `b`.
    let steps = steps(&mut store, "λa b. (λx y. x) a b");
    assert_eq!(steps.len(), 2);
    let (before, after, provenance) = &steps[1];
    assert_eq!(provenance.copies(), 0);
    let pairs = pairs_of(before, after, provenance);
    let count = |pairing| pairs.iter().filter(|pair| pair.pairing == pairing).count();
    assert_eq!(count(Pairing::FadesOut), 1);
    assert_eq!(count(Pairing::Collapses), 2);
    assert_eq!((count(Pairing::Split), count(Pairing::Becomes)), (0, 0));
    let fading = pairs.iter().find(|pair| pair.pairing == Pairing::FadesOut).unwrap();
    assert_eq!(before.place(fading.before).shape, Shape::Var(0));
    assert_eq!(provenance.departures()[fading.before.index()], Departure::Argument);
    // The variable `a` the body is stays where it is drawn, but for its
    // foot, which the applications below it no longer lengthen.
    assert_eq!(count(Pairing::Same), after.places().len());
}

#[test]
fn what_moves_furthest_is_drawn_last_in_an_order_that_holds_through_the_step() {
    let mut store = TermStore::new();
    let steps = steps(&mut store, "λz. (λx. x (z x)) (λy. y)");
    let (before, after, provenance) = &steps[0];
    let colours = colours();
    let arrived = colours.arrived(before, None);
    let tween = Tween::new((before, after), (provenance, None), &arrived, &colours);
    let timing = Timing::new(Motion::DEFAULT, Seconds::new(2.0).unwrap());
    let pairs = pairs_of(before, after, provenance);
    let mut order = None;
    for within in [0.2, 0.3, 0.4, 0.5, 0.6] {
        let progress = timing.progress(within);
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        // Each ink is the pair it is on its way along.
        let drawn: Vec<usize> = inks
            .iter()
            .map(|ink| {
                pairs
                    .iter()
                    .position(|pair| {
                        pair.from.mixed(pair.to, progress).travel(ink.segment).1 < 1e-9
                    })
                    .unwrap()
            })
            .collect();
        let travel: Vec<(f64, f64)> =
            drawn.iter().map(|&at| pairs[at].from.travel(pairs[at].to)).collect();
        assert!(travel.windows(2).all(|pair| pair[0] <= pair[1]), "furthest last at {within}");
        for (ink, &at) in inks.iter().zip(&drawn) {
            assert_eq!(ink.moving, pairs[at].from != pairs[at].to);
        }
        if let Some(order) = order.replace(drawn.clone()) {
            assert_eq!(order, drawn, "the order holds at {within}");
        }
        // The argument and its copies go furthest, and are drawn last.
        let last = pairs[*drawn.last().unwrap()];
        assert_eq!(provenance.departures()[last.before.index()], Departure::Argument);
    }
}

#[test]
fn a_slanted_line_covers_its_length_one_pixel_thick() {
    let segment = Segment { start: (1.5, 1.5), end: (11.5, 6.5) };
    let ink = Ink { segment, colour: Rgb::grey(1.0), opacity: 1.0, moving: true };
    for (across, down) in [(1.0, 1.0), (3.0, 3.0)] {
        let mapping = Mapping { left: 0.0, top: 0.0, across, down };
        let mut accumulator = Accumulator::new((14.0 * across) as u32, (9.0 * down) as u32);
        paint(&[ink], mapping, &mut accumulator);
        let mut total = 0.0;
        for row in 0..accumulator.height() {
            for column in 0..accumulator.width() {
                let (_, cover) = accumulator.pixel(column, row);
                assert!(cover <= 1.0 + 1e-6);
                total += f64::from(cover);
            }
        }
        let area = segment.length() * across * down;
        assert!((total - area).abs() < 1e-3 * area, "{total} for {area}");
    }
}

#[test]
fn a_line_laid_over_another_hides_it_where_they_cross() {
    let mapping = Mapping { left: 0.0, top: 0.0, across: 1.0, down: 1.0 };
    let (red, blue) = (Rgb::grey(1.0), Rgb::grey(0.0));
    let line = |segment, colour| Ink { segment, colour, opacity: 1.0, moving: true };
    let across = line(Segment { start: (0.0, 2.5), end: (5.0, 2.5) }, red);
    let down = line(Segment { start: (2.5, 0.0), end: (2.5, 5.0) }, blue);
    let mut accumulator = Accumulator::new(5, 5);
    paint(&[across, down], mapping, &mut accumulator);
    let (light, cover) = accumulator.pixel(2, 2);
    assert!((cover - 1.0).abs() < 1e-6);
    assert!(light[0].abs() < 1e-6, "the line laid last is on top");
    let mut accumulator = Accumulator::new(5, 5);
    paint(&[down, across], mapping, &mut accumulator);
    let (light, _) = accumulator.pixel(2, 2);
    assert!((light[0] - red.red).abs() < 1e-6);
}

#[test]
fn a_morph_holds_while_steps_are_slow_and_not_when_they_are_quick() {
    let hold = Motion::DEFAULT.hold.get();
    let at = |held: Held, step: f64| {
        Timing::new(Motion { held, ..Motion::DEFAULT }, Seconds::new(step).unwrap())
    };
    // After the morph by default, and the step counts as the morph ends.
    let slow = at(Held::After, 4.0 * hold);
    assert_eq!((slow.start, slow.end), (0.0, 0.75));
    assert_eq!(slow.landing(), slow.end);
    assert_eq!(slow.progress(0.0), 0.0);
    assert_eq!(slow.progress(slow.end), 1.0);
    // Smoothstep is half way half way through.
    assert!((slow.progress(slow.end / 2.0) - 0.5).abs() < 1e-12);
    let first = at(Held::Before, 4.0 * hold);
    assert_eq!((first.start, first.end), (0.25, 1.0));
    // The whole hold down to two holds a step, none at one, without a jump.
    for held in Held::ALL {
        let room = |step: f64| {
            let timing = at(held, step * hold);
            1.0 - (timing.end - timing.start)
        };
        assert!((room(2.0) - 0.5).abs() < 1e-12);
        assert!((room(1.5) - 1.0 / 3.0).abs() < 1e-12);
        assert_eq!(room(1.0), 0.0);
        assert_eq!(room(0.5), 0.0);
    }
    assert_eq!(Timing::new(Motion::DEFAULT, Seconds::ZERO).end, 1.0);
}
