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
            let rectangle = ink.rectangle;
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
    sorted(inks.iter().map(|ink| ink.rectangle))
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
        let whole = tree.whole();
        let (width, height) = (whole.right as u32, whole.bottom as u32);
        let mut accumulator = Accumulator::new(width, height);
        paint(&inks, Mapping { left: 0.0, top: 0.0, across: 1.0, down: 1.0 }, &mut accumulator);
        let mut printed = String::new();
        for row in 0..height {
            for column in 0..width {
                let (_, cover) = accumulator.pixel(column, row);
                assert!(cover.abs() < 1e-6 || (cover - 1.0).abs() < 1e-6, "{text}: {cover}");
                printed.push(if cover > 0.5 { '#' } else { '.' });
            }
            printed.push('\n');
        }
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
            let lines = |tree: &Tree| sorted(tree.strokes().iter().map(|stroke| stroke.rectangle));
            assert_eq!(drawn(&tween, 0.0, &timing), lines(before), "{text} before");
            assert_eq!(drawn(&tween, 1.0, &timing), lines(after), "{text} after");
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
    assert!(inks.iter().any(|ink| ink.opacity == 0.5 && ink.colour == redex));
    // After the step, `(λy. y) (λy. y)`, the application is the body's
    // and the rest is the copies', through the hold when no step follows.
    for within in [timing.end, 1.0] {
        inks.clear();
        tween.inks(within, &timing, &mut inks);
        let links = inks.iter().filter(|ink| !ink.vertical && ink.rectangle.top > 0.0);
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
    assert!(inks.iter().any(|ink| ink.opacity == 0.5 && ink.colour == half));
    // Held first, the redex lights up while nothing moves, and what goes
    // fades in its colour.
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
    assert!(inks.iter().any(|ink| ink.opacity == 0.5 && ink.colour == redex));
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
    for within in [timing.start + 0.01, timing.landing(), 0.9] {
        let progress = timing.progress(within);
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        let at = |rectangle: PictureBox| {
            inks.iter().find(|ink| {
                let ink = ink.rectangle;
                [ink.left - rectangle.left, ink.top - rectangle.top, ink.right - rectangle.right]
                    .iter()
                    .chain(&[ink.bottom - rectangle.bottom])
                    .all(|difference| difference.abs() < 1e-9)
            })
        };
        // Every line of every copy is on its way from the argument's line,
        // as far along as the morph; the first copy whole, the second
        // coming in as it parts.
        let mut seen = [false; 2];
        for (index, origin) in provenance.origins().iter().enumerate() {
            let Arrival::Copy { copy } = origin.arrival else { continue };
            let from: Vec<&Stroke> = before.strokes_of(origin.position).iter().collect();
            for (stroke, source) in after.strokes_of(Position(index as u32)).iter().zip(from) {
                let way = PictureBox {
                    left: source.rectangle.left
                        + (stroke.rectangle.left - source.rectangle.left) * progress,
                    top: source.rectangle.top
                        + (stroke.rectangle.top - source.rectangle.top) * progress,
                    right: source.rectangle.right
                        + (stroke.rectangle.right - source.rectangle.right) * progress,
                    bottom: source.rectangle.bottom
                        + (stroke.rectangle.bottom - source.rectangle.bottom) * progress,
                };
                let ink = at(way).unwrap_or_else(|| panic!("copy {copy} at {within}"));
                let expected = if copy == 0 { 1.0 } else { (progress / 0.2).min(1.0) };
                assert!((f64::from(ink.opacity) - expected).abs() < 1e-6);
                seen[copy as usize] = true;
            }
        }
        assert_eq!(seen, [true, true]);
    }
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
