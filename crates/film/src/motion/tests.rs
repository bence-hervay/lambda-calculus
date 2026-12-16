use std::collections::HashMap;

use lambda_diagram::{Layouter, Role, Style, draw};
use lambda_reduce::{Step, Stepper, Strategy};
use lambda_syntax::named::parse;
use lambda_term::{TermId, TermStore};

use super::segments::leftmost_variable;
use super::*;
use crate::colour::{Hue, Rgb};
use crate::picture::PictureBox;
use crate::raster::Accumulator;
use crate::storyboard::{CopyTint, Motion};
use crate::time::Easing;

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
        binder: None,
        link: None,
        argument: hue(190.0),
        contractum: hue(55.0),
        terms: Vec::new(),
        copies: CopyTint::Keep,
        carried: None,
        emphasised: Vec::new(),
    }
}

/// Every position of `tree` at rest, plain.
fn resting(colours: &StepColours, tree: &Tree) -> Vec<Rgb> {
    vec![colours.plain; tree.places().len()]
}

/// The rectangles of lines with area, each with a label, in a fixed
/// order, every two that continue each other down one column or along one
/// row in the same label taken as one: a copy's line and the occurrence's
/// below it end as one line, and the pieces of a binder start as one.
fn joined<T: Copy + PartialEq + PartialOrd>(
    lines: impl Iterator<Item = (PictureBox, T)>,
) -> Vec<([f64; 4], T)> {
    let mut lines: Vec<([f64; 4], T)> = lines
        .filter(|(rectangle, _)| {
            rectangle.left < rectangle.right && rectangle.top < rectangle.bottom
        })
        .map(|(rectangle, label)| {
            ([rectangle.left, rectangle.top, rectangle.right, rectangle.bottom], label)
        })
        .collect();
    lines.sort_by(|first, second| first.partial_cmp(second).unwrap());
    let mut index = 0;
    while index < lines.len() {
        let ([left, top, right, bottom], label) = lines[index];
        let below = lines.iter().position(|&([other_left, other_top, other_right, _], other)| {
            (other_left, other_right, other_top, other) == (left, right, bottom, label)
        });
        let beside = lines.iter().position(|&([other_left, other_top, _, other_bottom], other)| {
            (other_top, other_bottom, other_left, other) == (top, bottom, right, label)
        });
        if let Some(below) = below {
            lines[index].0[3] = lines.remove(below).0[3];
            index = 0;
        } else if let Some(beside) = beside {
            lines[index].0[2] = lines.remove(beside).0[2];
            index = 0;
        } else {
            index += 1;
        }
    }
    lines.sort_by(|first, second| first.partial_cmp(second).unwrap());
    lines
}

/// The rectangles of lines with area, in a fixed order, each line whole.
fn sorted(rectangles: impl Iterator<Item = PictureBox>) -> Vec<[f64; 4]> {
    joined(rectangles.map(|rectangle| (rectangle, ()))).into_iter().map(|(line, ())| line).collect()
}

/// The light of every pixel of `whole` as the inks at `within` paint it,
/// one picture pixel to one pixel, rounded so that equal colours compare
/// equal.
fn painted(tween: &Tween, within: f64, timing: &Timing, whole: PictureBox) -> Vec<[i64; 4]> {
    let mut inks = Vec::new();
    tween.inks(within, timing, &mut inks);
    painted_inks(&inks, whole)
}

/// The light and cover of every pixel of `inks` painted one picture pixel
/// to one pixel, rounded.
fn painted_inks(inks: &[Ink], whole: PictureBox) -> Vec<[i64; 4]> {
    let (width, height) = (whole.right as u32, whole.bottom as u32);
    let mut accumulator = Accumulator::new(width, height);
    paint(inks, Mapping { left: 0.0, top: 0.0, across: 1.0, down: 1.0 }, &mut accumulator);
    let round = |value: f32| (f64::from(value) * 1e4).round() as i64;
    (0..height)
        .flat_map(|row| (0..width).map(move |column| (column, row)))
        .map(|(column, row)| {
            let (light, cover) = accumulator.pixel(column, row);
            [round(light[0]), round(light[1]), round(light[2]), round(cover)]
        })
        .collect()
}

fn drawn(tween: &Tween, within: f64, timing: &Timing) -> Vec<[f64; 4]> {
    let mut inks = Vec::new();
    tween.inks(within, timing, &mut inks);
    assert!(inks.iter().all(|ink| ink.opacity == 1.0), "nothing half there at {within}");
    sorted(inks.iter().map(|ink| ink.segment().rectangle()))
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

/// The redex's link of the step `provenance` describes, from the diagram
/// `before`, as the step draws it: from the right edge of the line its
/// function hangs from, unless it starts further right, if it is a link.
fn beside_its_line(before: &Tree, provenance: &Provenance) -> Segment {
    let segments = node_segments(before);
    let redex = provenance.redex();
    let hung = leftmost_variable(before, Position(redex.0 + 1));
    match (segments[redex.index()], segments[hung.index()]) {
        (Segment::Across { row, left, right }, Segment::Down { column, .. }) => {
            Segment::Across { row, left: left.max(column + 0.5), right }
        }
        (link, _) => link,
    }
}

/// The width of the argument of the step `provenance` describes, from the
/// diagram `before`.
fn dropped_width(before: &Tree, provenance: &Provenance) -> f64 {
    let from = node_segments(before);
    let argument = provenance.argument();
    let end = before.place(argument).end.index();
    let whole = (argument.index()..end).map(|at| from[at].rectangle()).reduce(PictureBox::union);
    whole.map_or(0.0, |whole| whole.right - whole.left)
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
        let still = Tween::still(&tree, &resting(&colours, &tree), &colours);
        let mut inks = Vec::new();
        still.inks(0.5, &Timing::new(Motion { hold: 0.0, ..Motion::DEFAULT }), &mut inks);
        assert!(inks.iter().all(|ink| !ink.moving()));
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

/// The tweens of every step of the normal-order reduction of `text`, at
/// rest in plain colours.
fn tweens(store: &mut TermStore, text: &str, colours: &StepColours) -> Vec<Tween> {
    steps(store, text)
        .iter()
        .map(|(before, after, provenance)| {
            Tween::new((before, after), provenance, &resting(colours, before), colours)
        })
        .collect()
}

#[test]
fn the_draw_order_is_constant_on_every_frame_in_which_a_line_is_lit() {
    let mut store = TermStore::new();
    let timing = Timing::new(Motion::DEFAULT);
    assert!(timing.start > 0.0 && timing.end < 1.0);
    let texts = [
        "λz. (λx. x x) (λy. z y)",
        "(λf x. f (f (f x))) (λy. y y)",
        "(λf x. f (f x)) (λf x. f x)",
        "λa. (λx y. y x x) (λb. a b)",
        "(λm n f x. m f (n f x)) (λf x. f (f x)) (λf x. f x)",
    ];
    let colours = colours();
    let mut compared = 0;
    for text in texts {
        // Frames through every step, one after another, each with the
        // step it is of.
        let tweens = tweens(&mut store, text, &colours);
        let frames: Vec<(usize, Vec<Ink>)> = tweens
            .iter()
            .enumerate()
            .flat_map(|(index, tween)| {
                (0..=40).map(move |part| {
                    let mut inks = Vec::new();
                    tween.inks(f64::from(part) / 40.0, &timing, &mut inks);
                    (index, inks)
                })
            })
            .collect();
        let lit = |inks: &[Ink]| inks.iter().any(|ink| ink.colour != colours.plain);
        assert!(frames.iter().any(|(_, inks)| lit(inks)), "{text}");
        for pair in frames.windows(2) {
            let ((step, first), (next, second)) = (&pair[0], &pair[1]);
            if !lit(first) && !lit(second) {
                continue;
            }
            // A frame with a line lit is drawn in the order of the frames
            // either side of it: one step's, lines known by their way.
            assert_eq!(step, next, "{text}: a step's order changes while it is lit");
            let order = |inks: &[Ink]| -> HashMap<String, usize> {
                inks.iter()
                    .enumerate()
                    .map(|(at, ink)| (format!("{:?}", (ink.from, ink.to)), at))
                    .collect()
            };
            let (before, after) = (order(first), order(second));
            for (one, &at) in &before {
                for (other, &other_at) in &before {
                    if let (Some(&now), Some(&other_now)) = (after.get(one), after.get(other)) {
                        assert_eq!(at < other_at, now < other_now, "{text} step {step}");
                        compared += 1;
                    }
                }
            }
        }
    }
    assert!(compared > 1000, "{compared}");
}

#[test]
fn a_step_starts_as_the_diagram_before_and_ends_as_the_diagram_after() {
    let mut store = TermStore::new();
    let timing = Timing::new(Motion::DEFAULT);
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
            let tween =
                Tween::new((before, after), provenance, &resting(&colours, before), &colours);
            let lines =
                |tree: &Tree| sorted(node_segments(tree).iter().map(|segment| segment.rectangle()));
            // The argument's root leaves the row of the redex's link to the
            // link, which covers it.
            let mut starting = node_segments(before);
            let root = leftmost_variable(before, provenance.argument());
            if let (Segment::Across { row, .. }, Segment::Down { column, top, .. }) =
                (starting[provenance.redex().index()], starting[root.index()])
                && provenance.copies() > 0
            {
                starting[root.index()] = Segment::Down { column, top, bottom: row - 0.5 };
            }
            // The redex's link leaves the unit of the line it hangs on to
            // that line, which is drawn over it at rest.
            starting[provenance.redex().index()] = beside_its_line(before, provenance);
            let starting = sorted(starting.iter().map(|segment| segment.rectangle()));
            assert_eq!(drawn(&tween, 0.0, &timing), starting, "{text} before");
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
            // Each step starts in the colours the step before ended in, at
            // rest, pixel by pixel.
            let ending_now = painted(&tween, 1.0, &timing, after.whole());
            if let Some(ending) = ending.replace(ending_now) {
                let starting = painted(&tween, 0.0, &timing, before.whole());
                assert_eq!(starting, ending, "{text} colours at {index}");
            }
        }
    }
}

#[test]
fn a_step_lights_up_before_it_moves_and_goes_back_to_rest_after_it() {
    let mut store = TermStore::new();
    let term = parse("(λx. x x) (λy. y)", &mut store).unwrap();
    let step = step(&mut store, term);
    let (before, after) = (tree(&store, term), tree(&store, step.term));
    let provenance = Provenance::new(&before, &after, step.redex, step.contractum).unwrap();
    let colours = colours();
    let arrived = resting(&colours, &before);
    let tween = Tween::new((&before, &after), &provenance, &arrived, &colours);
    let (redex, argument) = (colours.redex.unwrap(), colours.argument.unwrap());
    let contractum = colours.contractum.unwrap();
    let timing = Timing::new(Motion::DEFAULT);
    let worn = |within: f64| {
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        inks
    };
    // At rest as the step starts, and as it ends.
    for within in [0.0, 1.0] {
        assert!(worn(within).iter().all(|ink| ink.colour == colours.plain), "{within}");
    }
    // The parts light up while nothing moves, half way at half the time.
    let half = colours.plain.blended(redex, Motion::DEFAULT.easing.apply(0.5) as f32);
    assert!(worn(timing.start / 2.0).iter().any(|ink| ink.colour == half));
    assert_eq!(drawn(&tween, timing.start / 2.0, &timing), drawn(&tween, 0.0, &timing));
    // Lit as the morph starts: the occurrences and the binder in the
    // redex's colour, the argument in its own, the body in the
    // contractum's, the link plain.
    let inks = worn(timing.start);
    assert!(inks.iter().any(|ink| ink.colour == redex));
    assert!(inks.iter().any(|ink| ink.colour == argument));
    let lit = [redex, argument, contractum, colours.plain];
    assert!(inks.iter().all(|ink| lit.contains(&ink.colour)));
    // Only the link, plain, fades while the lines move, as far as they
    // have moved.
    let middle = (timing.start + timing.end) / 2.0;
    let inks = worn(middle);
    let fading: Vec<&Ink> = inks.iter().filter(|ink| ink.opacity < 1.0).collect();
    assert_eq!(fading.len(), 1);
    assert!(!fading[0].segment().is_down() && fading[0].colour == colours.plain);
    let faded = 1.0 - timing.progress(middle);
    assert!((f64::from(fading[0].opacity) - faded).abs() < 1e-6);
    // Landed, `(λy. y) (λy. y)`: the application is the body's and the
    // rest is the copies', but for what the application lengthens the
    // copies' lines by, from its top edge down, which is no variable's.
    // The redex's link has gone: nothing is left faded, and so nothing
    // of it inside the body's link it went into.
    let inks = worn(timing.end);
    assert!(inks.iter().all(|ink| ink.opacity >= 1.0));
    let links =
        inks.iter().filter(|ink| matches!(ink.segment(), Segment::Across { row, .. } if row > 0.5));
    assert!(links.into_iter().all(|ink| ink.colour == contractum));
    let plain: Vec<Segment> = inks
        .iter()
        .filter(|ink| ink.colour == colours.plain && ink.segment().length() > 0.0)
        .map(Ink::segment)
        .collect();
    assert!(
        plain.iter().all(
            |segment| matches!(segment, Segment::Down { column, top, .. } if [1.5, 5.5].contains(column) && *top >= 2.0)
        ),
        "{plain:?}"
    );
    assert!(inks.iter().all(|ink| [contractum, argument, colours.plain].contains(&ink.colour)));
    // They go back to rest while nothing moves or fades.
    let resting = (timing.end + 1.0) / 2.0;
    assert!(worn(resting).iter().all(|ink| ink.opacity == 1.0));
    assert_eq!(drawn(&tween, resting, &timing), drawn(&tween, 1.0, &timing));
    assert!(worn(resting).iter().any(|ink| ink.colour != colours.plain));
    // A step with no hold lights nothing up.
    let unlit = Timing::new(Motion { hold: 0.0, ..Motion::DEFAULT });
    let mut inks = Vec::new();
    tween.inks(0.5, &unlit, &mut inks);
    assert!(inks.iter().all(|ink| ink.colour == colours.plain));
}

#[test]
fn copies_can_land_as_a_mix_of_the_argument_and_the_variable() {
    let mut store = TermStore::new();
    let term = parse("(λx. x x) (λy. y)", &mut store).unwrap();
    let step = step(&mut store, term);
    let (before, after) = (tree(&store, term), tree(&store, step.term));
    let provenance = Provenance::new(&before, &after, step.redex, step.contractum).unwrap();
    let colours = StepColours { copies: CopyTint::Mix, ..colours() };
    let arrived = resting(&colours, &before);
    let tween = Tween::new((&before, &after), &provenance, &arrived, &colours);
    let timing = Timing::new(Motion::DEFAULT);
    let mixed = colours.argument.unwrap().blended(colours.redex.unwrap(), 0.5);
    let mut inks = Vec::new();
    tween.inks(timing.end, &timing, &mut inks);
    let contractum = colours.contractum.unwrap();
    let landed = [contractum, mixed, colours.plain];
    assert!(inks.iter().all(|ink| landed.contains(&ink.colour)));
    assert!(inks.iter().filter(|ink| ink.colour == mixed).count() >= 4);
    // And they go back to rest.
    inks.clear();
    tween.inks(1.0, &timing, &mut inks);
    assert!(inks.iter().all(|ink| ink.colour == colours.plain));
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
    let arrived = resting(&colours, &before);
    let tween = Tween::new((&before, &after), &provenance, &arrived, &colours);
    let timing = Timing::new(Motion::DEFAULT);
    let pairs = pairs_of(&before, &after, &provenance);
    for within in [timing.start + 0.01, timing.landing() / 2.0, 0.9] {
        let progress = timing.progress(within);
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        // Every segment of every copy is on its way from the argument's
        // segment, every edge as far along as the morph, and whole.
        let mut seen = [0; 2];
        for pair in &pairs {
            let Pairing::Copied { copy } = pair.pairing else { continue };
            let way = pair.from.mixed(pair.to, progress);
            let ink = inks
                .iter()
                .find(|ink| ink.segment().travel(way).1 < 1e-9)
                .unwrap_or_else(|| panic!("copy {copy} at {within}"));
            assert_eq!(ink.opacity, 1.0);
            seen[copy as usize] += 1;
        }
        assert_eq!(seen, [2, 2]);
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
        "(λp. p (λx y. y) (λx y. x)) (λx y. x)",
        "λa. (λx. a (λb c d. d) x) (λe. e)",
    ];
    for text in texts {
        for (index, (before, after, provenance)) in steps(&mut store, text).iter().enumerate() {
            let (from, to) = (node_segments(before), node_segments(after));
            let pairs = pairs((before, &from), (after, &to), provenance);
            let at = |pair: &Pair| format!("{text} step {index}: {pair:?}");
            // The line of the copy an occurrence becomes: above its foot,
            // and below.
            let cut_below = |pair: &Pair| {
                let line = to[pair.after.unwrap().index()];
                let Segment::Down { column, top, bottom } = line else {
                    panic!("{}", at(pair));
                };
                let foot = pair.to.ends().0.1;
                (
                    Segment::Down { column, top, bottom: foot },
                    Segment::Down { column, top: foot, bottom },
                )
            };
            let mut ends = vec![0; to.len()];
            let mut starts = vec![0; from.len()];
            // The argument's root, its leftmost line, starts the copies but
            // for the row of the redex's link, which is the link's; and an
            // occurrence's line is two pieces where applications lengthen
            // it.
            let piece_of = |pair: &Pair| {
                let whole = from[pair.before.index()];
                let (Segment::Down { column, top, bottom }, Segment::Down { column: line, .. }) =
                    (pair.from, whole)
                else {
                    return false;
                };
                let (whole_top, whole_bottom) = whole.ends();
                column == line
                    && pair.from != whole
                    && (top == whole_top.1 || bottom == whole_bottom.1)
            };
            for pair in &pairs {
                if pair.pairing == Pairing::Link {
                    assert_eq!(pair.from, beside_its_line(before, provenance), "{}", at(pair));
                } else if !piece_of(pair) && !matches!(pair.pairing, Pairing::Cap { .. }) {
                    assert_eq!(pair.from, from[pair.before.index()], "{}", at(pair));
                }
                match pair.pairing {
                    Pairing::Same => {
                        let after = pair.after.unwrap();
                        assert_eq!(pair.to, to[after.index()], "{}", at(pair));
                        ends[after.index()] += 1;
                    }
                    Pairing::Copied { .. } => {
                        if piece_of(pair) {
                            let Segment::Across { row, .. } = from[provenance.redex().index()]
                            else {
                                panic!("{}", at(pair));
                            };
                            let whole = from[pair.before.index()];
                            assert_eq!(pair.from.ends().0, whole.ends().0, "{}", at(pair));
                            assert_eq!(pair.from.ends().1.1, row - 0.5, "{}", at(pair));
                        }
                        let after = pair.after.unwrap();
                        let occurrence = pairs.iter().find(|other| {
                            other.pairing == Pairing::Occurrence && other.after == Some(after)
                        });
                        let extension = pairs.iter().find(|other| {
                            other.pairing == Pairing::Extension && other.after == Some(after)
                        });
                        match occurrence {
                            // The copy's leftmost line ends where the line
                            // of the occurrence it replaced starts, which
                            // ends where its extension starts, if it has
                            // one, and they are the line after the step.
                            Some(occurrence) => {
                                let (Segment::Down { column, top, bottom }, whole) =
                                    (pair.to, to[after.index()])
                                else {
                                    panic!("{}", at(pair));
                                };
                                assert_eq!(
                                    occurrence.to,
                                    Segment::Down {
                                        column,
                                        top: bottom,
                                        bottom: occurrence.to.ends().1.1
                                    },
                                    "{}",
                                    at(pair)
                                );
                                let lowest = extension.unwrap_or(occurrence).to.ends().1.1;
                                if let Some(extension) = extension {
                                    let ((_, top), _) = extension.to.ends();
                                    assert_eq!(top, occurrence.to.ends().1.1, "{}", at(pair));
                                }
                                let joined = Segment::Down { column, top, bottom: lowest };
                                assert_eq!(joined, whole, "{}", at(pair));
                            }
                            None => assert_eq!(pair.to, to[after.index()], "{}", at(pair)),
                        }
                        ends[after.index()] += 1;
                        starts[pair.before.index()] += 1;
                    }
                    // It ends on the top edge of the line across it meets,
                    // before the step and after it, if it meets one.
                    Pairing::Occurrence => {
                        assert!(pair.after.is_some());
                        let whole = from[pair.before.index()];
                        if let Some(link) = first_link_across(before, whole) {
                            assert_eq!(pair.from.ends().1.1, link, "{}", at(pair));
                        }
                        let (_, lower) = cut_below(pair);
                        if let Some(link) = first_link_across(after, lower) {
                            assert_eq!(pair.to.ends().1.1, link.max(lower.ends().0.1));
                        }
                    }
                    // The variable's line above and the extension below
                    // are its whole line.
                    Pairing::Extension => {
                        let own = pairs
                            .iter()
                            .find(|other| {
                                other.pairing == Pairing::Occurrence && other.before == pair.before
                            })
                            .unwrap();
                        let whole = from[pair.before.index()];
                        assert_eq!(own.from.ends().0, whole.ends().0, "{}", at(pair));
                        assert_eq!(own.from.ends().1, pair.from.ends().0, "{}", at(pair));
                        assert_eq!(pair.from.ends().1, whole.ends().1, "{}", at(pair));
                    }
                    // The binder of a variable that does not occur shrinks
                    // to nothing at its start.
                    Pairing::Shrinks => {
                        let departure = provenance.departures()[pair.before.index()];
                        assert_eq!(departure, Departure::Redex, "{}", at(pair));
                        assert_ne!(pair.before, provenance.redex(), "{}", at(pair));
                        assert_eq!(provenance.copies(), 0, "{}", at(pair));
                        assert_eq!(pair.to, pair.from.shrunk_to_start(), "{}", at(pair));
                    }
                    // The link goes with the copy on the leftmost
                    // occurrence, or slides with an argument nothing is
                    // made of, keeping its length; an argument nothing is
                    // made of slides right by its width as it fades.
                    Pairing::Link => {
                        assert_eq!(pair.before, provenance.redex(), "{}", at(pair));
                        assert!(pair.from.length() > 0.0, "{}", at(pair));
                        if provenance.copies() == 0 {
                            let by = dropped_width(before, provenance);
                            assert_eq!(pair.to, pair.from.moved_right(by), "{}", at(pair));
                        }
                    }
                    Pairing::FadesOut => {
                        let argument = provenance.argument();
                        let end = before.place(argument).end;
                        assert_eq!(provenance.copies(), 0, "{}", at(pair));
                        assert!(argument <= pair.before && pair.before < end, "{}", at(pair));
                        let by = dropped_width(before, provenance);
                        assert!(by >= 1.0, "{}", at(pair));
                        assert_eq!(pair.to, pair.from.moved_right(by), "{}", at(pair));
                    }
                    // The binder's pieces are its whole line, each a unit
                    // wide in the end, a unit above the foot of its copy's
                    // line, on it.
                    Pairing::Cap { copy } => {
                        let mut caps: Vec<Segment> = pairs
                            .iter()
                            .filter(|other| matches!(other.pairing, Pairing::Cap { .. }))
                            .map(|other| other.from)
                            .collect();
                        caps.sort_by(|one, other| one.ends().0.0.total_cmp(&other.ends().0.0));
                        let whole = from[pair.before.index()];
                        assert_eq!(caps[0].ends().0, whole.ends().0, "{}", at(pair));
                        assert_eq!(caps[caps.len() - 1].ends().1, whole.ends().1, "{}", at(pair));
                        assert!(caps.windows(2).all(|two| two[0].ends().1 == two[1].ends().0));
                        let copied = pairs
                            .iter()
                            .find(|other| {
                                other.pairing == Pairing::Copied { copy } && piece_of(other)
                            })
                            .unwrap();
                        let Segment::Down { column, bottom, .. } = copied.to else {
                            panic!("{}", at(pair));
                        };
                        let (left, right) = (column - 0.5, column + 0.5);
                        let cap = Segment::Across { row: bottom - 0.5, left, right };
                        assert_eq!(pair.to, cap, "{}", at(pair));
                    }
                }
                if !matches!(
                    pair.pairing,
                    Pairing::Copied { .. } | Pairing::Extension | Pairing::Cap { copy: 1.. }
                ) {
                    starts[pair.before.index()] += 1;
                }
            }
            assert!(ends.iter().all(|&count| count == 1), "{text} step {index}: {ends:?}");
            // Every segment of the argument goes to every copy.
            for (position, &count) in starts.iter().enumerate() {
                let expected = match provenance.departures()[position] {
                    Departure::Argument => provenance.copies().max(1),
                    _ => 1,
                };
                assert_eq!(count, expected, "{text} step {index} at {position}");
            }
            // Only what nothing is made of fades.
            let fading = pairs.iter().filter(|pair| pair.pairing == Pairing::FadesOut).count();
            if provenance.copies() > 0 {
                assert_eq!(fading, 0, "{text} step {index}");
            }
        }
    }
}

#[test]
fn a_copying_step_carries_a_whole_copy_to_each_occurrence_and_leaves_its_line_in_its_column() {
    let mut store = TermStore::new();
    // `(λx. x x) (λy. y)`: the application, `λx`, the body's application,
    // its two occurrences of `x`, and the argument, `λy` and `y`; after
    // it, the body's application and the two copies, `λy` and `y` each.
    let steps = steps(&mut store, "(λx. x x) (λy. y)");
    let (before, after, provenance) = &steps[0];
    let pairs = pairs_of(before, after, provenance);
    let (from, to) = (node_segments(before), node_segments(after));
    let find = |at: u32, pairing: Pairing| {
        let found: Vec<&Pair> = pairs
            .iter()
            .filter(|pair| pair.before == Position(at) && pair.pairing == pairing)
            .filter(|pair| pair.from.is_down() == from[at as usize].is_down())
            .collect();
        assert_eq!(found.len(), 1, "{pairing:?} from {at}");
        *found[0]
    };
    let down = |column: f64, top: f64, bottom: f64| Segment::Down { column, top, bottom };
    let across = |row: f64, left: f64, right: f64| Segment::Across { row, left, right };
    // Both copies are carried alike from the argument, which is left empty.
    for (copy, (line, stem)) in [(0, (1, 2)), (1, (3, 4))] {
        assert_eq!(find(5, Pairing::Copied { copy }).after, Some(Position(line)));
        assert_eq!(find(5, Pairing::Copied { copy }).to, to[line as usize]);
        assert_eq!(find(6, Pairing::Copied { copy }).after, Some(Position(stem)));
    }
    assert!(pairs.iter().all(|pair| pair.to != from[5] && pair.to != from[6]));
    // The argument's root goes whole, from `λy` down to the redex's link,
    // whose row is the link's, and shrinks from below to a unit under
    // `λy`, its lowest line across, at every copy.
    assert_eq!(from[0], across(4.5, 1.0, 10.0));
    assert_eq!(from[6], down(9.5, 1.0, 5.0));
    for copy in [0, 1] {
        assert_eq!(find(6, Pairing::Copied { copy }).from, down(9.5, 1.0, 4.0));
    }
    assert_eq!(find(6, Pairing::Copied { copy: 0 }).to, down(1.5, 1.0, 2.0));
    assert_eq!(find(6, Pairing::Copied { copy: 1 }).to, down(5.5, 1.0, 2.0));
    assert!(pairs.iter().filter(|pair| pair.before == Position(6)).count() == 2);
    // Each occurrence stays in its column, its top coming down onto the
    // copy's foot and its bottom on the top edge of the body's link, which
    // the step leaves where it is. The first is the redex's leftmost line,
    // down past the link to the foot of the application: the variable
    // itself is its line down to the body's link, and below is the rest of
    // its line, which goes to the rest of the copy's. The copy's foot is
    // on the link, so each shrinks to nothing there.
    assert_eq!(from[3], down(1.5, 1.0, 7.0));
    let first = find(3, Pairing::Occurrence);
    assert_eq!(first.from, down(1.5, 1.0, 2.0));
    assert_eq!((first.after, first.to), (Some(Position(2)), down(1.5, 2.0, 2.0)));
    let lengthened = find(3, Pairing::Extension);
    assert_eq!((lengthened.from, lengthened.to), (down(1.5, 2.0, 7.0), down(1.5, 2.0, 5.0)));
    assert_eq!(to[2], down(1.5, 1.0, 5.0));
    let second = find(4, Pairing::Occurrence);
    assert_eq!(second.from, down(5.5, 1.0, 2.0));
    assert_eq!((second.after, second.to), (Some(Position(4)), down(5.5, 2.0, 2.0)));
    assert_eq!(find(4, Pairing::Extension).to, down(5.5, 2.0, 3.0));
    assert_eq!(from[4], down(5.5, 1.0, 3.0));
    // The body's application stays. The redex's link, drawn from the
    // right edge of the first occurrence's line, which it hangs on, so as
    // never to cover it, goes with the first copy, its right end on the
    // copy's foot and on the row under it, its left end on that line,
    // which the copy lands on: so it shrinks to nothing on the body's link.
    assert_eq!(find(2, Pairing::Same).after, Some(Position(0)));
    let Segment::Across { row: body, .. } = find(2, Pairing::Same).to else {
        panic!("a link runs across");
    };
    assert_eq!(body, 2.5);
    assert_eq!(find(0, Pairing::Link).from, across(4.5, 2.0, 10.0));
    assert_eq!(find(0, Pairing::Link).to, across(2.5, 2.0, 2.0));
    // `λx` is cut half way between the occurrences, and each piece shrinks
    // onto its copy's line, to the unit over it, a unit above the copy's
    // foot.
    assert_eq!(from[1], across(0.5, 0.0, 7.0));
    let cap = |copy| find(1, Pairing::Cap { copy });
    assert_eq!((cap(0).from, cap(0).to), (across(0.5, 0.0, 3.5), across(1.5, 1.0, 2.0)));
    assert_eq!((cap(1).from, cap(1).to), (across(0.5, 3.5, 7.0), across(1.5, 5.0, 6.0)));
    assert_eq!(pairs.len(), after.places().len() + 7);
}

#[test]
fn every_position_length_and_fade_of_a_step_goes_by_one_easing() {
    let mut store = TermStore::new();
    let colours = colours();
    let tweens = tweens(&mut store, "(λf x. f (f x)) (λf x. f x)", &colours);
    for easing in [Easing::Smooth, Easing::EaseIn, Easing::ExpoOut] {
        let timing = Timing::new(Motion { easing, ..Motion::DEFAULT });
        let (start, end) = (timing.start, timing.end);
        assert!(0.0 < start && end < 1.0);
        for tween in &tweens {
            for sample in 0..=64 {
                let within = f64::from(sample) / 64.0;
                let mut inks = Vec::new();
                tween.inks(within, &timing, &mut inks);
                // The one easing over the morph, and over the light coming
                // up before it and going after it.
                let moved = easing.apply(((within - start) / (end - start)).clamp(0.0, 1.0));
                let (rising, falling) = (
                    easing.apply((within / start).clamp(0.0, 1.0)),
                    easing.apply(((1.0 - within) / (1.0 - end)).clamp(0.0, 1.0)),
                );
                let lit = f64::from(timing.lit(within));
                let close = |one: f64, other: f64| (one - other).abs() < 1e-6;
                if within < start {
                    assert!(close(lit, rising), "{easing} lit at {within}");
                } else if within > end {
                    assert!(close(lit, falling), "{easing} lit at {within}");
                }
                for ink in &inks {
                    assert!(close(ink.progress, moved), "{easing} at {within}");
                    // Every end, and so every length and width, is where
                    // it starts and a share of the way to where it ends,
                    // the same share for all.
                    let ((from, to), now) =
                        ((ink.from.ends(), ink.to.ends()), ink.segment().ends());
                    for (start, end, now) in [(from.0, to.0, now.0), (from.1, to.1, now.1)] {
                        assert!(close(now.0, start.0 + moved * (end.0 - start.0)));
                        assert!(close(now.1, start.1 + moved * (end.1 - start.1)));
                    }
                    let (was, will) = (ink.from.length(), ink.to.length());
                    assert!(close(ink.segment().length(), was + moved * (will - was)));
                    // What fades fades as it moves.
                    let opacity = f64::from(ink.opacity);
                    assert!(opacity == 1.0 || close(opacity, 1.0 - moved), "{easing} at {within}");
                }
            }
        }
    }
}

#[test]
fn every_change_in_a_step_starts_on_one_frame_and_lands_on_one_frame() {
    let mut store = TermStore::new();
    let colours = colours();
    // A step of three seconds, sixty frames a second: a fixed time, however
    // far its lines go.
    let frames = 180u32;
    let timing = Timing::new(Motion::DEFAULT);
    let within = |frame: u32| f64::from(frame) / f64::from(frames);
    let starts = (0..=frames).find(|&frame| within(frame) > timing.start).unwrap();
    let lands = (0..=frames).find(|&frame| within(frame) >= timing.end).unwrap();
    assert!(0 < starts && starts < lands && lands < frames);
    let texts = [
        "(λf x. f (f (f x))) (λy. y y)",
        "(λm n f x. m f (n f x)) (λf x. f (f x)) (λf x. f x)",
        "(λx. λy. y) (λw. w w)",
    ];
    for text in texts {
        for (index, tween) in tweens(&mut store, text, &colours).iter().enumerate() {
            let at = |frame: u32| {
                let mut inks = Vec::new();
                tween.inks(within(frame), &timing, &mut inks);
                inks
            };
            let step = format!("{text} step {index}");
            // Nothing has moved or faded on the frame before the morph.
            for ink in at(starts - 1) {
                assert_eq!((ink.segment(), ink.opacity), (ink.from, 1.0), "{step}");
            }
            // Everything that moves has left on the first frame of it, and
            // none has arrived on its last.
            for ink in at(starts).iter().filter(|ink| ink.moving()) {
                assert_ne!(ink.segment(), ink.from, "{step}");
            }
            for ink in at(lands - 1) {
                if ink.moving() {
                    assert_ne!(ink.segment(), ink.to, "{step}");
                }
                assert!(ink.opacity > 0.0, "{step}");
            }
            // Everything is where it ends, and what fades has gone, on the
            // frame the morph ends and every frame after it.
            for frame in lands..=frames {
                for ink in at(frame) {
                    assert_eq!((ink.segment(), ink.opacity), (ink.to, 1.0), "{step} {frame}");
                }
            }
        }
    }
}

#[test]
fn a_binder_is_cut_into_a_t_over_each_occurrence_whose_arms_shrink_onto_its_line() {
    let mut store = TermStore::new();
    let texts = [
        "(λx. x x) (λy. y)",
        "(λf x. f (f x)) (λf x. f x)",
        "(λm n f x. m f (n f x)) (λf x. f (f x)) (λf x. f x)",
        "λa. (λx y. y x x) (λb. a b)",
        "(λx. x) (λy. y)",
    ];
    let mut caps = 0;
    for text in texts {
        for (index, (before, after, provenance)) in steps(&mut store, text).iter().enumerate() {
            let pairs = pairs_of(before, after, provenance);
            let at = format!("{text} step {index}");
            for cap in pairs.iter().filter(|pair| matches!(pair.pairing, Pairing::Cap { .. })) {
                let Pairing::Cap { copy } = cap.pairing else { unreachable!() };
                caps += 1;
                // The occurrence the copy takes the place of, and the line
                // of the copy that lands on it.
                let stem = pairs
                    .iter()
                    .find(|pair| {
                        pair.pairing == Pairing::Occurrence
                            && provenance.departures()[pair.before.index()]
                                == Departure::Occurrence { copy }
                    })
                    .unwrap();
                let line = pairs
                    .iter()
                    .filter(|pair| pair.pairing == Pairing::Copied { copy })
                    .find(|pair| pair.after == stem.after)
                    .unwrap();
                let mut widths = Vec::new();
                for amount in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] {
                    let (bar, down) =
                        (cap.from.mixed(cap.to, amount), stem.from.mixed(stem.to, amount));
                    let (bar, down) = (bar.rectangle(), down.rectangle());
                    // A unit high, over the whole width of its occurrence's
                    // line, whose top it holds.
                    assert!((bar.bottom - bar.top - 1.0).abs() < 1e-9, "{at} at {amount}");
                    assert!(bar.left <= down.left + 1e-9 && down.right <= bar.right + 1e-9, "{at}");
                    assert!((bar.bottom - down.top).abs() < 1e-9, "{at} at {amount}");
                    widths.push(bar.right - bar.left);
                }
                // Its arms shrink all the way onto the line, leaving the
                // unit over it as the copy's foot reaches the occurrence's
                // top.
                assert!(widths.windows(2).all(|two| two[1] <= two[0] + 1e-9), "{at}");
                assert_eq!(*widths.last().unwrap(), 1.0, "{at}");
                let Segment::Down { bottom: foot, .. } = line.to else {
                    panic!("a root runs down")
                };
                assert_eq!(cap.to.rectangle().bottom, foot, "{at}");
                // That unit is the copy's foot, which covers it.
                let (end, root) = (cap.to.rectangle(), line.to.rectangle());
                assert_eq!((end.left, end.right), (root.left, root.right), "{at}");
                assert!(root.top <= end.top, "{at}");
            }
        }
    }
    assert!(caps > 6);
}

#[test]
fn a_binder_s_pieces_turn_with_their_occurrences() {
    let mut store = TermStore::new();
    let mut colours = colours();
    colours.copies = CopyTint::Mix;
    let steps = steps(&mut store, "(λf x. f (f (f x))) (λy. y y)");
    let (before, after, provenance) = &steps[0];
    let tween = Tween::new((before, after), provenance, &resting(&colours, before), &colours);
    let timing = Timing::new(Motion::DEFAULT);
    let pairs = pairs_of(before, after, provenance);
    // Where each occurrence's line starts, under its piece of the binder.
    let tops: Vec<(f64, f64)> = pairs
        .iter()
        .filter(|pair| pair.pairing == Pairing::Occurrence)
        .map(|pair| pair.from.mixed(pair.to, 0.0).ends().0)
        .collect();
    assert_eq!(tops.len(), 3);
    // Where each piece of the binder starts.
    let caps: Vec<Segment> = pairs
        .iter()
        .filter(|pair| matches!(pair.pairing, Pairing::Cap { .. }))
        .map(|pair| pair.from)
        .collect();
    for sample in 1..32 {
        let within = f64::from(sample) / 32.0;
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        let progress = timing.progress(within);
        let occurrences: Vec<&Ink> = inks
            .iter()
            .filter(|ink| ink.from.is_down() && tops.contains(&ink.from.ends().0))
            .collect();
        if progress >= 1.0 {
            continue;
        }
        let pieces: Vec<&Ink> = inks.iter().filter(|ink| caps.contains(&ink.from)).collect();
        assert_eq!((occurrences.len(), pieces.len()), (3, 3), "at {within}");
        // Every piece is in the colour of the occurrence it is over, as it
        // lights up, as it turns and as it goes.
        for piece in pieces {
            let Segment::Across { left, right, .. } = piece.segment() else { unreachable!() };
            let under = occurrences
                .iter()
                .find(|ink| {
                    let Segment::Down { column, .. } = ink.segment() else { unreachable!() };
                    left <= column && column <= right
                })
                .unwrap();
            assert_eq!(piece.colour, under.colour, "at {within}");
        }
    }
}

/// Checks the redex's link of the step from `before` to `after` that
/// `provenance` describes, named `named`, at every part of [`PROGRESSES`]
/// of a morph timed by `timing`: drawn from the right edge of the line its
/// function hangs from to its own right end, it fades as the step goes;
/// with copies, its left end stays as far right of that line, its right
/// end as far right of the foot of the first copy and its row as far
/// under it as they start, its row on that line, which reaches it; with
/// none, it keeps its length, sliding with the argument.
fn link_follows(named: &str, (before, after): (&Tree, &Tree), provenance: &Provenance) {
    let timing = Timing::new(Motion::DEFAULT);
    let pairs = pairs_of(before, after, provenance);
    let from = node_segments(before);
    let redex = provenance.redex();
    let links: Vec<&Pair> = pairs.iter().filter(|pair| pair.pairing == Pairing::Link).collect();
    assert_eq!(links.len(), 1, "{named}");
    let link = links[0];
    assert_eq!(link.before, redex, "{named}");
    let hung = leftmost_variable(before, Position(redex.0 + 1));
    let Segment::Down { column, .. } = from[hung.index()] else { panic!("a line runs down") };
    let ((drawn, row), (right, _)) = link.from.ends();
    let (_, (whole, _)) = from[redex.index()].ends();
    assert_eq!(right, whole, "{named}");
    assert!(drawn >= column + 0.5 && drawn < right, "{named}");
    // The line the function hangs from, in its pieces, and the first
    // copy's root.
    let bar: Vec<&Pair> = pairs
        .iter()
        .filter(|pair| pair.before == hung)
        .filter(|pair| {
            matches!(pair.pairing, Pairing::Same | Pairing::Occurrence | Pairing::Extension)
        })
        .collect();
    let root = leftmost_variable(before, provenance.argument());
    let copy = pairs
        .iter()
        .find(|pair| pair.before == root && pair.pairing == Pairing::Copied { copy: 0 });
    let colours = colours();
    let tween = Tween::new((before, after), provenance, &resting(&colours, before), &colours);
    for progress in PROGRESSES {
        let within = within_at(&timing, progress);
        let eased = timing.progress(within);
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        let at = format!("{named} at {progress}");
        let Some(ink) = inks.iter().find(|ink| ink.from == link.from && ink.to == link.to) else {
            assert!(eased >= 1.0, "{at}");
            continue;
        };
        assert!((f64::from(ink.opacity) - (1.0 - eased)).abs() < 1e-6, "{at}");
        let ((left, now), (right_now, _)) = ink.segment().ends();
        assert!(left <= right_now, "{at}");
        let Some(copy) = copy else {
            assert!((right_now - left - (right - drawn)).abs() < 1e-9, "{at}");
            continue;
        };
        let Segment::Down { column: line, top, bottom } = bar[0].from.mixed(bar[0].to, eased)
        else {
            panic!("a line runs down")
        };
        let (top, bottom) = bar.iter().fold((top, bottom), |(top, bottom), pair| {
            let ((_, upper), (_, lower)) = pair.from.mixed(pair.to, eased).ends();
            (top.min(upper), bottom.max(lower))
        });
        let ((foot, _), (_, foot_row)) = copy.from.mixed(copy.to, eased).ends();
        let ((started, _), (_, started_row)) = copy.from.ends();
        assert!((left - line - (drawn - column)).abs() < 1e-9, "{at}: {left} beside {line}");
        assert!((right_now - foot - (right - started)).abs() < 1e-9, "{at}: {right_now} {foot}");
        assert!((now - foot_row - (row - started_row)).abs() < 1e-9, "{at}: {now} {foot_row}");
        assert!(top <= now && now <= bottom, "{at}: {now} off {top}..{bottom}");
    }
}

#[test]
fn a_redex_s_link_stays_on_the_line_it_hangs_on_and_on_the_first_copy_s_foot_as_it_fades() {
    let mut store = TermStore::new();
    let texts = [
        "λz. (λx. x x) (λy. z y)",
        "λz. z ((λx. x x) (λy. y))",
        "(λf x. f (f x)) (λf x. f x)",
        "λa. (λx y. y x x) (λb. a b)",
        "(λm n f x. m f (n f x)) (λf x. f (f x)) (λf x. f x)",
        "(λx y. y) (λa. a)",
        "λf. (λx. f x) f",
        "λf g. (λx. f (g x)) (λy. y)",
    ];
    let mut checked = 0;
    for text in texts {
        for (index, (before, after, provenance)) in steps(&mut store, text).iter().enumerate() {
            link_follows(&format!("{text} {index}"), (before, after), provenance);
            checked += 1;
        }
    }
    assert!(checked > 10);
}

#[test]
fn every_card_step_s_link_stays_on_the_lines_it_joins_as_it_fades() {
    let mut checked = 0;
    for (name, _, steps) in card_steps() {
        for (index, (before, after, provenance)) in steps.iter().enumerate() {
            link_follows(&format!("{name} step {index}"), (before, after), provenance);
            checked += 1;
        }
    }
    assert!(checked > 300);
}

#[test]
fn an_argument_no_copy_is_made_of_slides_right_by_its_width_as_it_fades_and_the_link_with_it() {
    let mut store = TermStore::new();
    let mut checked = 0;
    for text in ["(λx y. y) (λa. a)", "(λx. λy. y) (λa b. b a)", "λz. (λx. z) (λa. a a)"] {
        for (before, after, provenance) in steps(&mut store, text) {
            if provenance.copies() > 0 {
                continue;
            }
            let pairs = pairs_of(&before, &after, &provenance);
            let argument = provenance.argument();
            let end = before.place(argument).end;
            let from = node_segments(&before);
            let by = dropped_width(&before, &provenance);
            let dropped: Vec<&Pair> =
                pairs.iter().filter(|pair| pair.pairing == Pairing::FadesOut).collect();
            // Every line of the argument, each by the argument's width.
            assert_eq!(dropped.len(), end.index() - argument.index(), "{text}");
            for pair in dropped {
                let slid = from[pair.before.index()].moved_right(by);
                assert_eq!((pair.from, pair.to), (from[pair.before.index()], slid), "{text}");
            }
            let link = pairs.iter().find(|pair| pair.pairing == Pairing::Link).unwrap();
            assert_eq!(link.to, link.from.moved_right(by), "{text}");
            checked += 1;
        }
    }
    assert_eq!(checked, 3);
}

/// The bottom of the lowest line across that the subterm at `root` of
/// `tree` draws, if it draws one.
fn lowest_across(tree: &Tree, root: Position) -> Option<f64> {
    let end = tree.place(root).end;
    let strokes = tree.place(root).strokes.start..tree.place(Position(end.0 - 1)).strokes.end;
    tree.strokes()[strokes]
        .iter()
        .filter(|stroke| matches!(stroke.role, Role::AbstractionLine | Role::ApplicationLink))
        .map(|stroke| stroke.rectangle.bottom)
        .reduce(f64::max)
}

#[test]
fn an_argument_s_root_only_shrinks_to_a_unit_and_every_occurrence_ends_on_the_line_it_meets() {
    let mut store = TermStore::new();
    let texts = [
        "(λx. x x) (λy. y)",
        "λz. (λx. x x) (λy. z y)",
        "(λf x. f (f x)) (λf x. f x)",
        "λa. (λx y. y x x) (λb. a b)",
        "(λm n f x. m f (n f x)) (λf x. f (f x)) (λf x. f x)",
        "λa. (λx. x x) a",
    ];
    let amounts = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0];
    let (mut roots, mut met) = (0, 0);
    for text in texts {
        for (index, (before, after, provenance)) in steps(&mut store, text).iter().enumerate() {
            let (from, to) = (node_segments(before), node_segments(after));
            let pairs = pairs((before, &from), (after, &to), provenance);
            let at = |pair: &Pair| format!("{text} step {index}: {pair:?}");
            let lengths = |pair: &Pair| -> Vec<f64> {
                amounts.iter().map(|&amount| pair.from.mixed(pair.to, amount).length()).collect()
            };
            // Every occurrence that meets a line across ends on its top
            // edge in every frame, wherever that line goes, and never
            // reaches into it.
            for pair in pairs.iter().filter(|pair| pair.pairing == Pairing::Occurrence) {
                assert!(lengths(pair).iter().all(|&length| length >= 0.0), "{}", at(pair));
                let Segment::Down { column, bottom, .. } = pair.from else {
                    panic!("{}", at(pair))
                };
                let Some(line) = pairs.iter().find(|other| {
                    other.pairing == Pairing::Same
                        && matches!(other.from, Segment::Across { row, left, right }
                            if row - 0.5 == bottom && left <= column && column <= right)
                }) else {
                    continue;
                };
                met += 1;
                for &amount in &amounts {
                    let Segment::Down { bottom, .. } = pair.from.mixed(pair.to, amount) else {
                        unreachable!()
                    };
                    let Segment::Across { row, .. } = line.from.mixed(line.to, amount) else {
                        unreachable!()
                    };
                    assert!((bottom - (row - 0.5)).abs() < 1e-9, "{} at {amount}", at(pair));
                }
            }
            if provenance.copies() == 0 {
                continue;
            }
            // The argument's root is one line a copy, which only shrinks,
            // to a unit below the copy's lowest line across, or, for a copy
            // that is a bare variable, goes as far down as the occurrence
            // it replaces is red.
            let root = leftmost_variable(before, provenance.argument());
            let carried: Vec<&Pair> = pairs.iter().filter(|pair| pair.before == root).collect();
            assert_eq!(carried.len(), provenance.copies() as usize, "{text} step {index}");
            for pair in carried {
                let Pairing::Copied { copy } = pair.pairing else { panic!("{}", at(pair)) };
                let copy_root = provenance
                    .origins()
                    .iter()
                    .position(|origin| {
                        origin.arrival == Arrival::Copy { copy }
                            && origin.position == provenance.argument()
                    })
                    .map(|at| Position(at as u32))
                    .unwrap();
                let ((_, top), (_, bottom)) = pair.to.ends();
                let line = to[pair.after.unwrap().index()].ends().1.1;
                match lowest_across(after, copy_root) {
                    Some(lowest) => {
                        let lengths = lengths(pair);
                        let shrinks = lengths.windows(2).all(|two| two[1] <= two[0] + 1e-9);
                        assert!(shrinks, "{}", at(pair));
                        assert_eq!(bottom, (lowest + 1.0).min(line - 1.0), "{}", at(pair));
                    }
                    None => {
                        let red = pairs
                            .iter()
                            .find(|other| {
                                other.pairing == Pairing::Occurrence && other.after == pair.after
                            })
                            .unwrap_or_else(|| panic!("{}", at(pair)));
                        let ((_, red_top), (_, red_bottom)) = red.to.ends();
                        assert!(bottom >= top && bottom <= line, "{}", at(pair));
                        assert_eq!((red_top, red_bottom), (bottom, bottom), "{}", at(pair));
                        if let Some(link) = first_link_across(after, to[copy_root.index()]) {
                            assert_eq!(bottom, link, "{}", at(pair));
                        }
                    }
                }
                roots += 1;
            }
        }
    }
    assert!(roots > 0);
    assert!(met > 6, "{met}");
}

#[test]
fn an_occurrence_keeps_its_column_while_its_top_comes_down() {
    let mut store = TermStore::new();
    let steps = steps(&mut store, "(λx. x x) (λy. y)");
    let (before, after, provenance) = &steps[0];
    let colours = colours();
    let arrived = resting(&colours, before);
    let tween = Tween::new((before, after), provenance, &arrived, &colours);
    let timing = Timing::new(Motion::DEFAULT);
    // The second `x`, in column 5, from the row below `λx` to a unit above
    // the body's link, which the step leaves where it is.
    let mut tops = Vec::new();
    for within in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, timing.end] {
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        let progress = timing.progress(within);
        let lines: Vec<(f64, f64)> = inks
            .iter()
            .filter_map(|ink| match ink.segment() {
                Segment::Down { column: 5.5, top, bottom } => Some((top, bottom)),
                _ => None,
            })
            .collect();
        // It comes down to a unit above its foot only as the step ends.
        let top = lines
            .iter()
            .map(|&(top, _)| top)
            .find(|&top| (top - (1.0 + progress)).abs() < 1e-9)
            .unwrap_or_else(|| panic!("the occurrence at {within}: {lines:?}"));
        tops.push(top);
    }
    assert_eq!((tops[0], *tops.last().unwrap()), (1.0, 2.0));
    assert!(tops.windows(2).all(|pair| pair[0] <= pair[1]), "{tops:?}");
}

/// The top edge of the first line across of `tree` that the line down
/// `line` meets, from its top down, if it meets one.
fn first_link_across(tree: &Tree, line: Segment) -> Option<f64> {
    let Segment::Down { column, top, bottom } = line else {
        panic!("a variable's line runs down");
    };
    tree.strokes()
        .iter()
        .filter(|stroke| stroke.role == Role::ApplicationLink)
        .map(|stroke| stroke.rectangle)
        .filter(|link| link.left < column && column < link.right)
        .filter(|link| top <= link.top && link.bottom <= bottom)
        .map(|link| link.top)
        .reduce(f64::min)
}

#[test]
fn an_occurrence_is_red_down_to_the_line_across_it_meets_past_what_lengthens_it() {
    let mut store = TermStore::new();
    // `not true`: the variable `p` is a unit long on its own, the falsity
    // it is applied to three rows high, so that the application lengthens
    // its line by two rows before it meets that application's link.
    let steps = steps(&mut store, "(λp. p (λx y. y) (λx y. x)) (λx y. x)");
    let (before, after, provenance) = &steps[0];
    let (from, to) = (node_segments(before), node_segments(after));
    let pairs = pairs((before, &from), (after, &to), provenance);
    let occurrence = pairs.iter().find(|pair| pair.pairing == Pairing::Occurrence).unwrap();
    let own = before
        .strokes_of(occurrence.before)
        .iter()
        .find(|stroke| stroke.role == Role::VariableStem)
        .unwrap()
        .rectangle;
    let link = first_link_across(before, from[occurrence.before.index()]).unwrap();
    assert!(link > own.bottom, "the application lengthens the line: {link} {own:?}");
    assert_eq!(occurrence.from.ends().1.1, link);
    // In the colours of a step, it is lit in the variable's colour down to
    // there, and white below.
    let colours = colours();
    let red = colours.redex.unwrap();
    let tween = Tween::new((before, after), provenance, &resting(&colours, before), &colours);
    let timing = Timing::new(Motion::DEFAULT);
    let mut inks = Vec::new();
    tween.inks(timing.start, &timing, &mut inks);
    let column = occurrence.from.ends().0.0;
    let lit_down_to = inks
        .iter()
        .filter(|ink| ink.colour == red && ink.from.is_down())
        .filter(|ink| ink.from.ends().0.0 == column)
        .map(|ink| ink.from.ends().1.1)
        .reduce(f64::max);
    assert_eq!(lit_down_to, Some(link));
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
    // The redex's binder, and its link.
    assert_eq!(count(Pairing::Shrinks), 1);
    assert_eq!(count(Pairing::Link), 1);
    assert_eq!(count(Pairing::Occurrence), 0);
    assert!(pairs.iter().all(|pair| !matches!(pair.pairing, Pairing::Copied { .. })));
    let fading = pairs.iter().find(|pair| pair.pairing == Pairing::FadesOut).unwrap();
    assert_eq!(before.place(fading.before).shape, Shape::Var(0));
    assert_eq!(provenance.departures()[fading.before.index()], Departure::Argument);
    // The variable `a` the body is stays where it is drawn, but for its
    // foot, which the applications below it no longer lengthen.
    assert_eq!(count(Pairing::Same), after.places().len());
}

#[test]
fn copies_are_drawn_over_what_the_step_works_on_over_the_rest_furthest_last_in_each() {
    let mut store = TermStore::new();
    let steps = steps(&mut store, "λz. (λx. x (z x)) (λy. y)");
    let (before, after, provenance) = &steps[0];
    let colours = colours();
    let arrived = resting(&colours, before);
    let tween = Tween::new((before, after), provenance, &arrived, &colours);
    let timing = Timing::new(Motion::DEFAULT);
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
                        pair.from.mixed(pair.to, progress).travel(ink.segment()).1 < 1e-9
                    })
                    .unwrap()
            })
            .collect();
        // The rest, then what the step works on where it stands, then the
        // copies.
        let ranks: Vec<(u8, (f64, f64))> = drawn
            .iter()
            .map(|&at| {
                let pair = &pairs[at];
                let layer = match pair.pairing {
                    Pairing::Same => 0,
                    Pairing::Occurrence
                    | Pairing::Extension
                    | Pairing::Cap { .. }
                    | Pairing::Shrinks
                    | Pairing::Link
                    | Pairing::FadesOut => 1,
                    Pairing::Copied { .. } => 2,
                };
                (layer, pair.from.travel(pair.to))
            })
            .collect();
        assert!(ranks.windows(2).all(|pair| pair[0] <= pair[1]), "furthest last at {within}");
        let layers: Vec<u8> = ranks.iter().map(|&(layer, _)| layer).collect();
        assert!([0, 1, 2].iter().all(|layer| layers.contains(layer)), "{layers:?}");
        for (ink, &at) in inks.iter().zip(&drawn) {
            assert_eq!(ink.moving(), pairs[at].from != pairs[at].to);
        }
        if let Some(order) = order.replace(drawn.clone()) {
            assert_eq!(order, drawn, "the order holds at {within}");
        }
        // The copies of the argument are drawn last.
        let last = pairs[*drawn.last().unwrap()];
        assert_eq!(provenance.departures()[last.before.index()], Departure::Argument);
        // Both copies of `λy. y`, two lines each.
        assert_eq!(layers.iter().filter(|&&layer| layer == 2).count(), 4);
    }
}

#[test]
fn no_line_turns_or_tilts_in_a_step() {
    let mut store = TermStore::new();
    let texts = [
        "(λx. x x) (λy. y)",
        "λz. (λx. x (z x)) (λy. y)",
        "(λf x. f (f (f x))) (λy. y y)",
        "(λm n f x. m f (n f x)) (λf x. f (f x)) (λf x. f x)",
        "λa b. (λx y. x) a b",
    ];
    let kind = |shape: Shape| match shape {
        Shape::Var(_) => "down",
        Shape::Abs | Shape::App { .. } => "across",
    };
    for text in texts {
        for (index, (before, after, provenance)) in steps(&mut store, text).iter().enumerate() {
            for pair in pairs_of(before, after, provenance) {
                // A line runs down or across before the step, after it,
                // and so all the way, and is a line of the same kind of
                // node at both ends.
                assert_eq!(pair.from.is_down(), pair.to.is_down(), "{text} step {index}");
                let down = kind(before.place(pair.before).shape) == "down";
                assert_eq!(pair.from.is_down(), down, "{text} step {index}");
                if let Some(position) = pair.after {
                    assert_eq!(
                        kind(before.place(pair.before).shape),
                        kind(after.place(position).shape)
                    );
                }
            }
        }
    }
}

#[test]
#[should_panic(expected = "a line keeps its direction")]
fn a_line_down_cannot_become_one_across() {
    let down = Segment::Down { column: 1.5, top: 1.0, bottom: 3.0 };
    let _ = down.mixed(Segment::Across { row: 0.5, left: 0.0, right: 3.0 }, 0.5);
}

#[test]
fn a_line_laid_over_another_hides_it_where_they_cross() {
    let mapping = Mapping { left: 0.0, top: 0.0, across: 1.0, down: 1.0 };
    let (red, blue) = (Rgb::grey(1.0), Rgb::grey(0.0));
    let line = |segment, colour| Ink::resting(segment, colour, 1.0, false);
    let across = line(Segment::Across { row: 2.5, left: 0.0, right: 5.0 }, red);
    let down = line(Segment::Down { column: 2.5, top: 0.0, bottom: 5.0 }, blue);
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
fn an_emphasised_line_is_laid_over_the_rest_at_least_two_frame_pixels_thick() {
    // Ten picture pixels to a frame pixel: a line one picture pixel wide
    // covers a tenth of a pixel, halves of two here.
    let mapping = Mapping { left: 0.0, top: 0.0, across: 0.1, down: 0.1 };
    let (red, blue) = (Rgb::grey(1.0), Rgb::grey(0.0));
    let down = |emphasised| {
        Ink::resting(Segment::Down { column: 10.0, top: 0.0, bottom: 50.0 }, red, 1.0, emphasised)
    };
    // On its way down, a picture pixel from where it started.
    let across = Ink {
        to: Segment::Across { row: 35.0, left: 0.0, right: 50.0 },
        progress: 0.1,
        ..Ink::resting(Segment::Across { row: 25.0, left: 0.0, right: 50.0 }, blue, 1.0, false)
    };
    for (emphasised, cover) in [(false, 0.05), (true, 1.0)] {
        let mut accumulator = Accumulator::new(5, 5);
        paint(&[down(emphasised)], mapping, &mut accumulator);
        for column in [0, 1] {
            let (_, covered) = accumulator.pixel(column, 1);
            assert!((f64::from(covered) - cover).abs() < 1e-6, "{covered} for {emphasised}");
        }
        assert_eq!(accumulator.pixel(2, 1).1, 0.0);
    }
    // Given first, it is still laid over a line that moves.
    let mut accumulator = Accumulator::new(5, 5);
    paint(&[down(true), across], mapping, &mut accumulator);
    let (light, _) = accumulator.pixel(1, 2);
    let (under, _) = accumulator.pixel(3, 2);
    assert!(light[0] > under[0] + 0.5, "the emphasised line on top: {light:?} over {under:?}");
}

#[test]
fn the_lines_of_an_emphasised_colour_are_drawn_last_wherever_they_are_carried() {
    let mut store = TermStore::new();
    let steps = steps(&mut store, "λz. (λx. x (z x)) (λy. y)");
    let (before, after, provenance) = &steps[0];
    let argument = Rgb::of_hue(Hue::new(200.0).unwrap());
    // The argument, `λy. y`, carried in its own colour.
    let mut initial = vec![Rgb::grey(0.6); before.places().len()];
    let at = provenance.argument().index();
    initial[at..before.place(provenance.argument()).end.index()].fill(argument);
    // No colours of the substitution's own over the carried ones.
    let colours = StepColours {
        carried: Some(initial.clone()),
        emphasised: vec![argument],
        redex: None,
        argument: None,
        ..colours()
    };
    let tween = Tween::new((before, after), provenance, &initial, &colours);
    let timing = Timing::new(Motion::DEFAULT);
    for within in [0.0, 0.3, timing.end] {
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        let emphasised = inks.iter().filter(|ink| ink.emphasised).count();
        assert!(emphasised > 0);
        assert!(inks.iter().all(|ink| ink.emphasised == (ink.colour == argument)));
        assert!(inks[inks.len() - emphasised..].iter().all(|ink| ink.emphasised));
    }
}

#[test]
fn a_step_s_phases_are_parts_of_it_however_long_it_lasts() {
    let timing = Timing::new(Motion::DEFAULT);
    // Half the hold to light up before the morph and half to go back to
    // rest after it, and the step counts as the morph ends.
    assert_eq!((timing.start, timing.end), (0.125, 0.875));
    assert_eq!(timing.landing(), timing.end);
    assert_eq!(timing.progress(timing.start), 0.0);
    assert_eq!(timing.progress(timing.end), 1.0);
    // Smootherstep is half way half way through, and flat at both ends.
    assert_eq!(Motion::DEFAULT.easing, Easing::Smoother);
    assert!((timing.progress(0.5) - 0.5).abs() < 1e-12);
    let gentle = timing.start + (timing.end - timing.start) * 0.01;
    assert!(timing.progress(gentle) < 1e-5);
    // Lit from nothing to all and back to nothing.
    assert_eq!((timing.lit(0.0), timing.lit(timing.start), timing.lit(0.5)), (0.0, 1.0, 1.0));
    assert_eq!((timing.lit(timing.end), timing.lit(1.0)), (1.0, 0.0));
    assert!((timing.lit(timing.start / 2.0) - 0.5).abs() < 1e-6);
    // However long the step, the same parts of it: a quarter of a 3 s
    // step held is 0.75 s, a quarter of a 0.3 s one 0.075 s.
    for step in [3.0, 0.3] {
        let held = (timing.start + (1.0 - timing.end)) * step;
        assert!((held - step / 4.0).abs() < 1e-12, "{step}");
    }
    // With no hold the morph is the whole step and nothing lights up.
    let none = Timing::new(Motion { hold: 0.0, ..Motion::DEFAULT });
    assert_eq!((none.start, none.end, none.lit(0.5)), (0.0, 1.0, 0.0));
}

/// Whether every pixel of `accumulator` is empty or wholly covered in one
/// of `colours`: nothing mixed at an edge, a seam or a fringe.
fn in_colours_alone(accumulator: &Accumulator, colours: &[Rgb]) -> Result<(), String> {
    for row in 0..accumulator.height() {
        for column in 0..accumulator.width() {
            let (light, cover) = accumulator.pixel(column, row);
            if cover == 0.0 {
                continue;
            }
            let pure = (cover - 1.0).abs() < 1e-5
                && colours.iter().any(|colour| {
                    (light[0] - colour.red).abs() < 1e-5
                        && (light[1] - colour.green).abs() < 1e-5
                        && (light[2] - colour.blue).abs() < 1e-5
                });
            if !pure {
                return Err(format!("({column}, {row}): {light:?} at {cover}"));
            }
        }
    }
    Ok(())
}

/// Views of the picture a frame pixel or more to a picture pixel, at
/// scales and offsets that are not whole.
const NEAR: [Mapping; 4] = [
    Mapping { left: 0.0, top: 0.0, across: 1.0, down: 1.0 },
    Mapping { left: -0.3, top: 0.0, across: 2.5, down: 2.5 },
    Mapping { left: 0.37, top: -1.13, across: 3.7, down: 3.7 },
    Mapping { left: -2.0, top: -0.5, across: 7.25, down: 6.5 },
];

#[test]
fn a_step_at_rest_is_drawn_in_its_colours_alone_however_near_the_view() {
    let mut store = TermStore::new();
    let colours = colours();
    for text in ["(λx. x x) (λy. y)", "λz. (λx. x (z x)) (λy. y)", "(λf x. f (f x)) (λf x. f x)"]
    {
        let steps = steps(&mut store, text);
        let (before, after, provenance) = &steps[0];
        let arrived = resting(&colours, before);
        let tween = Tween::new((before, after), provenance, &arrived, &colours);
        let timing = Timing::new(Motion { hold: 0.0, ..Motion::DEFAULT });
        for within in [0.0, timing.end] {
            let mut inks = Vec::new();
            tween.inks(within, &timing, &mut inks);
            let used: Vec<Rgb> = inks.iter().map(|ink| ink.colour).collect();
            for mapping in NEAR {
                let mut accumulator = Accumulator::new(160, 120);
                paint(&inks, mapping, &mut accumulator);
                let drawn = in_colours_alone(&accumulator, &used);
                assert_eq!(drawn, Ok(()), "{text} at {within} through {mapping:?}");
            }
        }
    }
}

#[test]
fn lines_that_meet_leave_no_seam_even_on_their_way() {
    let colour = Rgb::grey(0.8);
    let on_the_way = |from: Segment, to: Segment| Ink {
        to,
        progress: 0.37,
        ..Ink::resting(from, colour, 1.0, false)
    };
    let down = |column, top, bottom| Segment::Down { column, top, bottom };
    let across = |row, left, right| Segment::Across { row, left, right };
    // A line down cut in two, and a line across with a line down hanging
    // from it, each moving a picture pixel and a bit.
    let pieces = [
        on_the_way(down(2.5, 1.0, 4.0), down(2.5, 2.0, 5.0)),
        on_the_way(down(2.5, 4.0, 7.0), down(2.5, 5.0, 8.0)),
        on_the_way(across(1.5, 4.0, 9.0), across(2.5, 4.0, 9.0)),
        on_the_way(down(4.5, 2.0, 6.0), down(4.5, 3.0, 7.0)),
    ];
    for mapping in NEAR {
        let mut accumulator = Accumulator::new(80, 80);
        paint(&pieces, mapping, &mut accumulator);
        // Every pixel the lines cover whole, inside where they meet, is
        // covered whole: down the middle of the first line, and along the
        // line across where the second hangs.
        let inside = |x: f64, y: f64| {
            let (column, row) =
                ((x - mapping.left) * mapping.across, (y - mapping.top) * mapping.down);
            accumulator.pixel(column as u32, row as u32).1
        };
        for y in [4.37, 5.37] {
            let cover = inside(2.5, y);
            assert!((cover - 1.0).abs() < 1e-5, "{cover} at {y} through {mapping:?}");
        }
        for (x, y) in [(4.5, 2.87), (4.5, 3.37)] {
            let cover = inside(x, y);
            assert!((cover - 1.0).abs() < 1e-5, "{cover} at ({x}, {y}) through {mapping:?}");
        }
    }
}

#[test]
fn a_line_laid_exactly_over_another_leaves_no_fringe_of_it() {
    let (under, over) = (Rgb::grey(1.0), Rgb::grey(0.0));
    let from = Segment::Down { column: 3.5, top: 1.0, bottom: 6.0 };
    let to = Segment::Down { column: 5.5, top: 2.0, bottom: 4.0 };
    for progress in [0.0, 0.29, 0.5, 1.0] {
        let line = |colour| Ink { to, progress, ..Ink::resting(from, colour, 1.0, false) };
        for mapping in NEAR {
            let mut accumulator = Accumulator::new(80, 80);
            paint(&[line(under), line(over)], mapping, &mut accumulator);
            for row in 0..80 {
                for column in 0..80 {
                    let (light, _) = accumulator.pixel(column, row);
                    assert!(light[0].abs() < 1e-6, "({column}, {row}) at {progress}: {light:?}");
                }
            }
        }
    }
}

#[test]
fn lines_that_fade_together_are_one_shape_where_one_lies_on_another() {
    let mapping = Mapping { left: 0.0, top: 0.0, across: 1.0, down: 1.0 };
    let (link, stub, under) = (Rgb::grey(1.0), Rgb::grey(0.5), Rgb::grey(0.25));
    // A link across and a stub hanging from its right end, both half
    // faded, over a line that stays whole.
    let fading = |segment, colour| Ink::resting(segment, colour, 0.5, false);
    let inks = [
        Ink::resting(Segment::Down { column: 4.5, top: 0.0, bottom: 8.0 }, under, 1.0, false),
        fading(Segment::Across { row: 5.5, left: 0.0, right: 5.0 }, link),
        fading(Segment::Down { column: 4.5, top: 2.0, bottom: 6.0 }, stub),
    ];
    let mut accumulator = Accumulator::new(8, 8);
    paint(&inks, mapping, &mut accumulator);
    let half_over = |colour: Rgb| [0.5 * colour.red + 0.5 * under.red, 0.0, 0.0];
    // Where they overlap, only the stub shows over the line under both,
    // faded once.
    let (light, cover) = accumulator.pixel(4, 5);
    assert!((light[0] - half_over(stub)[0]).abs() < 1e-6 && (cover - 1.0).abs() < 1e-6);
    // Elsewhere each is half over what is under it.
    let (light, cover) = accumulator.pixel(4, 3);
    assert!((light[0] - half_over(stub)[0]).abs() < 1e-6 && (cover - 1.0).abs() < 1e-6);
    let (light, cover) = accumulator.pixel(2, 5);
    assert!((light[0] - 0.5 * link.red).abs() < 1e-6 && (cover - 0.5).abs() < 1e-6);
    // Lines that fade apart are laid one over the other.
    let mut inks = inks;
    inks[2].opacity = 0.25;
    let mut accumulator = Accumulator::new(8, 8);
    paint(&inks[1..], mapping, &mut accumulator);
    let (light, cover) = accumulator.pixel(4, 5);
    let expected = 0.25 * stub.red + 0.75 * 0.5 * link.red;
    assert!((light[0] - expected).abs() < 1e-6 && (cover - 0.625).abs() < 1e-6);
}

#[test]
fn a_step_lights_its_substitution_over_carried_colours_and_settles_back_into_them() {
    let mut store = TermStore::new();
    let steps = steps(&mut store, "λz. (λx. x (z x)) (λy. y)");
    let (before, after, provenance) = &steps[0];
    let (part, rest) = (Rgb::of_hue(Hue::new(200.0).unwrap()), Rgb::grey(0.6));
    // The argument, `λy. y`, carried in the colour of its part.
    let mut initial = vec![rest; before.places().len()];
    let at = provenance.argument().index();
    initial[at..before.place(provenance.argument()).end.index()].fill(part);
    let colours =
        StepColours { carried: Some(initial.clone()), copies: CopyTint::Mix, ..colours() };
    let (variable, argument) = (colours.redex.unwrap(), colours.argument.unwrap());
    let landing = colours.arrival(Arrival::Copy { copy: 0 });
    let tween = Tween::new((before, after), provenance, &initial, &colours);
    let timing = Timing::new(Motion::DEFAULT);
    let worn = |within: f64| {
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        inks.iter().map(|ink| ink.colour).collect::<Vec<Rgb>>()
    };
    let count =
        |colours: &[Rgb], colour: Rgb| colours.iter().filter(|&&worn| worn == colour).count();
    // At rest as the step starts, in the colours the lines carry.
    let resting = worn(0.0);
    assert!(count(&resting, part) > 0);
    assert!(resting.iter().all(|colour| [part, rest].contains(colour)), "{resting:?}");
    // Lit as the morph starts: the argument blue, its places red, the rest
    // in the colours it carries.
    let start = worn(timing.start);
    assert!(count(&start, argument) > 0 && count(&start, variable) > 0);
    assert_eq!(count(&start, part), 0);
    assert!(start.iter().all(|colour| [argument, variable, rest].contains(colour)));
    // Landed, the two copies of `λy. y` and the places they fill are
    // purple, and nothing is lit.
    let landed = worn(timing.end);
    assert!(count(&landed, landing) >= 4, "{landed:?}");
    assert_eq!(count(&landed, argument) + count(&landed, variable), 0);
    // At its end, they are back at rest in the colour of the part they
    // carry.
    let settled = worn(1.0);
    assert!(count(&settled, part) >= 4);
    assert!(settled.iter().all(|colour| [part, rest].contains(colour)), "{settled:?}");
}

#[test]
fn a_step_colours_its_link_its_binder_and_its_occurrences_apart() {
    let mut store = TermStore::new();
    let steps = steps(&mut store, "(λx. x x) (λy. y)");
    let (before, after, provenance) = &steps[0];
    let hue = |degrees| Rgb::of_hue(Hue::new(degrees).unwrap());
    let (red, yellow, green, blue) = (hue(0.0), hue(60.0), hue(120.0), hue(220.0));
    let lit = StepColours {
        redex: Some(red),
        binder: Some(yellow),
        link: Some(green),
        argument: Some(blue),
        contractum: None,
        ..colours()
    };
    let tween = Tween::new((before, after), provenance, &resting(&lit, before), &lit);
    let timing = Timing::new(Motion::DEFAULT);
    let mut inks = Vec::new();
    tween.inks(timing.start, &timing, &mut inks);
    let colour_of = |inks: &[Ink], wanted: &dyn Fn(Segment) -> bool| -> Vec<Rgb> {
        inks.iter().filter(|ink| wanted(ink.segment())).map(|ink| ink.colour).collect()
    };
    let link = |segment| matches!(segment, Segment::Across { row, .. } if row == 4.5);
    assert_eq!(colour_of(&inks, &link), [green]);
    // The binder's line at the top is yellow; the argument's, at the top
    // too, is blue.
    let tops = |segment| matches!(segment, Segment::Across { row, .. } if row == 0.5);
    let tops = colour_of(&inks, &tops);
    assert_eq!(tops.iter().filter(|&&colour| colour == yellow).count(), 2, "{tops:?}");
    assert!(tops.contains(&blue) && tops.len() == 3, "{tops:?}");
    // The occurrences are red, each down to a unit above the body's link,
    // and only they are: the first's line goes on, past the redex's link,
    // plain.
    let occurrences = |segment| {
        matches!(segment, Segment::Down { column, top, .. }
            if (column == 1.5 || column == 5.5) && top == 1.0)
    };
    assert_eq!(colour_of(&inks, &occurrences), [red, red]);
    let own = |segment| segment == Segment::Down { column: 1.5, top: 1.0, bottom: 2.0 };
    assert_eq!(colour_of(&inks, &own), [red]);
    let below = |segment| segment == Segment::Down { column: 1.5, top: 2.0, bottom: 7.0 };
    assert_eq!(colour_of(&inks, &below), [lit.plain]);
    assert_eq!(inks.iter().filter(|ink| ink.colour == red).count(), 2);
    // Without colours of their own, the binder is the redex's and the
    // link is plain.
    let plain = StepColours { redex: Some(red), ..colours() };
    let link_position = provenance.redex();
    assert_eq!(plain.of(provenance, link_position), plain.plain);
    assert_eq!(plain.of(provenance, Position(link_position.0 + 1)), red);
    let tween = Tween::new((before, after), provenance, &resting(&plain, before), &plain);
    inks.clear();
    tween.inks(timing.start, &timing, &mut inks);
    assert_eq!(colour_of(&inks, &link), [plain.plain]);
}

#[test]
fn an_outline_frames_the_lines_that_change_and_draws_the_middle_of_those_that_stretch() {
    // In a step, the copies, the occurrences and the binder change, and
    // lines that only move as they are do not.
    let mut store = TermStore::new();
    let colours = colours();
    let tweens = tweens(&mut store, "λz. (λx. x x) (λy. z y)", &colours);
    let timing = Timing::new(Motion::DEFAULT);
    let mut inks = Vec::new();
    tweens[0].inks(0.5, &timing, &mut inks);
    assert!(inks.iter().any(|ink| ink.changing) && inks.iter().any(|ink| !ink.changing));
    assert!(inks.iter().filter(|ink| !ink.changing).all(|ink| ink.colour == colours.plain));
    assert!(
        inks.iter()
            .filter(|ink| ink.from.length() != ink.to.length() || ink.colour != colours.plain)
            .all(|ink| ink.changing)
    );
    // A line that stretches is framed with its middle along it, one that
    // only turns colour is framed alone, and one that stays is not.
    let (plain, red) = (colours.plain, Rgb::of_hue(Hue::new(0.0).unwrap()));
    let down = |top, bottom| Segment::Down { column: 2.5, top, bottom };
    let stretching = Ink {
        to: down(1.0, 7.0),
        progress: 0.5,
        changing: true,
        ..Ink::resting(down(1.0, 3.0), plain, 1.0, false)
    };
    let turning = Ink {
        changing: true,
        ..Ink::resting(Segment::Across { row: 8.5, left: 1.0, right: 6.0 }, red, 1.0, false)
    };
    let staying =
        Ink::resting(Segment::Down { column: 8.5, top: 1.0, bottom: 6.0 }, plain, 1.0, false);
    let mapping = Mapping { left: 0.0, top: 0.0, across: 9.0, down: 10.0 };
    let mut accumulator = Accumulator::new(100, 100);
    outline(&[stretching, turning, staying], Motion::OUTLINE, mapping, &mut accumulator);
    let green = |column, row| {
        let (light, cover) = accumulator.pixel(column, row);
        (cover - 1.0).abs() < 1e-6 && (light[1] - 1.0).abs() < 1e-6 && light[0].abs() < 1e-6
    };
    let empty = |column, row| accumulator.pixel(column, row).1.abs() < 1e-6;
    // From columns 18 to 27 and rows 10 to 50, its middle in column 22.
    for (column, row) in [(18, 10), (26, 10), (18, 49), (26, 49), (18, 30), (26, 30), (22, 30)] {
        assert!(green(column, row), "({column}, {row})");
    }
    for (column, row) in [(20, 30), (24, 30), (17, 30), (27, 30), (22, 50)] {
        assert!(empty(column, row), "({column}, {row})");
    }
    // From columns 9 to 54 and rows 80 to 90, no middle.
    for (column, row) in [(9, 80), (53, 89), (30, 80), (30, 89), (9, 85), (53, 85)] {
        assert!(green(column, row), "({column}, {row})");
    }
    assert!(empty(30, 84) && empty(30, 85));
    for row in 0..100 {
        assert!((70..85).all(|column| empty(column, row)), "{row}");
    }
}

#[test]
fn a_redex_s_link_lights_up_in_its_colour_and_turns_back_to_rest_as_it_fades_beside_its_line() {
    let mut store = TermStore::new();
    let term = parse("(λx. x x) (λy. y)", &mut store).unwrap();
    let step = step(&mut store, term);
    let (before, after) = (tree(&store, term), tree(&store, step.term));
    let provenance = Provenance::new(&before, &after, step.redex, step.contractum).unwrap();
    let yellow = Rgb::of_hue(Hue::new(55.0).unwrap());
    let colours = StepColours { link: Some(yellow), contractum: None, ..colours() };
    let arrived = resting(&colours, &before);
    let tween = Tween::new((&before, &after), &provenance, &arrived, &colours);
    let timing = Timing::new(Motion::DEFAULT);
    // The link starts on the row 4.5, from the right edge of the line it
    // hangs on, the first occurrence's, in column 1.5, whose right edge
    // is 2.0.
    let link = |within: f64| {
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        let drawn = Segment::Across { row: 4.5, left: 2.0, right: 10.0 };
        inks.into_iter().find(|ink| ink.from == drawn)
    };
    let colour = |within: f64| link(within).map(|ink| ink.colour);
    // Plain at rest as the step starts, lit in its colour as the morph
    // starts, part of the way back as it goes, and drawn no more once it
    // has gone.
    assert_eq!(colour(0.0), Some(colours.plain));
    assert_eq!(colour(timing.start), Some(yellow));
    let middle = (timing.start + timing.end) / 2.0;
    let turned = timing.progress(middle) as f32;
    let between = colour(middle).unwrap();
    assert_eq!(between, yellow.blended(colours.plain, turned));
    assert!(link(timing.end).is_none());
    // Its colour goes to the plain one as it goes: nearly there just before
    // the end.
    let late = timing.start + (timing.end - timing.start) * 0.999;
    let nearly = colour(late).unwrap();
    let distance = |one: Rgb, other: Rgb| {
        (one.red - other.red).abs()
            + (one.green - other.green).abs()
            + (one.blue - other.blue).abs()
    };
    assert!(distance(nearly, colours.plain) < 0.01, "{nearly:?}");
    // Never over the line it hangs on: its left end at that line's right
    // edge on every frame, the line staying in its column.
    for sample in 0..=40 {
        let within = f64::from(sample) / 40.0;
        if let Some(ink) = link(within) {
            let ((left, _), _) = ink.segment().ends();
            assert!((left - 2.0).abs() < 1e-9, "{left} at {within}");
        }
    }
}

/// A step: the trees before and after it and its provenance.
type TreeStep = (Tree, Tree, Provenance);

/// Every step of the normal-order reduction of each card of the stories'
/// film whose states are small enough to move, with the card's name and
/// motion: the trees before and after it and its provenance.
fn card_steps() -> Vec<(String, Motion, Vec<TreeStep>)> {
    use crate::storyboard::{SourceSpec, StepStyle};
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("storyboards/stories.film");
    let storyboard = crate::storyboard::read(&std::fs::read_to_string(path).unwrap()).unwrap();
    let lambda_library::StandardLibrary { mut library, components } =
        lambda_library::StandardLibrary::new();
    let mut cards = Vec::new();
    for layer in storyboard.layers.iter().filter(|layer| layer.card.is_some()) {
        let SourceSpec::Exhibit { name, .. } = &layer.source else { continue };
        let StepStyle::Move(motion) = layer.style else { continue };
        let exhibit = crate::source::exhibit::exhibit(name).unwrap();
        let mut term = exhibit.build(&components, &mut library);
        let mut store = library.store().clone();
        let mut stepper = Stepper::new(Strategy::NormalOrder);
        let mut layouter = Layouter::new(Style::Standard);
        let limit = TreeLimit::positions(1 << 12);
        let mut steps = Vec::new();
        while let Some(step) = stepper.step(&mut store, term).unwrap() {
            let trees = (
                Tree::new(&mut layouter, &store, term, limit),
                Tree::new(&mut layouter, &store, step.term, limit),
            );
            if let (Ok(before), Ok(after)) = trees {
                let provenance =
                    Provenance::new(&before, &after, step.redex, step.contractum).unwrap();
                steps.push((before, after, provenance));
            }
            term = step.term;
        }
        cards.push((layer.name.clone(), motion, steps));
    }
    cards
}

/// The time within a step at which its morph has gone `progress` of the
/// way.
fn within_at(timing: &Timing, progress: f64) -> f64 {
    let (mut low, mut high) = (timing.start, timing.end);
    if progress <= 0.0 {
        return low;
    }
    for _ in 0..60 {
        let middle = (low + high) / 2.0;
        if timing.progress(middle) < progress { low = middle } else { high = middle }
    }
    high
}

/// The parts of the way through a morph a step is checked at.
const PROGRESSES: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

/// Whether the argument of the step `provenance` describes is a bare
/// variable, with no line across.
fn bare(before: &Tree, provenance: &Provenance) -> bool {
    matches!(before.place(provenance.argument()).shape, Shape::Var(_))
}

/// What the motion of f956ba8, which the user approved, drew for every
/// step of each card at every part of [`PROGRESSES`], but for the redex's
/// link, which the user's draft 8 notes changed: the card, the steps, and
/// an FNV-1a digest of every other ink of every frame, and of the light
/// and cover of every pixel those inks paint on every frame of a picture
/// of a few thousand pixels, one picture pixel to one pixel. The display
/// card's, by the same motion, since its exhibit became the drawing of an
/// X of five pixels on an interleaved display three by three; and the
/// binary and linear algebra cards', by it too, since the user's notes on
/// preview 4 made them 4104 − 2056 and [[2, 2], [1, 3]] × [1, 2]. In the
/// order the cards are shown.
const PAINTED_AS_APPROVED: [(&str, usize, u64); 8] = [
    ("cards/not", 3, 0x7624_a14b_d679_16e8),
    ("cards/church-add", 6, 0xd67a_11e8_0f68_1b74),
    ("cards/cache", 156, 0xe50c_ca53_f80e_52e1),
    ("cards/display", 121, 0x9e00_66c3_fb74_33ff),
    ("cards/binary-add", 465, 0x7dd4_c3fc_7082_c3bd),
    ("cards/float-add", 8, 0xabf3_8281_8f1f_2765),
    ("cards/matrix", 2, 0x30bc_a140_fef3_2c96),
    ("cards/softmax", 0, 0xcbf2_9ce4_8422_2325),
];

#[test]
fn every_card_step_is_painted_as_approved_but_for_its_link() {
    let colours = colours();
    let mut found = Vec::new();
    for (name, motion, steps) in card_steps() {
        let timing = Timing::new(motion);
        let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
        let mut digested = |bytes: &[u8]| {
            for &byte in bytes {
                digest = (digest ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        };
        for (before, after, provenance) in &steps {
            let tween =
                Tween::new((before, after), provenance, &resting(&colours, before), &colours);
            let link = beside_its_line(before, provenance);
            let whole = PictureBox::union(before.whole(), after.whole());
            for progress in PROGRESSES {
                let within = within_at(&timing, progress);
                let mut inks = Vec::new();
                tween.inks(within, &timing, &mut inks);
                inks.retain(|ink| ink.from != link);
                digested(format!("{inks:?}").as_bytes());
                if whole.right * whole.bottom < 40_000.0 {
                    for value in painted_inks(&inks, whole).into_iter().flatten() {
                        digested(&value.to_le_bytes());
                    }
                }
            }
        }
        found.push((name, steps.len(), digest));
    }
    let expected: Vec<(String, usize, u64)> = PAINTED_AS_APPROVED
        .iter()
        .map(|&(name, counted, digest)| (name.to_owned(), counted, digest))
        .collect();
    assert_eq!(found, expected);
}

#[test]
fn copies_of_a_bare_variable_keep_the_lengths_of_their_occurrences_as_they_move() {
    let mut checked = 0;
    for (name, motion, steps) in card_steps() {
        let timing = Timing::new(motion);
        for (index, (before, after, provenance)) in steps.iter().enumerate() {
            if !bare(before, provenance) || provenance.copies() < 2 {
                continue;
            }
            let pairs = pairs_of(before, after, provenance);
            let root = leftmost_variable(before, provenance.argument());
            // Each copy's line, and the red of the occurrence it replaces,
            // as the occurrences stand: the further right, the shorter.
            let mut copies: Vec<(Pair, Pair)> = pairs
                .iter()
                .filter(|pair| pair.before == root)
                .map(|pair| {
                    let red = pairs
                        .iter()
                        .find(|other| {
                            other.pairing == Pairing::Occurrence && other.after == pair.after
                        })
                        .unwrap();
                    (*pair, *red)
                })
                .collect();
            copies.sort_by(|one, other| one.0.to.ends().0.0.total_cmp(&other.0.to.ends().0.0));
            let named = format!("{name} step {index}");
            for progress in PROGRESSES {
                let eased = timing.progress(within_at(&timing, progress));
                let lengths: Vec<f64> = copies
                    .iter()
                    .map(|(copy, _)| copy.from.mixed(copy.to, eased).length())
                    .collect();
                let reds: Vec<f64> = copies.iter().map(|(_, red)| red.from.length()).collect();
                if progress == 0.0 {
                    // Every copy starts on the argument alike.
                    assert!(lengths.windows(2).all(|two| two[0] == two[1]), "{named}: {lengths:?}");
                    continue;
                }
                // The lengths of the copies go the way those of the
                // occurrences do, from right to left.
                for (two, red) in lengths.windows(2).zip(reds.windows(2)) {
                    if red[0] != red[1] {
                        let (copy_order, red_order) =
                            (two[0].total_cmp(&two[1]), red[0].total_cmp(&red[1]));
                        assert_eq!(
                            copy_order, red_order,
                            "{named} at {progress}: {lengths:?} {reds:?}"
                        );
                    }
                }
            }
            // The red of each occurrence shrinks to nothing at the foot of
            // its copy, under it.
            for (copy, red) in &copies {
                assert_eq!(red.to.length(), 0.0, "{named}");
                assert_eq!(red.to.ends().0, copy.to.ends().1, "{named}");
            }
            checked += 1;
        }
    }
    assert!(checked > 0);
}

#[test]
fn the_copies_of_three_plus_five_s_fifth_step_grow_longer_from_right_to_left() {
    let cards = card_steps();
    let (_, motion, steps) = cards.iter().find(|(name, ..)| name == "cards/church-add").unwrap();
    let timing = Timing::new(*motion);
    let (before, after, provenance) = &steps[4];
    assert!(bare(before, provenance));
    assert_eq!(provenance.copies(), 5);
    let pairs = pairs_of(before, after, provenance);
    let root = leftmost_variable(before, provenance.argument());
    let mut copies: Vec<&Pair> = pairs.iter().filter(|pair| pair.before == root).collect();
    copies.sort_by(|one, other| one.to.ends().0.0.total_cmp(&other.to.ends().0.0));
    for progress in &PROGRESSES[1..] {
        let eased = timing.progress(within_at(&timing, *progress));
        let lengths: Vec<f64> =
            copies.iter().map(|copy| copy.from.mixed(copy.to, eased).length()).collect();
        assert!(lengths.windows(2).all(|two| two[0] > two[1]), "at {progress}: {lengths:?}");
    }
}
