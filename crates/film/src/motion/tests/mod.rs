//! The tests of a step's motion, by what they check; the trees, steps and
//! pictures they share are made here.

mod cards;
mod link;
mod paint;
mod segments;
mod tree;
mod tween;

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

/// A step: the trees before and after it and its provenance.
type TreeStep = (Tree, Tree, Provenance);

/// Every step of the normal-order reduction of each card of the stories'
/// film whose states are small enough to move, with the card's name and
/// motion: the trees before and after it and its provenance.
fn card_steps() -> Vec<(String, Motion, Vec<TreeStep>)> {
    use crate::storyboard::{SourceSpec, StepStyle};
    let storyboard = crate::storyboard::stories();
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
