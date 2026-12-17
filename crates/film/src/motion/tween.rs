//! A beta-step as a motion of the lines of its diagram.

use std::collections::HashMap;

use super::colours::StepColours;
use super::pairs::{Pair, Pairing, pairs};
use super::provenance::{Departure, Provenance};
use super::segments::{Segment, node_segments};
use super::timing::Timing;
use super::tree::{Position, Tree};
use crate::colour::Rgb;
use crate::picture::PictureBox;

/// A line drawn at one moment: where, in what colour, how opaque.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Ink {
    /// The middle of the line where it rests before the step, one picture
    /// pixel thick.
    pub from: Segment,
    /// Where it rests after the step, in the same direction.
    pub to: Segment,
    /// How far it has gone from the one to the other, from 0 to 1.
    pub progress: f64,
    /// Its colour.
    pub colour: Rgb,
    /// How opaque it is, from 0 to 1.
    pub opacity: f32,
    /// Whether it is laid over every other line, at least
    /// [`EMPHASISED_THICKNESS`](super::EMPHASISED_THICKNESS) pixels
    /// of the frame thick.
    pub emphasised: bool,
    /// Whether it does more in its step than move as it is: changes its
    /// length, its colour or its opacity, or comes or goes.
    pub changing: bool,
}

impl Ink {
    /// A line that stays where it is.
    #[must_use]
    pub const fn resting(segment: Segment, colour: Rgb, opacity: f32, emphasised: bool) -> Self {
        Self {
            from: segment,
            to: segment,
            progress: 0.0,
            colour,
            opacity,
            emphasised,
            changing: false,
        }
    }

    /// Where the line is.
    #[must_use]
    pub fn segment(&self) -> Segment {
        self.from.mixed(self.to, self.progress)
    }

    /// Whether it moves in the step, and so is laid over every line that
    /// stays put.
    #[must_use]
    pub fn moving(&self) -> bool {
        self.from != self.to
    }
}

/// The part of the step a line belongs to, for a camera that follows one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Part {
    /// The context.
    Context,
    /// The application or the abstraction of the redex, or an occurrence
    /// of its variable.
    Redex,
    /// The body.
    Body,
    /// The argument or a copy of it.
    Argument,
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct Moving {
    from: Segment,
    to: Segment,
    pairing: Pairing,
    part: Part,
    /// Where it is drawn among the lines in the step.
    order: Order,
    /// Whether it is emphasised in the colour it starts in, and in the
    /// colour it lands in.
    emphasis: (bool, bool),
    /// Its colour at rest as the step starts.
    was: Rgb,
    /// Its colour in the step, which it lights up to before the morph.
    lit: Rgb,
    /// Its colour in the step as the morph ends.
    becomes: Rgb,
    /// Its colour at rest as the step ends, which it goes back to after
    /// the morph.
    rests: Rgb,
}

impl Moving {
    /// Whether it does more in the step than move as it is: changes its
    /// length, its colour or its opacity, or comes or goes.
    fn changing(&self) -> bool {
        let comes_or_goes = match self.pairing {
            Pairing::Copied { copy } => copy > 0,
            Pairing::Cap { .. } | Pairing::Shrinks | Pairing::Link | Pairing::FadesOut => true,
            Pairing::Same | Pairing::Occurrence | Pairing::Extension => false,
        };
        let colours = [self.lit, self.becomes, self.rests];
        comes_or_goes
            || self.from.length() != self.to.length()
            || colours.iter().any(|&colour| colour != self.was)
    }
}

/// One beta-step, or one state held still, as lines that move.
///
/// The step is one morph: every line moves from where the diagram before
/// draws it to where the diagram after draws it, all at once, keeping its
/// direction, so that it moves and lengthens or shortens along itself as
/// it goes ([`pairs`] says what becomes what). The copies of the argument
/// all start on the argument, where one is drawn until they part; the
/// redex's line goes with its occurrences as Ts in their colours, its link
/// fades as it goes with the first copy and the line its function hangs
/// from, turning back to its colour at rest, and an argument nothing is
/// made of slides right as it fades, the link with it, every one of them
/// as far as the morph has gone, so that all of them end together. Its
/// colours come and go in phases: at rest as the step starts, the step's
/// parts light up while nothing moves; they keep their colours as the
/// lines move, turning as they land, the copies into theirs; and with
/// nothing moving they go back to rest, which is where the step ends
/// ([`Timing`]). The lines are drawn in three layers:
/// the rest of the term at the bottom, then what the step works on where
/// it stands (the occurrences, the redex's line and link, an argument that
/// fades), and the copies of the argument on top; within each, in the
/// order of how far they go, those that stay put first. The order is the
/// step's from its start to its end, and changes for the next step only
/// where both are at rest.
#[derive(Clone, Debug)]
pub struct Tween {
    strokes: Vec<Moving>,
    bounds: PictureBox,
    /// The diagram before the step and the diagram after it.
    ends: (PictureBox, PictureBox),
}

/// Which of three layers of a step a line is drawn in, the lowest first.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Layer {
    /// What the step leaves be: the context and the body.
    Rest,
    /// What the step works on where it stands: the occurrences the copies
    /// go to, the pieces of the redex's line and its link as they shrink,
    /// an argument that fades.
    Worked,
    /// What the step substitutes: the copies of the argument, on their
    /// way.
    Substituted,
}

impl Layer {
    const fn of(pairing: Pairing) -> Self {
        match pairing {
            Pairing::Same => Self::Rest,
            Pairing::Occurrence
            | Pairing::Extension
            | Pairing::Cap { .. }
            | Pairing::Shrinks
            | Pairing::Link
            | Pairing::FadesOut => Self::Worked,
            Pairing::Copied { .. } => Self::Substituted,
        }
    }
}

/// Where a line is drawn among the others in a step: what is emphasised
/// over everything, then by its [`Layer`], then by how far it goes, the
/// furthest last, and then by the position it comes from and its copy.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Order {
    emphasised: bool,
    layer: Layer,
    travel: (f64, f64),
    from: (Position, u32),
}

impl Order {
    /// The order of the line of `pair`, `emphasised` or not.
    fn of(pair: &Pair, emphasised: bool) -> Self {
        let copy = match pair.pairing {
            Pairing::Copied { copy } | Pairing::Cap { copy } => copy,
            Pairing::Same
            | Pairing::Occurrence
            | Pairing::Extension
            | Pairing::Shrinks
            | Pairing::Link
            | Pairing::FadesOut => 0,
        };
        Self {
            emphasised,
            layer: Layer::of(pair.pairing),
            travel: pair.from.travel(pair.to),
            from: (pair.before, copy),
        }
    }

    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.emphasised
            .cmp(&other.emphasised)
            .then(self.layer.cmp(&other.layer))
            .then(self.travel.0.total_cmp(&other.travel.0))
            .then(self.travel.1.total_cmp(&other.travel.1))
            .then(self.from.cmp(&other.from))
    }
}

impl Tween {
    /// The step from `before` to `after` that `provenance` describes, its
    /// positions at rest in the colours `arrived` as it starts.
    ///
    /// # Panics
    ///
    /// Panics if `provenance` or `arrived` belong to other trees.
    #[must_use]
    pub fn new(
        (before, after): (&Tree, &Tree),
        provenance: &Provenance,
        arrived: &[Rgb],
        colours: &StepColours,
    ) -> Self {
        assert_eq!(arrived.len(), before.places().len(), "a colour for every position");
        let marked_before = colours.marked(before);
        let marked_after = colours.marked(after);
        let departures = provenance.departures();
        let origins = provenance.origins();
        // The colour of the substitution a position has a part in, if the
        // step's colours name one.
        let substituted = |position: Position| {
            colours.substituted(provenance, position, departures[position.index()])
        };
        let (from, to) = (node_segments(before), node_segments(after));
        let carried = colours.carried.is_some();
        let emphasised = |colour: Rgb| colours.emphasised.contains(&colour);
        let pairs = pairs((before, &from), (after, &to), provenance);
        // The line each copy lands on, which the piece of the binder over
        // its occurrence turns with.
        let landings: HashMap<u32, Position> = pairs
            .iter()
            .filter(|pair| pair.pairing == Pairing::Occurrence)
            .filter_map(|pair| match departures[pair.before.index()] {
                Departure::Occurrence { copy } => Some((copy, pair.after?)),
                Departure::Context | Departure::Body | Departure::Argument | Departure::Redex => {
                    None
                }
            })
            .collect();
        let mut strokes: Vec<Moving> = pairs
            .iter()
            .map(|&pair| {
                let part = match (pair.pairing, departures[pair.before.index()]) {
                    (Pairing::Copied { .. }, _) => Part::Argument,
                    (_, Departure::Context) => Part::Context,
                    (_, Departure::Body) => Part::Body,
                    (_, Departure::Argument) => Part::Argument,
                    (_, Departure::Redex | Departure::Occurrence { .. }) => Part::Redex,
                };
                // Where it is still there after the step, and whether it is
                // the variable's place, which the copies land in; a piece
                // of the binder turns as its occurrence does.
                let landing = match (pair.pairing, pair.after) {
                    (Pairing::Cap { copy }, _) => landings.get(&copy).map(|&after| (after, true)),
                    (
                        Pairing::Same
                        | Pairing::Copied { .. }
                        | Pairing::Occurrence
                        | Pairing::Extension,
                        Some(after),
                    ) => Some((
                        after,
                        matches!(pair.pairing, Pairing::Copied { .. } | Pairing::Occurrence),
                    )),
                    _ => None,
                };
                let lengthening = pair.pairing == Pairing::Extension;
                // The redex's link turns back to the colour it rests in as
                // it fades.
                let link = pair.pairing == Pairing::Link;
                let (was, lit, becomes, rests) = if carried {
                    // Each line rests in the colour of where it comes from,
                    // and an occurrence ends in the colour of the line of
                    // its copy it becomes part of. While the step lasts,
                    // the substitution's own colours, if it has them, are
                    // over the carried ones: the argument, the places it
                    // goes to, and the copies as they land.
                    let was = arrived[pair.before.index()];
                    let kept = |after: Position| arrived[origins[after.index()].position.index()];
                    let lit =
                        if lengthening { was } else { substituted(pair.before).unwrap_or(was) };
                    match landing {
                        Some((after, true)) if colours.argument.is_some() => {
                            (was, lit, colours.arrival(origins[after.index()].arrival), kept(after))
                        }
                        Some((after, _)) => (was, lit, kept(after), kept(after)),
                        None if link => (was, lit, was, was),
                        None => (was, lit, lit, was),
                    }
                } else {
                    let index = pair.before.index();
                    let was = marked_before[index].unwrap_or(arrived[index]);
                    let lit = if lengthening {
                        was
                    } else {
                        marked_before[index].unwrap_or_else(|| colours.of(provenance, pair.before))
                    };
                    match landing {
                        Some((after, _)) => {
                            let rests = marked_after[after.index()].unwrap_or(colours.plain);
                            let becomes = if lengthening {
                                rests
                            } else {
                                marked_after[after.index()].unwrap_or_else(|| {
                                    colours.arrival(origins[after.index()].arrival)
                                })
                            };
                            (was, lit, becomes, rests)
                        }
                        // What goes keeps the colour of what it is in the
                        // step, and fades, but for the link.
                        None if link => (was, lit, was, was),
                        None => (was, lit, lit, was),
                    }
                };
                let emphasis =
                    (emphasised(was) || emphasised(lit), emphasised(becomes) || emphasised(rests));
                Moving {
                    from: pair.from,
                    to: pair.to,
                    pairing: pair.pairing,
                    part,
                    order: Order::of(&pair, emphasis.0 || emphasis.1),
                    emphasis,
                    was,
                    lit,
                    becomes,
                    rests,
                }
            })
            .collect();
        strokes.sort_by(|first, second| first.order.cmp(&second.order));
        Self {
            strokes,
            bounds: before.whole().union(after.whole()),
            ends: (before.whole(), after.whole()),
        }
    }

    /// The state of `tree` held still, its positions in the colours
    /// `arrived`, its lines drawn position by position in preorder.
    ///
    /// # Panics
    ///
    /// Panics if `arrived` has not a colour for every position.
    #[must_use]
    pub fn still(tree: &Tree, arrived: &[Rgb], colours: &StepColours) -> Self {
        assert_eq!(arrived.len(), tree.places().len(), "a colour for every position");
        let marked = colours.marked(tree);
        let strokes = node_segments(tree)
            .into_iter()
            .enumerate()
            .map(|(index, segment)| {
                let colour = marked[index].unwrap_or(arrived[index]);
                let emphasised = colours.emphasised.contains(&colour);
                Moving {
                    from: segment,
                    to: segment,
                    pairing: Pairing::Same,
                    part: Part::Context,
                    order: Order {
                        emphasised,
                        layer: Layer::Rest,
                        travel: (0.0, 0.0),
                        from: (Position(index as u32), 0),
                    },
                    emphasis: (emphasised, emphasised),
                    was: colour,
                    lit: colour,
                    becomes: colour,
                    rests: colour,
                }
            })
            .collect();
        Self { strokes, bounds: tree.whole(), ends: (tree.whole(), tree.whole()) }
    }

    /// Everything any line covers at any moment of the step.
    #[must_use]
    pub const fn bounds(&self) -> PictureBox {
        self.bounds
    }

    /// The diagram as it is `within` the step, as `timing` times it: the
    /// diagram before turning into the diagram after, at the pace of the
    /// lines, for a camera to follow so that the frame drifts with them.
    #[must_use]
    pub fn bounds_at(&self, within: f64, timing: &Timing) -> PictureBox {
        self.ends.0.mixed(self.ends.1, timing.progress(within))
    }

    /// Everything the lines of `parts` cover at any moment, if there are
    /// any.
    #[must_use]
    pub fn bounds_of(&self, parts: &[Part]) -> Option<PictureBox> {
        self.strokes
            .iter()
            .filter(|stroke| parts.contains(&stroke.part))
            .map(|stroke| stroke.from.rectangle().union(stroke.to.rectangle()))
            .reduce(PictureBox::union)
    }

    /// The lines drawn `within` the step, from 0 to 1, as `timing` times
    /// it, appended to `inks` in the order they are drawn in, the same
    /// throughout the step.
    pub fn inks(&self, within: f64, timing: &Timing, inks: &mut Vec<Ink>) {
        let progress = timing.progress(within);
        // Each line is a mix of where it rests and how it is lit, the rest
        // turning from the step's start to its end and the light from the
        // step's colour to the one it lands in, as the lines move; how much
        // of the light is how far the step's parts are lit.
        let lit = timing.lit(within);
        let turned = progress as f32;
        for stroke in &self.strokes {
            // Every copy lies on the argument as the step starts, and is
            // drawn once there, as the first; a piece of the binder lies
            // under its copy's line once it has landed.
            let hidden = match stroke.pairing {
                Pairing::Copied { copy } => copy > 0 && progress <= 0.0,
                Pairing::Cap { .. } => progress >= 1.0,
                Pairing::Same
                | Pairing::Occurrence
                | Pairing::Extension
                | Pairing::Shrinks
                | Pairing::Link
                | Pairing::FadesOut => false,
            };
            // What shrinks fades as it shrinks, and the link and an
            // argument that goes as the step goes.
            let opacity = match stroke.pairing {
                Pairing::Shrinks | Pairing::Link | Pairing::FadesOut => 1.0 - progress,
                Pairing::Same
                | Pairing::Copied { .. }
                | Pairing::Occurrence
                | Pairing::Extension
                | Pairing::Cap { .. } => 1.0,
            };
            if hidden || opacity <= 0.0 {
                continue;
            }
            let resting = stroke.was.blended(stroke.rests, turned);
            let lighting = stroke.lit.blended(stroke.becomes, turned);
            inks.push(Ink {
                from: stroke.from,
                to: stroke.to,
                progress,
                colour: resting.blended(lighting, lit),
                opacity: opacity as f32,
                // Emphasised as the colour it wears: the one it starts in
                // until it lands.
                emphasised: if progress >= 1.0 { stroke.emphasis.1 } else { stroke.emphasis.0 },
                changing: stroke.changing(),
            });
        }
    }
}
