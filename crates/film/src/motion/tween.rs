//! A beta-step as a motion of the lines of its diagram.

use std::collections::HashMap;

use lambda_term::TermId;

use super::provenance::{Arrival, Departure, Provenance};
use super::segments::{Pair, Pairing, Segment, node_segments, pairs};
use super::tree::{Position, Tree};
use crate::colour::Rgb;
use crate::picture::PictureBox;
use crate::storyboard::{CopyTint, Motion};
use crate::time::{Easing, Seconds};

/// The colours a step is drawn in: `plain` for what it leaves alone, and
/// one for each part it moves that has a colour. A part with none is
/// plain. The colours last while the step does: before it and after it,
/// every line rests plain, or in the colour it carries.
#[derive(Clone, Debug)]
pub struct StepColours {
    /// What the step leaves alone.
    pub plain: Rgb,
    /// The occurrences of the redex's variable, each the variable's own
    /// line and not what applications below it lengthen it by, and its
    /// abstraction unless that has a colour of its own.
    pub redex: Option<Rgb>,
    /// The redex's abstraction, its binder's line.
    pub binder: Option<Rgb>,
    /// The redex's application, its link: plain if it has none. It
    /// turns back to its colour at rest as it shrinks.
    pub link: Option<Rgb>,
    /// The argument and its copies.
    pub argument: Option<Rgb>,
    /// The body of the abstraction, which becomes the contractum with the
    /// copies.
    pub contractum: Option<Rgb>,
    /// Subterms coloured wherever they occur, later ones over earlier.
    pub terms: Vec<(TermId, Rgb)>,
    /// The colour the copies of the argument land in.
    pub copies: CopyTint,
    /// The colours of the first state's positions, if each position keeps
    /// the colour of the one it comes from through every step, instead of
    /// one for what it does in the step: then a copy of the argument is
    /// in the argument's colours wherever it goes.
    pub carried: Option<Vec<Rgb>>,
    /// Colours whose lines are drawn over all the others and at least two
    /// pixels of the frame thick, so that a part a few lines wide stays in
    /// sight however far out the camera is: the arguments of a card's
    /// example, carried through a term far larger than they are.
    pub emphasised: Vec<Rgb>,
}

impl StepColours {
    /// The colour of `position` in the step `provenance` describes, for
    /// what it does in it.
    ///
    /// # Panics
    ///
    /// Panics if `position` is not one of the step's term before it.
    #[must_use]
    pub fn of(&self, provenance: &Provenance, position: Position) -> Rgb {
        let departure = provenance.departures()[position.index()];
        match departure {
            Departure::Context => Some(self.plain),
            Departure::Body => self.contractum,
            departure => self.substituted(provenance, position, departure),
        }
        .unwrap_or(self.plain)
    }

    /// The colour of the part `position` has in the substitution of the
    /// step `provenance` describes, if the colours name one: the argument,
    /// the redex's link and binder, and the occurrences of its variable.
    fn substituted(
        &self,
        provenance: &Provenance,
        position: Position,
        departure: Departure,
    ) -> Option<Rgb> {
        match departure {
            Departure::Redex if position == provenance.redex() => self.link,
            Departure::Redex => self.binder.or(self.redex),
            Departure::Occurrence { .. } => self.redex,
            Departure::Argument => self.argument,
            Departure::Context | Departure::Body => None,
        }
    }

    /// The colour of a position that the step made out of `arrival`: a
    /// copy of the argument in the argument's colour, or half that and
    /// half the colour of the variable it replaces.
    #[must_use]
    pub fn arrival(&self, arrival: Arrival) -> Rgb {
        match arrival {
            Arrival::Context => self.plain,
            Arrival::Body => self.contractum.unwrap_or(self.plain),
            Arrival::Copy { .. } => {
                let argument = self.argument.unwrap_or(self.plain);
                match self.copies {
                    CopyTint::Keep => argument,
                    CopyTint::Mix => argument.blended(self.redex.unwrap_or(self.plain), 0.5),
                }
            }
        }
    }

    /// The colour of each position of `tree` that lies in an occurrence of
    /// one of the subterms coloured wherever they occur.
    fn marked(&self, tree: &Tree) -> Vec<Option<Rgb>> {
        let mut marked = vec![None; tree.places().len()];
        for &(term, colour) in &self.terms {
            for (index, place) in tree.places().iter().enumerate() {
                if place.term == term {
                    marked[index..place.end.index()].fill(Some(colour));
                }
            }
        }
        marked
    }
}

/// When a step's parts light up, move and go back to rest within the
/// step, and how: lit from its start to `start`, moved from `start` to
/// `end`, eased, and back at rest from `end` to its end. Every line is at
/// rest as the step starts and as it ends, so a step's order of lines,
/// which differs from the next step's, changes only while nothing is lit.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Timing {
    /// The part of the step gone when the morph starts.
    pub start: f64,
    /// The part of the step gone when the morph ends.
    pub end: f64,
    /// How fully the step's parts light up, from 0 to 1.
    pub strength: f32,
    /// How the morph goes, and the lighting up and going back.
    pub easing: Easing,
}

impl Timing {
    /// The timing of `motion` in a step that lasts `step`: half the
    /// motion's hold to light up and half to go back to rest, while a step
    /// lasts two holds or more; for less, and less fully lit, as steps get
    /// quicker; and neither, nothing lit, once a step is no longer than a
    /// hold, or there is no hold.
    #[must_use]
    pub fn new(motion: Motion, step: Seconds) -> Self {
        let (step, hold) = (step.get(), motion.hold.get());
        let share =
            if step <= 0.0 || hold <= 0.0 { 0.0 } else { ((step - hold) / hold).clamp(0.0, 1.0) };
        let held = if share > 0.0 { hold * share / step } else { 0.0 };
        Self {
            start: held / 2.0,
            end: 1.0 - held / 2.0,
            strength: share as f32,
            easing: motion.easing,
        }
    }

    /// How far the morph has gone `within` the step, from 0 to 1, eased.
    #[must_use]
    pub fn progress(&self, within: f64) -> f64 {
        if within <= self.start {
            0.0
        } else if within >= self.end {
            1.0
        } else {
            self.easing.apply((within - self.start) / (self.end - self.start))
        }
    }

    /// When the step counts: as its morph ends and the new diagram settles.
    #[must_use]
    pub fn landing(&self) -> f64 {
        self.end
    }

    /// How far the step's parts are lit `within` it, from 0 to the
    /// strength: lighting up before the morph, lit through it, and going
    /// back to rest after it.
    #[must_use]
    pub fn lit(&self, within: f64) -> f32 {
        let envelope = if within <= 0.0 || within >= 1.0 {
            0.0
        } else if within < self.start {
            self.easing.apply(within / self.start)
        } else if within > self.end {
            self.easing.apply((1.0 - within) / (1.0 - self.end))
        } else {
            1.0
        };
        envelope as f32 * self.strength
    }
}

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
            Pairing::Cap { .. } | Pairing::Shrinks | Pairing::FadesOut => true,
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
/// shrinks and fades, turning back to its colour at rest, and an argument nothing is made of fades where it
/// is, every one of them as far as the morph has gone, so that all of them
/// end together. Its colours come and go in phases: at rest
/// as the step starts, the step's parts light up while nothing moves; they
/// keep their colours as the lines move, turning as they land, the copies
/// into theirs; and with nothing moving they go back to rest, which is
/// where the step ends ([`Timing`]). The lines are drawn in three layers:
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
                // it shrinks.
                let link = pair.pairing == Pairing::Shrinks && pair.before == provenance.redex();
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
                | Pairing::FadesOut => false,
            };
            // What shrinks fades as it shrinks, and an argument that goes
            // as it goes.
            let opacity = match stroke.pairing {
                Pairing::Shrinks | Pairing::FadesOut => 1.0 - progress,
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
