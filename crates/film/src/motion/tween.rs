//! A beta-step as a motion of the lines of its diagram.

use lambda_term::TermId;

use super::provenance::{Arrival, Departure, Provenance};
use super::tree::{Position, Tree};
use crate::colour::Rgb;
use crate::picture::PictureBox;
use crate::storyboard::Motion;
use crate::time::{Easing, Seconds};

/// The colours a step is drawn in: `plain` for what it leaves alone, and
/// one for each part it moves that has a colour. A part with none is
/// plain.
#[derive(Clone, Debug)]
pub struct StepColours {
    /// What the step leaves alone.
    pub plain: Rgb,
    /// The application and the abstraction of the redex, and the
    /// occurrences of its variable.
    pub redex: Option<Rgb>,
    /// The argument and its copies.
    pub argument: Option<Rgb>,
    /// The body of the abstraction, which becomes the contractum with the
    /// copies.
    pub contractum: Option<Rgb>,
    /// Subterms coloured wherever they occur, later ones over earlier.
    pub terms: Vec<(TermId, Rgb)>,
}

impl StepColours {
    /// The colour of a position that does `departure` in the step.
    #[must_use]
    pub fn departure(&self, departure: Departure) -> Rgb {
        match departure {
            Departure::Context => Some(self.plain),
            Departure::Redex | Departure::Occurrence { .. } => self.redex,
            Departure::Body => self.contractum,
            Departure::Argument => self.argument,
        }
        .unwrap_or(self.plain)
    }

    /// The colour of a position that the step made out of `arrival`.
    #[must_use]
    pub fn arrival(&self, arrival: Arrival) -> Rgb {
        match arrival {
            Arrival::Context => Some(self.plain),
            Arrival::Body => self.contractum,
            Arrival::Copy { .. } => self.argument,
        }
        .unwrap_or(self.plain)
    }

    /// The colours the positions of a state wear before its step starts:
    /// those of what the step before made them, or plain for the first
    /// state.
    #[must_use]
    pub fn arrived(&self, tree: &Tree, previous: Option<&Provenance>) -> Vec<Rgb> {
        match previous {
            Some(previous) => previous.arrivals().map(|arrival| self.arrival(arrival)).collect(),
            None => vec![self.plain; tree.places().len()],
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

/// The parts of a step, in the order they come, as fractions of the time
/// the step lasts. Each is a span `(start, end)`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Phases {
    /// The redex lights up.
    pub highlight: (f64, f64),
    /// The argument travels.
    pub travel: (f64, f64),
    /// The abstraction and the application go.
    pub dissolve: (f64, f64),
    /// Everything moves to its new place.
    pub reflow: (f64, f64),
    /// How each part goes.
    pub easing: Easing,
}

/// The least part of a step held still before its motion starts.
const LEAST_HOLD: f64 = 0.1;

impl Phases {
    /// The phases of `motion` in a step that lasts `step`: held still
    /// first for the time the phases leave, all shortened alike if they
    /// take more than the step has.
    #[must_use]
    pub fn new(motion: Motion, step: Seconds) -> Self {
        let step = step.get().max(1e-9);
        let lengths = [motion.highlight, motion.travel, motion.dissolve, motion.reflow]
            .map(|length| length.get() / step);
        let wanted: f64 = lengths.iter().sum();
        let room = 1.0 - LEAST_HOLD;
        let scale = if wanted > room { room / wanted } else { 1.0 };
        let mut at = 1.0 - wanted * scale;
        let [highlight, travel, dissolve, reflow] = lengths.map(|length| {
            let span = (at, at + length * scale);
            at = span.1;
            span
        });
        Self { highlight, travel, dissolve, reflow, easing: motion.easing }
    }

    /// When the argument has landed: the step counts from then.
    #[must_use]
    pub const fn landing(&self) -> f64 {
        self.travel.1
    }

    /// How far `within` is through `span`, eased, from 0 to 1.
    fn amount(&self, within: f64, (start, end): (f64, f64)) -> f64 {
        if within <= start {
            0.0
        } else if within >= end {
            1.0
        } else {
            self.easing.apply((within - start) / (end - start))
        }
    }
}

/// A line drawn at one moment: where, in what colour, how opaque.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Ink {
    /// The pixels of the picture it covers.
    pub rectangle: PictureBox,
    /// Its colour.
    pub colour: Rgb,
    /// How opaque it is, from 0 to 1.
    pub opacity: f32,
    /// Whether it runs down rather than across.
    pub vertical: bool,
    /// Whether it is drawn over the others rather than with them: a copy of
    /// the argument passes over what it flies across.
    pub above: bool,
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

/// When a line that goes away goes, and how.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Going {
    /// It shrinks to its middle while the abstraction dissolves.
    Dissolves,
    /// It is taken up from its top while the copy lands at its foot.
    Consumed,
    /// It falls and fades while the argument would travel: an argument
    /// with no occurrence.
    Dropped,
    /// It shrinks while everything moves.
    Shrinks,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    /// It moves while everything moves.
    Stays,
    /// It travels as part of copy `copy` of the argument, then moves.
    Travels { copy: u32 },
    /// It goes away.
    Goes(Going),
    /// It grows while everything moves.
    Comes,
}

#[derive(Clone, Copy, PartialEq, Debug)]
struct Moving {
    from: PictureBox,
    middle: PictureBox,
    to: PictureBox,
    kind: Kind,
    part: Part,
    vertical: bool,
    /// The colour as the step starts.
    unlit: Rgb,
    /// The colour once the redex is lit.
    lit: Rgb,
}

/// One beta-step, or one state held still, as lines that move.
///
/// Every line of the picture after the step comes from a line before it:
/// the same line of the context or the body, moved, or a line of the
/// argument, carried to an occurrence of the variable. Lines with nowhere
/// to go (the redex's application and abstraction, the occurrences, an
/// argument that is not used) go away; lines with nowhere to come from
/// grow.
#[derive(Clone, Debug)]
pub struct Tween {
    strokes: Vec<Moving>,
    copies: u32,
    bounds: PictureBox,
}

fn shifted(rectangle: PictureBox, (across, down): (f64, f64)) -> PictureBox {
    PictureBox {
        left: rectangle.left + across,
        top: rectangle.top + down,
        right: rectangle.right + across,
        bottom: rectangle.bottom + down,
    }
}

fn mixed(from: PictureBox, to: PictureBox, amount: f64) -> PictureBox {
    let mix = |from: f64, to: f64| from + (to - from) * amount;
    PictureBox {
        left: mix(from.left, to.left),
        top: mix(from.top, to.top),
        right: mix(from.right, to.right),
        bottom: mix(from.bottom, to.bottom),
    }
}

/// The line shortened along its length by `amount`, toward its middle or,
/// for a line taken up from its top, toward its foot.
fn shortened(rectangle: PictureBox, vertical: bool, amount: f64, to_foot: bool) -> PictureBox {
    let keep = 1.0 - amount;
    let mut shorter = rectangle;
    if vertical {
        if to_foot {
            shorter.top = rectangle.bottom - (rectangle.bottom - rectangle.top) * keep;
        } else {
            let middle = (rectangle.top + rectangle.bottom) / 2.0;
            let half = (rectangle.bottom - rectangle.top) / 2.0 * keep;
            (shorter.top, shorter.bottom) = (middle - half, middle + half);
        }
    } else {
        let middle = (rectangle.left + rectangle.right) / 2.0;
        let half = (rectangle.right - rectangle.left) / 2.0 * keep;
        (shorter.left, shorter.right) = (middle - half, middle + half);
    }
    shorter
}

/// The line with no length, at its top or its left end.
fn collapsed(rectangle: PictureBox, vertical: bool) -> PictureBox {
    let mut point = rectangle;
    if vertical {
        point.bottom = point.top;
    } else {
        point.right = point.left;
    }
    point
}

fn offset(from: PictureBox, to: PictureBox) -> (f64, f64) {
    (to.left - from.left, to.top - from.top)
}

impl Tween {
    /// The step from `before` to `after` that `provenance` describes, its
    /// positions wearing the colours `arrived` as it starts.
    ///
    /// # Panics
    ///
    /// Panics if `provenance` or `arrived` belong to other trees.
    #[must_use]
    pub fn new(
        before: &Tree,
        after: &Tree,
        provenance: &Provenance,
        arrived: &[Rgb],
        colours: &StepColours,
    ) -> Self {
        assert_eq!(arrived.len(), before.places().len(), "a colour for every position");
        let marked_before = colours.marked(before);
        let marked_after = colours.marked(after);
        let departures = provenance.departures();
        let unlit = |position: Position| {
            marked_before[position.index()].unwrap_or(arrived[position.index()])
        };
        let lit = |position: Position| {
            marked_before[position.index()]
                .unwrap_or_else(|| colours.departure(departures[position.index()]))
        };
        // Where each occurrence of the variable is, by copy.
        let mut occurrences = vec![Position::ROOT; provenance.copies() as usize];
        for (index, departure) in departures.iter().enumerate() {
            if let Departure::Occurrence { copy } = *departure {
                occurrences[copy as usize] = Position(index as u32);
            }
        }
        // A copy lands with its left edge on the occurrence's and the top
        // of its band on the foot of the occurrence's line.
        let argument = before.place(provenance.argument());
        let landings: Vec<(f64, f64)> = occurrences
            .iter()
            .map(|&occurrence| {
                let occurrence = before.place(occurrence);
                (
                    occurrence.left as f64 - argument.left as f64,
                    2.0 * (f64::from(occurrence.depth) - f64::from(argument.depth)),
                )
            })
            .collect();

        let mut strokes = Vec::with_capacity(after.strokes().len() + 8);
        let mut used = vec![false; before.strokes().len()];
        // How far each position before moves in the reflow, from its first
        // line that has a place after.
        let mut moves: Vec<Option<(f64, f64)>> = vec![None; before.places().len()];
        let mut growing = Vec::new();
        for (index, origin) in provenance.origins().iter().enumerate() {
            let position = Position(index as u32);
            let from_position = origin.position;
            let from_strokes = before.place(from_position).strokes.clone();
            let part = match origin.arrival {
                Arrival::Context => Part::Context,
                Arrival::Body => Part::Body,
                Arrival::Copy { .. } => Part::Argument,
            };
            for (ordinal, stroke) in after.strokes_of(position).iter().enumerate() {
                // The line of the same role, counted alike, if there is one.
                let alike = after.strokes_of(position)[..ordinal]
                    .iter()
                    .filter(|other| other.role == stroke.role)
                    .count();
                let found = from_strokes
                    .clone()
                    .filter(|&candidate| before.strokes()[candidate].role == stroke.role)
                    .nth(alike);
                let Some(found) = found else {
                    growing.push((position, from_position, *stroke, part));
                    continue;
                };
                used[found] = true;
                let from = before.strokes()[found].rectangle;
                let (middle, kind) = match origin.arrival {
                    Arrival::Context | Arrival::Body => (from, Kind::Stays),
                    Arrival::Copy { copy } => {
                        (shifted(from, landings[copy as usize]), Kind::Travels { copy })
                    }
                };
                moves[from_position.index()].get_or_insert(offset(middle, stroke.rectangle));
                strokes.push(Moving {
                    from,
                    middle,
                    to: stroke.rectangle,
                    kind,
                    part,
                    vertical: stroke.vertical(),
                    unlit: unlit(from_position),
                    lit: lit(from_position),
                });
            }
        }
        for (position, from_position, stroke, part) in growing {
            let colour = marked_after[position.index()]
                .unwrap_or_else(|| colours.arrival(provenance.origins()[position.index()].arrival));
            let back = moves[from_position.index()].unwrap_or((0.0, 0.0));
            let middle =
                collapsed(shifted(stroke.rectangle, (-back.0, -back.1)), stroke.vertical());
            strokes.push(Moving {
                from: middle,
                middle,
                to: stroke.rectangle,
                kind: Kind::Comes,
                part,
                vertical: stroke.vertical(),
                unlit: colour,
                lit: colour,
            });
        }
        for (index, stroke) in before.strokes().iter().enumerate() {
            if used[index] {
                continue;
            }
            let position = stroke.position;
            let (going, part) = match departures[position.index()] {
                Departure::Redex => (Going::Dissolves, Part::Redex),
                Departure::Occurrence { .. } => (Going::Consumed, Part::Redex),
                Departure::Argument if provenance.copies() == 0 => (Going::Dropped, Part::Argument),
                Departure::Argument => (Going::Shrinks, Part::Argument),
                Departure::Body => (Going::Shrinks, Part::Body),
                Departure::Context => (Going::Shrinks, Part::Context),
            };
            let to = match going {
                Going::Shrinks => {
                    shifted(stroke.rectangle, moves[position.index()].unwrap_or((0.0, 0.0)))
                }
                Going::Dissolves | Going::Consumed | Going::Dropped => stroke.rectangle,
            };
            strokes.push(Moving {
                from: stroke.rectangle,
                middle: stroke.rectangle,
                to,
                kind: Kind::Goes(going),
                part,
                vertical: stroke.vertical(),
                unlit: unlit(position),
                lit: lit(position),
            });
        }
        let bounds = strokes.iter().fold(before.whole().union(after.whole()), |bounds, stroke| {
            bounds.union(stroke.middle)
        });
        Self { strokes, copies: provenance.copies(), bounds }
    }

    /// The state of `tree` held still, its positions in the colours
    /// `arrived`.
    ///
    /// # Panics
    ///
    /// Panics if `arrived` has not a colour for every position.
    #[must_use]
    pub fn still(tree: &Tree, arrived: &[Rgb], colours: &StepColours) -> Self {
        assert_eq!(arrived.len(), tree.places().len(), "a colour for every position");
        let marked = colours.marked(tree);
        let strokes = tree
            .strokes()
            .iter()
            .map(|stroke| {
                let index = stroke.position.index();
                let colour = marked[index].unwrap_or(arrived[index]);
                Moving {
                    from: stroke.rectangle,
                    middle: stroke.rectangle,
                    to: stroke.rectangle,
                    kind: Kind::Stays,
                    part: Part::Context,
                    vertical: stroke.vertical(),
                    unlit: colour,
                    lit: colour,
                }
            })
            .collect();
        Self { strokes, copies: 0, bounds: tree.whole() }
    }

    /// Everything any line covers at any moment of the step.
    #[must_use]
    pub const fn bounds(&self) -> PictureBox {
        self.bounds
    }

    /// Everything the lines of `parts` cover at any moment, if there are
    /// any.
    #[must_use]
    pub fn bounds_of(&self, parts: &[Part]) -> Option<PictureBox> {
        self.strokes
            .iter()
            .filter(|stroke| parts.contains(&stroke.part))
            .map(|stroke| stroke.from.union(stroke.middle).union(stroke.to))
            .reduce(PictureBox::union)
    }

    /// The lines drawn `within` the step, from 0 to 1, as `phases` time it,
    /// appended to `inks`.
    pub fn inks(&self, within: f64, phases: &Phases, inks: &mut Vec<Ink>) {
        let lit = phases.amount(within, phases.highlight) as f32;
        let reflow = phases.amount(within, phases.reflow);
        let (start, end) = phases.travel;
        // Copies leave and land one after another, left to right.
        let spread = if self.copies > 1 { 0.3 * (end - start) } else { 0.0 };
        let travel_of = |copy: u32| {
            let order =
                if self.copies > 1 { f64::from(copy) / f64::from(self.copies - 1) } else { 0.0 };
            (start + spread * order, end - spread * (1.0 - order))
        };
        for stroke in &self.strokes {
            let colour = stroke.unlit.mixed(stroke.lit, lit);
            let (rectangle, opacity) = match stroke.kind {
                Kind::Stays => (mixed(stroke.from, stroke.to, reflow), 1.0),
                Kind::Comes => (mixed(stroke.middle, stroke.to, reflow), 1.0),
                Kind::Travels { copy } => {
                    let flight = phases.amount(within, travel_of(copy));
                    if flight < 1.0 {
                        // It lifts as it goes, more the further it goes.
                        let (across, down) = offset(stroke.from, stroke.middle);
                        let lift = (2.0 + 0.12 * across.hypot(down)).min(10.0);
                        let arc = lift * (std::f64::consts::PI * flight).sin();
                        // Every copy but the first splits off as it leaves.
                        let opacity = if copy == 0 { 1.0 } else { (flight / 0.15).min(1.0) };
                        let place = mixed(stroke.from, stroke.middle, flight);
                        (shifted(place, (0.0, -arc)), opacity as f32)
                    } else {
                        (mixed(stroke.middle, stroke.to, reflow), 1.0)
                    }
                }
                Kind::Goes(going) => {
                    let span = match going {
                        Going::Dissolves => phases.dissolve,
                        Going::Consumed => {
                            ((phases.travel.0 + phases.travel.1) / 2.0, phases.travel.1)
                        }
                        Going::Dropped => phases.travel,
                        Going::Shrinks => phases.reflow,
                    };
                    let gone = phases.amount(within, span);
                    let place = mixed(stroke.from, stroke.to, reflow);
                    let rectangle = match going {
                        Going::Dropped => shifted(place, (0.0, 6.0 * gone)),
                        Going::Consumed => shortened(place, stroke.vertical, gone, true),
                        Going::Dissolves | Going::Shrinks => {
                            shortened(place, stroke.vertical, gone, false)
                        }
                    };
                    // A line that shrinks keeps its light until it is
                    // nearly gone; one that falls fades as it falls.
                    let opacity = match going {
                        Going::Dropped => 1.0 - gone,
                        Going::Dissolves | Going::Consumed | Going::Shrinks => {
                            (4.0 * (1.0 - gone)).min(1.0)
                        }
                    };
                    (rectangle, opacity as f32)
                }
            };
            if opacity <= 0.0 {
                continue;
            }
            let above = matches!(stroke.kind, Kind::Travels { .. });
            inks.push(Ink { rectangle, colour, opacity, vertical: stroke.vertical, above });
        }
    }
}
