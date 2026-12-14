//! A beta-step as a motion of the lines of its diagram.

use lambda_term::TermId;

use super::provenance::{Arrival, Departure, Provenance};
use super::tree::{Position, Tree};
use crate::colour::Rgb;
use crate::picture::PictureBox;
use crate::storyboard::{CopyTint, Held, Motion};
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
    /// The colour the copies of the argument land in.
    pub copies: CopyTint,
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

/// When a step's morph runs within the step, and how: from `start` to
/// `end`, eased, the rest of the step held still before or after it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Timing {
    /// The part of the step gone when the morph starts.
    pub start: f64,
    /// The part of the step gone when the morph ends.
    pub end: f64,
    /// Whether the step's parts light up while held before the morph.
    pub lights_first: bool,
    /// How the morph goes.
    pub easing: Easing,
}

impl Timing {
    /// The timing of `motion` in a step that lasts `step`: held for the
    /// motion's whole hold while a step lasts two holds or more, for less
    /// as steps get quicker, and not at all once a step is no longer than
    /// a hold.
    #[must_use]
    pub fn new(motion: Motion, step: Seconds) -> Self {
        let (step, hold) = (step.get(), motion.hold.get());
        let held = if step <= 0.0 || hold <= 0.0 {
            0.0
        } else {
            hold * ((step - hold) / hold).clamp(0.0, 1.0) / step
        };
        let (start, end) = match motion.held {
            Held::Before => (held, 1.0),
            Held::After => (0.0, 1.0 - held),
        };
        Self { start, end, lights_first: motion.held == Held::Before, easing: motion.easing }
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

    /// Whether the step's parts are lit as the morph starts, having lit
    /// up in the hold after the step before, and the next step's light up
    /// in the hold after this one.
    #[must_use]
    pub fn leads(&self) -> bool {
        !self.lights_first && self.end < 1.0
    }

    /// How far the next step's parts have lit up `within` this one, in
    /// the first half of the hold after the morph.
    fn settling(&self, within: f64) -> f32 {
        if within <= self.end {
            0.0
        } else {
            self.easing.apply(((within - self.end) / ((1.0 - self.end) / 2.0)).min(1.0)) as f32
        }
    }

    /// How far the step's parts have lit up `within` it, while held
    /// before the morph; none if the hold comes after.
    fn lighting(&self, within: f64) -> f32 {
        if self.lights_first && self.start > 0.0 {
            self.easing.apply((within / self.start).min(1.0)) as f32
        } else {
            0.0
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

/// How much of a line is there as the morph goes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Presence {
    /// All of it, all the time.
    Whole,
    /// A line with no place after the step: it fades where it is.
    FadesOut,
    /// A line with no line before it: it grows and comes in as its
    /// position moves.
    FadesIn,
    /// A copy of the argument but the first: it lies on the argument as
    /// the step starts, and comes in as it parts from it.
    SplitsOff,
}

/// The part of the morph over which a copy of the argument but the first
/// comes in.
const SPLITTING: f64 = 0.2;

#[derive(Clone, Copy, PartialEq, Debug)]
struct Moving {
    from: PictureBox,
    to: PictureBox,
    presence: Presence,
    part: Part,
    vertical: bool,
    /// Its colour as the step starts.
    was: Rgb,
    /// Its colour in the step, which it turns to while the state is held.
    lit: Rgb,
    /// Its colour as the step ends.
    becomes: Rgb,
    /// Its colour once the next step's parts have lit up, in a hold after
    /// the morph.
    next: Rgb,
}

/// One beta-step, or one state held still, as lines that move.
///
/// The step is one morph: every line moves from where the diagram before
/// draws it to where the diagram after draws it, all at once, stretching
/// as it goes. With the hold after the morph, the step's parts are at full
/// colour as it starts, their colours turn as the lines move, and in the
/// hold the next step's parts light up while the rest fade back; with the
/// hold first, the parts light up in it. Every line after the step
/// comes from a line before it: the same line of the context or the body,
/// or a line of the argument, every copy starting on the argument and
/// fanning out to its occurrence. Lines with no place after (the redex's
/// application and abstraction, the occurrences, an argument that is not
/// used) fade where they are; lines with nothing before grow and come in
/// as their position moves.
#[derive(Clone, Debug)]
pub struct Tween {
    strokes: Vec<Moving>,
    bounds: PictureBox,
    /// The diagram before the step and the diagram after it.
    ends: (PictureBox, PictureBox),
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

impl Tween {
    /// The step from `before` to `after` that `provenance` describes, its
    /// positions wearing the colours `arrived` as it starts, and `next`
    /// the step from `after`, if there is one.
    ///
    /// # Panics
    ///
    /// Panics if `provenance`, `next` or `arrived` belong to other trees.
    #[must_use]
    pub fn new(
        (before, after): (&Tree, &Tree),
        (provenance, next): (&Provenance, Option<&Provenance>),
        arrived: &[Rgb],
        colours: &StepColours,
    ) -> Self {
        assert_eq!(arrived.len(), before.places().len(), "a colour for every position");
        let marked_before = colours.marked(before);
        let marked_after = colours.marked(after);
        let departures = provenance.departures();
        let was = |position: Position| {
            marked_before[position.index()].unwrap_or(arrived[position.index()])
        };
        let lit = |position: Position| {
            marked_before[position.index()]
                .unwrap_or_else(|| colours.departure(departures[position.index()]))
        };
        // The colours after the step as the next one's parts light up; as
        // the step leaves them if there is no next.
        if let Some(next) = next {
            assert_eq!(next.departures().len(), after.places().len(), "the step from after");
        }
        let upcoming = |index: usize, becomes: Rgb| {
            marked_after[index].unwrap_or_else(|| {
                next.map_or(becomes, |next| colours.departure(next.departures()[index]))
            })
        };
        let mut strokes = Vec::with_capacity(after.strokes().len() + 8);
        let mut used = vec![false; before.strokes().len()];
        for (index, origin) in provenance.origins().iter().enumerate() {
            let position = Position(index as u32);
            let from_strokes = before.place(origin.position).strokes.clone();
            let (part, presence) = match origin.arrival {
                Arrival::Context => (Part::Context, Presence::Whole),
                Arrival::Body => (Part::Body, Presence::Whole),
                Arrival::Copy { copy: 0 } => (Part::Argument, Presence::Whole),
                Arrival::Copy { .. } => (Part::Argument, Presence::SplitsOff),
            };
            let becomes = marked_after[index].unwrap_or_else(|| colours.arrival(origin.arrival));
            let next = upcoming(index, becomes);
            // How far the position moves: as its first line that has one
            // before it moves.
            let mut shift = None;
            let mut growing = Vec::new();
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
                    growing.push(*stroke);
                    continue;
                };
                used[found] = true;
                let from = before.strokes()[found].rectangle;
                shift.get_or_insert((
                    stroke.rectangle.left - from.left,
                    stroke.rectangle.top - from.top,
                ));
                strokes.push(Moving {
                    from,
                    to: stroke.rectangle,
                    presence,
                    part,
                    vertical: stroke.vertical(),
                    was: was(origin.position),
                    lit: lit(origin.position),
                    becomes,
                    next,
                });
            }
            // A line with nothing before it grows out of nothing and comes in,
            // moving with its position.
            for stroke in growing {
                let (across, down) = shift.unwrap_or((0.0, 0.0));
                let mut from = stroke.rectangle;
                (from.left, from.top) = (from.left - across, from.top - down);
                if stroke.vertical() {
                    from.right = from.left + (stroke.rectangle.right - stroke.rectangle.left);
                    from.bottom = from.top;
                } else {
                    from.bottom = from.top + (stroke.rectangle.bottom - stroke.rectangle.top);
                    from.right = from.left;
                }
                strokes.push(Moving {
                    from,
                    to: stroke.rectangle,
                    presence: Presence::FadesIn,
                    part,
                    vertical: stroke.vertical(),
                    was: becomes,
                    lit: becomes,
                    becomes,
                    next,
                });
            }
        }
        for (index, stroke) in before.strokes().iter().enumerate() {
            if used[index] {
                continue;
            }
            let position = stroke.position;
            let departure = departures[position.index()];
            let part = match departure {
                Departure::Redex | Departure::Occurrence { .. } => Part::Redex,
                Departure::Argument => Part::Argument,
                Departure::Body => Part::Body,
                Departure::Context => Part::Context,
            };
            // It keeps the colour of what it is in the step as it goes.
            strokes.push(Moving {
                from: stroke.rectangle,
                to: stroke.rectangle,
                presence: Presence::FadesOut,
                part,
                vertical: stroke.vertical(),
                was: was(position),
                lit: lit(position),
                becomes: lit(position),
                next: lit(position),
            });
        }
        Self {
            strokes,
            bounds: before.whole().union(after.whole()),
            ends: (before.whole(), after.whole()),
        }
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
                    to: stroke.rectangle,
                    presence: Presence::Whole,
                    part: Part::Context,
                    vertical: stroke.vertical(),
                    was: colour,
                    lit: colour,
                    becomes: colour,
                    next: colour,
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
        mixed(self.ends.0, self.ends.1, timing.progress(within))
    }

    /// Everything the lines of `parts` cover at any moment, if there are
    /// any.
    #[must_use]
    pub fn bounds_of(&self, parts: &[Part]) -> Option<PictureBox> {
        self.strokes
            .iter()
            .filter(|stroke| parts.contains(&stroke.part))
            .map(|stroke| stroke.from.union(stroke.to))
            .reduce(PictureBox::union)
    }

    /// The lines drawn `within` the step, from 0 to 1, as `timing` times
    /// it, appended to `inks`.
    pub fn inks(&self, within: f64, timing: &Timing, inks: &mut Vec<Ink>) {
        let progress = timing.progress(within);
        // Held before the morph, the step's parts light up and then turn
        // as the lines move. Held after, they are lit from the start, turn
        // as the lines move, and settle into the next step's colours while
        // held; with no hold, the colours turn as the lines move.
        let lighting = timing.lighting(within);
        let (leads, settling) = (timing.leads(), timing.settling(within));
        for stroke in &self.strokes {
            let opacity = match stroke.presence {
                Presence::Whole => 1.0,
                Presence::FadesOut => 1.0 - progress,
                Presence::FadesIn => progress,
                Presence::SplitsOff => (progress / SPLITTING).min(1.0),
            };
            if opacity <= 0.0 {
                continue;
            }
            inks.push(Ink {
                rectangle: mixed(stroke.from, stroke.to, progress),
                colour: if !leads {
                    stroke
                        .was
                        .blended(stroke.lit, lighting)
                        .blended(stroke.becomes, progress as f32)
                } else if settling > 0.0 {
                    stroke.becomes.blended(stroke.next, settling)
                } else {
                    stroke.lit.blended(stroke.becomes, progress as f32)
                },
                opacity: opacity as f32,
                vertical: stroke.vertical,
            });
        }
    }
}
