//! A beta-step as a motion of the lines of its diagram.

use lambda_term::TermId;

use super::provenance::{Arrival, Departure, Provenance};
use super::segments::{Pair, Pairing, Segment, leftmost_variable, node_segments, pairs};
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
    /// The occurrences of the redex's variable, and its application and
    /// abstraction unless they have colours of their own.
    pub redex: Option<Rgb>,
    /// The redex's abstraction, its binder's line.
    pub binder: Option<Rgb>,
    /// The redex's application: its link, and the line below it that its
    /// function hangs from.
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
            Departure::Redex if position == provenance.redex() => self.link.or(self.redex),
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
}

impl Ink {
    /// A line that stays where it is.
    #[must_use]
    pub const fn resting(segment: Segment, colour: Rgb, opacity: f32, emphasised: bool) -> Self {
        Self { from: segment, to: segment, progress: 0.0, colour, opacity, emphasised }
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
    /// The position it is, or is drawn as part of, after the step, if it
    /// is still there.
    after: Option<Position>,
    /// Whether it is emphasised in the colour it starts in, and in the
    /// colour it lands in.
    emphasis: (bool, bool),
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
/// draws it to where the diagram after draws it, all at once, keeping its
/// direction, so that it moves and lengthens or shortens along itself as
/// it goes ([`pairs`] says what becomes what). The copies of the argument
/// all start on the argument, where one is drawn until they part; the
/// redex's line and link fade as they shrink, and an argument nothing is
/// made of fades where it is. With the hold after the morph, the step's
/// parts are at full colour as it starts, their colours turn as the lines
/// move, and in the hold the next step's parts light up while the rest
/// fade back; with the hold first, the parts light up in it. The lines are
/// drawn in three layers: the rest of the term at the bottom, then what
/// the step works on where it stands (the occurrences, the redex's line
/// and link, an argument that fades), and the copies of the argument on
/// top; within each, in the order of how far they go, those that stay put
/// first. The order is the step's, from when its parts start to light up
/// to its end: in a hold after the morph, as the next step's parts light
/// up, the lines are drawn in the next step's order, so that nothing goes
/// over or under another as the next step starts.
#[derive(Clone, Debug)]
pub struct Tween {
    strokes: Vec<Moving>,
    /// The strokes in the order of the next step, for the hold after the
    /// morph in which its parts light up; empty if there is none.
    held: Vec<usize>,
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
    /// go to, the redex's line and link as they shrink, an argument that
    /// fades.
    Worked,
    /// What the step substitutes: the copies of the argument, on their
    /// way.
    Substituted,
}

impl Layer {
    const fn of(pairing: Pairing) -> Self {
        match pairing {
            Pairing::Same => Self::Rest,
            Pairing::Occurrence | Pairing::Shrinks | Pairing::FadesOut => Self::Worked,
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
            Pairing::Copied { copy } => copy,
            Pairing::Same | Pairing::Occurrence | Pairing::Shrinks | Pairing::FadesOut => 0,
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
    /// Ends the lines of a step, `strokes`, made of `pairs`, in the pieces
    /// the step after it, `next`, starts from, on the diagram `after`,
    /// whose node segments are `to`: in the row of the next link the next
    /// argument's root reaches down to, a line settles, in the hold after
    /// the step, into the colour the next link settles into.
    fn hand_over(
        (after, to): (&Tree, &[Segment]),
        next: &Provenance,
        pairs: &[Pair],
        strokes: &mut Vec<Moving>,
    ) {
        let link = next.redex();
        let Some(settles) = pairs
            .iter()
            .zip(strokes.iter())
            .find(|(pair, _)| {
                pair.after == Some(link)
                    && matches!(pair.pairing, Pairing::Same | Pairing::Copied { .. })
            })
            .map(|(_, moving)| moving.next)
        else {
            return;
        };
        let mut cuts: Vec<(f64, f64)> = Vec::new();
        if let (Segment::Across { row, .. }, true) = (to[link.index()], next.copies() > 0) {
            let root = leftmost_variable(after, next.argument());
            if let Segment::Down { column, .. } = to[root.index()] {
                cuts.push((column, row - 0.5));
            }
        }
        let mut pieces = Vec::new();
        for moving in strokes.iter_mut() {
            if !matches!(
                moving.pairing,
                Pairing::Same | Pairing::Copied { .. } | Pairing::Occurrence
            ) {
                continue;
            }
            let Segment::Down { column, top, bottom } = moving.to else { continue };
            let Some(&(_, cut)) = cuts.iter().find(|&&(at, cut)| at == column && cut < bottom)
            else {
                continue;
            };
            if cut <= top {
                moving.next = settles;
                continue;
            }
            // Cut where the piece starts, in the same part of the line
            // before, so that the two move as the whole did.
            let part = (cut - top) / (bottom - top);
            let (upper, lower) = moving.from.split(part);
            let mut piece = *moving;
            (piece.from, piece.to, piece.next) =
                (lower, Segment::Down { column, top: cut, bottom }, settles);
            (moving.from, moving.to) = (upper, Segment::Down { column, top, bottom: cut });
            pieces.push(piece);
        }
        strokes.extend(pieces);
    }

    /// The step from `before` to `after` that `provenance` describes, its
    /// positions wearing the colours `arrived` as it starts, and `next`
    /// the step from `after`, if there is one, and the tree it goes to.
    ///
    /// # Panics
    ///
    /// Panics if `provenance`, `next` or `arrived` belong to other trees.
    #[must_use]
    pub fn new(
        (before, after): (&Tree, &Tree),
        (provenance, following): (&Provenance, Option<(&Provenance, &Tree)>),
        arrived: &[Rgb],
        colours: &StepColours,
    ) -> Self {
        let next = following.map(|(next, _)| next);
        assert_eq!(arrived.len(), before.places().len(), "a colour for every position");
        let marked_before = colours.marked(before);
        let marked_after = colours.marked(after);
        let departures = provenance.departures();
        let origins = provenance.origins();
        let was = |position: Position| {
            marked_before[position.index()].unwrap_or(arrived[position.index()])
        };
        let lit = |position: Position| {
            marked_before[position.index()].unwrap_or_else(|| colours.of(provenance, position))
        };
        // The colours after the step as the next one's parts light up; as
        // the step leaves them if there is no next.
        if let Some(next) = next {
            assert_eq!(next.departures().len(), after.places().len(), "the step from after");
        }
        let becomes = |position: Position| {
            marked_after[position.index()]
                .unwrap_or_else(|| colours.arrival(origins[position.index()].arrival))
        };
        let upcoming = |position: Position| {
            let index = position.index();
            marked_after[index].unwrap_or_else(|| {
                next.map_or(becomes(position), |next| colours.of(next, position))
            })
        };
        // The colour of the substitution a position has a part in, if the
        // step's colours name one.
        let substituted = |step: &Provenance, position: Position| {
            colours.substituted(step, position, step.departures()[position.index()])
        };
        // What a position after the step settles into in the hold after
        // it: the colour of its part in the next step, or `otherwise`.
        let settled = |after: Position, otherwise: Rgb| {
            next.and_then(|next| substituted(next, after)).unwrap_or(otherwise)
        };
        let (from, to) = (node_segments(before), node_segments(after));
        let carried = colours.carried.is_some();
        let emphasised = |colour: Rgb| colours.emphasised.contains(&colour);
        let pairs = pairs((before, &from), (after, &to), provenance);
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
                if carried {
                    // Each line keeps the colour of where it comes from, and
                    // an occurrence turns to the colour of the line of its
                    // copy it ends as part of.
                    let was = arrived[pair.before.index()];
                    let kept = |after: Position| arrived[origins[after.index()].position.index()];
                    let landed = match (pair.pairing, pair.after) {
                        (
                            Pairing::Same | Pairing::Copied { .. } | Pairing::Occurrence,
                            Some(after),
                        ) => kept(after),
                        _ => was,
                    };
                    let emphasis = (emphasised(was), emphasised(landed));
                    // While the step lasts, the substitution's own colours,
                    // if it has them, are over the carried ones: the
                    // argument, the places it goes to, and the copies as
                    // they land, which settle back into the carried colours
                    // or into the next step's.
                    let lit = substituted(provenance, pair.before).unwrap_or(was);
                    let (becomes, next) = match (pair.pairing, pair.after) {
                        (Pairing::Copied { .. } | Pairing::Occurrence, Some(after))
                            if colours.argument.is_some() =>
                        {
                            let arrival = origins[after.index()].arrival;
                            (colours.arrival(arrival), settled(after, kept(after)))
                        }
                        (
                            Pairing::Same | Pairing::Copied { .. } | Pairing::Occurrence,
                            Some(after),
                        ) => (landed, settled(after, landed)),
                        _ => (lit, lit),
                    };
                    return Moving {
                        from: pair.from,
                        to: pair.to,
                        pairing: pair.pairing,
                        part,
                        order: Order::of(&pair, emphasis.0 || emphasis.1),
                        after: pair.after,
                        emphasis,
                        was,
                        lit,
                        becomes,
                        next,
                    };
                }
                let (becomes, next) = match (pair.pairing, pair.after) {
                    (Pairing::Same | Pairing::Copied { .. } | Pairing::Occurrence, Some(after)) => {
                        (becomes(after), upcoming(after))
                    }
                    // What goes keeps the colour of what it is in the step.
                    _ => (lit(pair.before), lit(pair.before)),
                };
                let emphasis = (
                    emphasised(was(pair.before)) || emphasised(lit(pair.before)),
                    emphasised(becomes) || emphasised(next),
                );
                Moving {
                    from: pair.from,
                    to: pair.to,
                    pairing: pair.pairing,
                    part,
                    order: Order::of(&pair, emphasis.0 || emphasis.1),
                    after: pair.after,
                    emphasis,
                    was: was(pair.before),
                    lit: lit(pair.before),
                    becomes,
                    next,
                }
            })
            .collect();
        if let Some(next) = next {
            Self::hand_over((after, &to), next, &pairs, &mut strokes);
        }
        strokes.sort_by(|first, second| first.order.cmp(&second.order));
        let held = following.map_or_else(Vec::new, |(next, beyond)| {
            Self::held_order((after, &to), (next, beyond), &strokes)
        });
        Self {
            strokes,
            held,
            bounds: before.whole().union(after.whole()),
            ends: (before.whole(), after.whole()),
        }
    }

    /// The order `strokes`, the lines of a step to `after`, whose node
    /// segments are `to`, are drawn in once they have landed and the next
    /// step's parts light up: the order of the next step, `next`, to
    /// `beyond`, each line as the line it starts from in that step, the
    /// first copy where a line starts several.
    fn held_order(
        (after, to): (&Tree, &[Segment]),
        (next, beyond): (&Provenance, &Tree),
        strokes: &[Moving],
    ) -> Vec<usize> {
        let ahead = node_segments(beyond);
        let mut orders: Vec<Option<Order>> = vec![None; to.len()];
        for pair in pairs((after, to), (beyond, &ahead), next) {
            let order = Order::of(&pair, false);
            let slot = &mut orders[pair.before.index()];
            if slot.is_none_or(|kept| order.from.1 < kept.from.1) {
                *slot = Some(order);
            }
        }
        let mut held: Vec<usize> = (0..strokes.len()).collect();
        // What is gone by then goes first, where it is not seen.
        let key = |index: usize| {
            let stroke = &strokes[index];
            let order = stroke.after.and_then(|after| orders[after.index()]);
            (stroke.emphasis.1, order.is_some(), order)
        };
        held.sort_by(|&first, &second| {
            let ((emphasis, seen, order), (other_emphasis, other_seen, other_order)) =
                (key(first), key(second));
            emphasis.cmp(&other_emphasis).then(seen.cmp(&other_seen)).then(
                match (order, other_order) {
                    (Some(order), Some(other)) => order.cmp(&other),
                    _ => std::cmp::Ordering::Equal,
                },
            )
        });
        held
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
                Moving {
                    from: segment,
                    to: segment,
                    pairing: Pairing::Same,
                    part: Part::Context,
                    order: Order {
                        emphasised: colours.emphasised.contains(&colour),
                        layer: Layer::Rest,
                        travel: (0.0, 0.0),
                        from: (Position(index as u32), 0),
                    },
                    after: Some(Position(index as u32)),
                    emphasis: (
                        colours.emphasised.contains(&colour),
                        colours.emphasised.contains(&colour),
                    ),
                    was: colour,
                    lit: colour,
                    becomes: colour,
                    next: colour,
                }
            })
            .collect();
        Self { strokes, held: Vec::new(), bounds: tree.whole(), ends: (tree.whole(), tree.whole()) }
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
            .map(|stroke| stroke.from.rectangle().union(stroke.to.rectangle()))
            .reduce(PictureBox::union)
    }

    /// The lines drawn `within` the step, from 0 to 1, as `timing` times
    /// it, appended to `inks` in the order they are drawn in.
    pub fn inks(&self, within: f64, timing: &Timing, inks: &mut Vec<Ink>) {
        let progress = timing.progress(within);
        // Held before the morph, the step's parts light up and then turn
        // as the lines move. Held after, they are lit from the start, turn
        // as the lines move, and settle into the next step's colours while
        // held; with no hold, the colours turn as the lines move.
        let lighting = timing.lighting(within);
        let (leads, settling) = (timing.leads(), timing.settling(within));
        // Landed, in a hold after the morph, the lines are drawn in the
        // order of the step whose parts light up.
        let order: Box<dyn Iterator<Item = &Moving>> =
            if leads && progress >= 1.0 && !self.held.is_empty() {
                Box::new(self.held.iter().map(|&index| &self.strokes[index]))
            } else {
                Box::new(self.strokes.iter())
            };
        for stroke in order {
            // Every copy lies on the argument as the step starts, and is
            // drawn once there, as the first.
            let hidden = match stroke.pairing {
                Pairing::Copied { copy } => copy > 0 && progress <= 0.0,
                Pairing::Same | Pairing::Occurrence | Pairing::Shrinks | Pairing::FadesOut => false,
            };
            let opacity = match stroke.pairing {
                Pairing::Shrinks | Pairing::FadesOut => 1.0 - progress,
                Pairing::Same | Pairing::Copied { .. } | Pairing::Occurrence => 1.0,
            };
            if hidden || opacity <= 0.0 {
                continue;
            }
            inks.push(Ink {
                from: stroke.from,
                to: stroke.to,
                progress,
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
                // Emphasised as the colour it wears: the one it starts in
                // until it lands.
                emphasised: if progress >= 1.0 { stroke.emphasis.1 } else { stroke.emphasis.0 },
            });
        }
    }
}
