//! The colours a beta-step is drawn in, part by part.

use lambda_term::TermId;

use super::provenance::{Arrival, Departure, Provenance};
use super::tree::{Position, Tree};
use crate::colour::Rgb;
use crate::storyboard::CopyTint;

/// The colours a step is drawn in: `plain` for what it leaves alone, and
/// one for each part it moves that has a colour. A part with none is
/// plain. The colours last while the step does: before it and after it,
/// every line rests plain, or in the colour it carries.
#[derive(Clone, Debug)]
pub struct StepColours {
    /// What the step leaves alone.
    pub plain: Rgb,
    /// The occurrences of the redex's variable, each down to the top edge
    /// of the line across it meets and not its line below that, and its
    /// abstraction unless that has a colour of its own.
    pub redex: Option<Rgb>,
    /// The redex's abstraction, its binder's line.
    pub binder: Option<Rgb>,
    /// The redex's application, its link: plain if it has none. It
    /// turns back to its colour at rest as it fades.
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
    pub(super) fn substituted(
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
    pub(super) fn marked(&self, tree: &Tree) -> Vec<Option<Rgb>> {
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
