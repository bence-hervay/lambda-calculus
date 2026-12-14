//! Where every position of the term after a beta-step comes from.

use std::fmt;

use lambda_term::TermId;

use super::tree::{Position, Shape, Tree};

/// What a position of the term before a step does in it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Departure {
    /// It is outside the redex, and stays.
    Context,
    /// It is the application or the abstraction of the redex, which go.
    Redex,
    /// It is in the body of the abstraction, and moves into the redex's
    /// place.
    Body,
    /// It is an occurrence of the variable the redex binds, and the
    /// argument takes its place.
    Occurrence {
        /// Which, counted from the left.
        copy: u32,
    },
    /// It is in the argument, which travels to every occurrence, or goes
    /// if there is none.
    Argument,
}

/// What a position of the term after a step was.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Arrival {
    /// Part of the context.
    Context,
    /// Part of the body of the abstraction.
    Body,
    /// Part of a copy of the argument.
    Copy {
        /// Which copy, counted from the left.
        copy: u32,
    },
}

/// Where a position after the step comes from.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Origin {
    /// The position before the step.
    pub position: Position,
    /// What it was.
    pub arrival: Arrival,
}

/// Why the provenance of a step cannot be found.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProvenanceError {
    /// The term before has no redex `redex` that turned into `contractum`
    /// in the term after.
    NoRedex,
    /// The terms differ elsewhere than where the redex was contracted.
    Mismatch {
        /// The position before at which they differ.
        before: Position,
        /// The position after.
        after: Position,
    },
}

impl fmt::Display for ProvenanceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoRedex => formatter.write_str("the step's redex is not in the term before it"),
            Self::Mismatch { before, after } => write!(
                formatter,
                "the terms before and after the step differ at positions {} and {} outside \
                 its redex",
                before.0, after.0
            ),
        }
    }
}

impl std::error::Error for ProvenanceError {}

/// The positions of one beta-step, before and after.
#[derive(Clone, Debug)]
pub struct Provenance {
    redex: Position,
    argument: Position,
    copies: u32,
    departures: Vec<Departure>,
    origins: Vec<Origin>,
}

/// How the walk pairs a position before with one after.
#[derive(Clone, Copy)]
enum Walk {
    Context,
    Body { binders: u32 },
    Copy { copy: u32 },
}

impl Provenance {
    /// The provenance of the step from `before` to `after` that contracted
    /// an occurrence of `redex` into `contractum`.
    ///
    /// # Errors
    ///
    /// Fails if `before` holds no such redex where `after` holds the
    /// contractum, or if the two differ anywhere else.
    pub fn new(
        before: &Tree,
        after: &Tree,
        redex: TermId,
        contractum: TermId,
    ) -> Result<Self, ProvenanceError> {
        let at = find_redex(before, after, redex, contractum)?;
        let mismatch = |before, after| ProvenanceError::Mismatch { before, after };
        let Shape::App { argument } = before.place(at).shape else {
            return Err(ProvenanceError::NoRedex);
        };
        let abstraction = at.next();
        if before.place(abstraction).shape != Shape::Abs {
            return Err(ProvenanceError::NoRedex);
        }
        let body = abstraction.next();

        let mut departures = vec![Departure::Context; before.places().len()];
        let mut origins: Vec<Option<Origin>> = vec![None; after.places().len()];
        departures[at.index()] = Departure::Redex;
        departures[abstraction.index()] = Departure::Redex;
        departures[argument.index()..before.place(argument).end.index()].fill(Departure::Argument);
        let mut copies = 0;
        let mut pending = vec![(Position::ROOT, Position::ROOT, Walk::Context)];
        while let Some((from, to, walk)) = pending.pop() {
            let (arrival, walk) = match walk {
                Walk::Context if from == at => {
                    pending.push((body, to, Walk::Body { binders: 0 }));
                    continue;
                }
                Walk::Context => (Arrival::Context, Walk::Context),
                Walk::Body { binders } => {
                    if before.place(from).shape == Shape::Var(binders) {
                        departures[from.index()] = Departure::Occurrence { copy: copies };
                        pending.push((argument, to, Walk::Copy { copy: copies }));
                        copies += 1;
                        continue;
                    }
                    departures[from.index()] = Departure::Body;
                    (Arrival::Body, walk)
                }
                Walk::Copy { copy } => (Arrival::Copy { copy }, walk),
            };
            let slot = origins.get_mut(to.index()).ok_or_else(|| mismatch(from, to))?;
            *slot = Some(Origin { position: from, arrival });
            match (before.place(from).shape, after.place(to).shape) {
                (Shape::Var(_), Shape::Var(_)) => {}
                (Shape::Abs, Shape::Abs) => {
                    let inner = match walk {
                        Walk::Body { binders } => Walk::Body { binders: binders + 1 },
                        other => other,
                    };
                    pending.push((from.next(), to.next(), inner));
                }
                (Shape::App { argument: from_argument }, Shape::App { argument: to_argument }) => {
                    // The function is walked first, so copies are counted
                    // from the left.
                    pending.push((from_argument, to_argument, walk));
                    pending.push((from.next(), to.next(), walk));
                }
                _ => return Err(mismatch(from, to)),
            }
        }
        let origins = origins
            .into_iter()
            .enumerate()
            .map(|(index, origin)| origin.ok_or(mismatch(at, Position(index as u32))))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { redex: at, argument, copies, departures, origins })
    }

    /// Where the redex is before the step.
    #[must_use]
    pub const fn redex(&self) -> Position {
        self.redex
    }

    /// Where its argument is before the step.
    #[must_use]
    pub const fn argument(&self) -> Position {
        self.argument
    }

    /// How many copies of the argument the step made.
    #[must_use]
    pub const fn copies(&self) -> u32 {
        self.copies
    }

    /// What each position before the step does in it.
    #[must_use]
    pub fn departures(&self) -> &[Departure] {
        &self.departures
    }

    /// Where each position after the step comes from.
    #[must_use]
    pub fn origins(&self) -> &[Origin] {
        &self.origins
    }

    /// What each position after the step was, for colouring it as what the
    /// step made.
    pub fn arrivals(&self) -> impl Iterator<Item = Arrival> + '_ {
        self.origins.iter().map(|origin| origin.arrival)
    }
}

/// The position of the contracted redex, the same before and after: every
/// position before it in preorder is in the context, which the step keeps.
///
/// It goes down from the root along the one child that changed, so a redex
/// that also occurs unchanged elsewhere is not mistaken for it. A step
/// that leaves the term as it was (Ω turns into itself) contracted the
/// first occurrence.
fn find_redex(
    before: &Tree,
    after: &Tree,
    redex: TermId,
    contractum: TermId,
) -> Result<Position, ProvenanceError> {
    let (mut from, mut to) = (Position::ROOT, Position::ROOT);
    let term = |tree: &Tree, position: Position| tree.place(position).term;
    if term(before, from) == term(after, to) {
        let first = before.places().iter().position(|place| place.term == redex);
        return first.map(|index| Position(index as u32)).ok_or(ProvenanceError::NoRedex);
    }
    loop {
        if term(before, from) == redex && term(after, to) == contractum && from == to {
            return Ok(from);
        }
        match (before.place(from).shape, after.place(to).shape) {
            (Shape::Abs, Shape::Abs) => (from, to) = (from.next(), to.next()),
            (Shape::App { argument: from_argument }, Shape::App { argument: to_argument }) => {
                if term(before, from.next()) == term(after, to.next()) {
                    (from, to) = (from_argument, to_argument);
                } else {
                    (from, to) = (from.next(), to.next());
                }
            }
            _ => return Err(ProvenanceError::NoRedex),
        }
    }
}
