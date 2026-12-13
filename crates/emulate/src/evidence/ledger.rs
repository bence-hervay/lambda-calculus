//! What a staged run showed about each component.

use std::borrow::Cow;
use std::cell::Cell;
use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::time::{Duration, Instant};

use lambda_library::evaluation::{
    Application, Component, ComponentIdentity, Observer, Output, Passed, Stage, StagedError,
};

use lambda_term::TermDigest;

use crate::model::Position;

/// A component as a ledger knows it: the name of its definition and the
/// digest of its term, as a [`ComponentIdentity`] says them. A ledger
/// read from a file knows components this program may not define, so it
/// owns the names it read.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct KnownComponent {
    /// The name of the definition.
    pub name: Cow<'static, str>,
    /// The digest of its term.
    pub digest: TermDigest,
}

impl From<&ComponentIdentity> for KnownComponent {
    fn from(identity: &ComponentIdentity) -> Self {
        Self { name: Cow::Borrowed(identity.name), digest: identity.digest }
    }
}

impl PartialEq<ComponentIdentity> for KnownComponent {
    fn eq(&self, identity: &ComponentIdentity) -> bool {
        self.name == identity.name && self.digest == identity.digest
    }
}

/// The name and the digest, as a [`ComponentIdentity`] shows them.
impl fmt::Display for KnownComponent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} {}", self.name, self.digest)
    }
}

/// At how many positions of a run a component is applied, as far as runs
/// have shown.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub enum PositionsInARun {
    /// Not known: every run that applied it had one position.
    #[default]
    Unknown,
    /// One: a run applied it at one position and went on to others, and
    /// no run applied it at more than one. The encoding of a prompt is
    /// applied so, at the first position.
    One,
    /// Several: a run applied it at more than one position.
    Several,
}

impl PositionsInARun {
    /// Every value, from the least known.
    pub const ALL: [Self; 3] = [Self::Unknown, Self::One, Self::Several];

    /// The word for it, as a ledger's file writes it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Unknown => "unknown",
            Self::One => "one",
            Self::Several => "several",
        }
    }
}

impl fmt::Display for PositionsInARun {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// What runs showed about one component.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Evidence {
    /// Applications of every stage.
    pub applications: u64,
    /// Applications reduced and compared with the native definition that
    /// agreed.
    pub agreements: u64,
    /// Of them, at a position after the first.
    pub later_agreements: u64,
    /// The positions those comparisons were at.
    pub positions: BTreeSet<Position>,
    /// At how many positions of a run it is applied, as runs showed: of a
    /// component applied at one, a [`Requirement`](super::Requirement)
    /// asks no comparison at a later position.
    pub positions_in_a_run: PositionsInARun,
    /// Comparisons that disagreed.
    pub disagreements: u64,
    /// The first disagreement: its position and what each side gave.
    pub first_disagreement: Option<(Position, String)>,
    /// Applications reduced, compared or not.
    pub reduced: u64,
    /// Their beta-steps.
    pub beta_steps: u64,
    /// Their machine instructions.
    pub instructions: u64,
    /// Applications computed natively, every child natively too.
    pub native: u64,
    /// Their time.
    pub native_time: Duration,
}

impl Evidence {
    /// The positions after the first that comparisons agreed at.
    #[must_use]
    pub fn later_positions(&self) -> usize {
        self.positions.iter().filter(|position| position.0 > 0).count()
    }

    /// The mean beta-steps of a reduced application, if any was reduced.
    #[must_use]
    pub fn beta_steps_an_application(&self) -> Option<f64> {
        (self.reduced > 0).then(|| self.beta_steps as f64 / self.reduced as f64)
    }

    /// The mean time of a native application, if any was computed so.
    #[must_use]
    pub fn native_time_an_application(&self) -> Option<Duration> {
        (self.native > 0).then(|| self.native_time / u32::try_from(self.native).unwrap_or(u32::MAX))
    }

    /// Both together, as one record of more runs.
    fn absorb(&mut self, other: &Self) {
        self.applications += other.applications;
        self.agreements += other.agreements;
        self.later_agreements += other.later_agreements;
        self.positions.extend(other.positions.iter().copied());
        self.positions_in_a_run = self.positions_in_a_run.max(other.positions_in_a_run);
        self.disagreements += other.disagreements;
        if self.first_disagreement.is_none() {
            self.first_disagreement.clone_from(&other.first_disagreement);
        }
        self.reduced += other.reduced;
        self.beta_steps += other.beta_steps;
        self.instructions += other.instructions;
        self.native += other.native;
        self.native_time += other.native_time;
    }
}

/// The evidence of every component a run applied, by identity. It is the
/// observer of one staged run, within which it sees at how many positions
/// each component is applied: tell it the position before each step with
/// [`set_position`](Self::set_position), which it takes by a shared
/// reference so that the evaluator holding it need not give it up, and
/// pass it every error of the run with [`record_error`](Self::record_error),
/// as a disagreement ends the application before the observer hears of
/// its end.
#[derive(Debug)]
pub struct Ledger {
    position: Cell<Position>,
    pub(super) evidence: HashMap<KnownComponent, Evidence>,
    /// When each native application still open began.
    started: Vec<Option<Instant>>,
    /// The first position of the run observed that anything was applied
    /// at, and whether anything was applied at another since.
    run: Option<(Position, bool)>,
    /// The first position of the run observed that each component was
    /// applied at.
    first_positions: HashMap<KnownComponent, Position>,
}

impl Default for Ledger {
    fn default() -> Self {
        Self {
            position: Cell::new(Position::ZERO),
            evidence: HashMap::new(),
            started: Vec::new(),
            run: None,
            first_positions: HashMap::new(),
        }
    }
}

impl Ledger {
    /// An empty ledger at the first position.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The applications from now on are at `position`.
    pub fn set_position(&self, position: Position) {
        self.position.set(position);
    }

    /// The position applications are counted at.
    #[must_use]
    pub fn position(&self) -> Position {
        self.position.get()
    }

    /// The evidence of `component`, if it was applied.
    #[must_use]
    pub fn get(&self, component: &ComponentIdentity) -> Option<&Evidence> {
        self.evidence.get(&KnownComponent::from(component))
    }

    /// Every component's evidence, by name and then digest.
    #[must_use]
    pub fn components(&self) -> Vec<(&KnownComponent, &Evidence)> {
        let mut all: Vec<_> = self.evidence.iter().collect();
        all.sort_by(|a, b| a.0.cmp(b.0));
        all
    }

    /// The evidence of `component`, applied at the current position of the
    /// run observed, with what that shows of the positions it is applied
    /// at.
    fn applied(&mut self, component: &ComponentIdentity) -> &mut Evidence {
        let position = self.position.get();
        let went_on = match &mut self.run {
            None => {
                self.run = Some((position, false));
                false
            }
            Some((first, went_on)) => {
                let now = !*went_on && *first != position;
                *went_on |= now;
                now
            }
        };
        if went_on {
            // What was applied at one position so far was applied at one
            // of a run that has gone on.
            for known in self.first_positions.keys() {
                if let Some(evidence) = self.evidence.get_mut(known) {
                    evidence.positions_in_a_run =
                        evidence.positions_in_a_run.max(PositionsInARun::One);
                }
            }
        }
        let known = KnownComponent::from(component);
        let several = match self.first_positions.entry(known.clone()) {
            Entry::Vacant(vacant) => {
                vacant.insert(position);
                false
            }
            Entry::Occupied(occupied) => *occupied.get() != position,
        };
        let shown = if several {
            PositionsInARun::Several
        } else if self.run.is_some_and(|(_, went_on)| went_on) {
            PositionsInARun::One
        } else {
            PositionsInARun::Unknown
        };
        let evidence = self.evidence.entry(known).or_default();
        evidence.positions_in_a_run = evidence.positions_in_a_run.max(shown);
        evidence
    }

    /// Notes `error` of the run: a disagreement counts against its
    /// component at the current position. Other errors are no evidence.
    pub fn record_error(&mut self, error: &StagedError) {
        if let StagedError::Disagreement { component, reduced, native } = error {
            let position = self.position.get();
            let evidence = self.applied(component);
            evidence.applications += 1;
            evidence.disagreements += 1;
            if evidence.first_disagreement.is_none() {
                let shown =
                    format!("reduced to {reduced} where the native definition gives {native}");
                evidence.first_disagreement = Some((position, shown));
            }
        }
        self.started.clear();
    }

    /// Adds what `other` showed, as if one run had shown both.
    pub fn absorb(&mut self, other: &Self) {
        for (component, evidence) in &other.evidence {
            self.evidence.entry(component.clone()).or_default().absorb(evidence);
        }
    }
}

impl Observer for Ledger {
    fn entered<C: Component>(&mut self, application: &Application, _: &Passed<'_, C>) {
        let native = application.stage == Stage::Native;
        self.started.push(native.then(Instant::now));
    }

    fn finished<C: Component>(&mut self, application: &Application, _: &Output<C>) {
        let started = self.started.pop().flatten();
        let position = self.position.get();
        let evidence = self.applied(&application.component);
        evidence.applications += 1;
        if let Some(metrics) = application.reduction {
            evidence.reduced += 1;
            evidence.beta_steps += metrics.beta_steps;
            evidence.instructions += metrics.instructions;
        }
        match application.stage {
            Stage::Compare => {
                evidence.agreements += 1;
                if position.0 > 0 {
                    evidence.later_agreements += 1;
                }
                evidence.positions.insert(position);
            }
            Stage::Native => {
                evidence.native += 1;
                evidence.native_time += started.map_or(Duration::ZERO, |start| start.elapsed());
            }
            Stage::Reduce | Stage::Descend => {}
        }
    }
}

impl fmt::Display for Ledger {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            formatter,
            "| component | digest | applications | agreed | at later positions | positions | positions in a run | disagreed | beta-steps an application | native µs an application |"
        )?;
        writeln!(formatter, "|---|---|---|---|---|---|---|---|---|---|")?;
        for (component, evidence) in self.components() {
            let beta = evidence
                .beta_steps_an_application()
                .map_or_else(|| "-".to_owned(), |beta| format!("{beta:.0}"));
            let native = evidence
                .native_time_an_application()
                .map_or_else(|| "-".to_owned(), |time| format!("{:.2}", time.as_secs_f64() * 1e6));
            writeln!(
                formatter,
                "| {} | {} | {} | {} | {} | {} | {} | {} | {beta} | {native} |",
                component.name,
                component.digest,
                evidence.applications,
                evidence.agreements,
                evidence.later_agreements,
                evidence.positions.len(),
                evidence.positions_in_a_run,
                evidence.disagreements,
            )?;
        }
        Ok(())
    }
}
