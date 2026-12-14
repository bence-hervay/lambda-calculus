//! Where a run is at a beta-step: the application it is reducing, from
//! the beta-steps each application took in the run's session, and the
//! page it shows then, so that a frame of the run's term can be told what
//! to mark.
//!
//! The run's term reduces its applications one after another, each to its
//! normal form, in the order of the journal, as the session did; so the
//! application reduced at a beta-step of the run is the one whose interval
//! of the run's beta-steps holds it.
//!
//! What the run's term binds and what an application reads, a constant, a
//! row of one or a value, is a closed term, and a frame's
//! [shared form](lambda_reduce::SharedForm) writes a closed normal form in
//! place, wherever the term holds it, and never as a binding; so it is
//! found in a frame as one subterm, the same in the frame's store, until
//! the reduction has taken it apart. A prepared value is the exception:
//! the definition applied to the value, it is found until the session
//! prepares it, and after that only its result is.

use std::collections::HashSet;

use lambda_library::evaluation::HeldName;
use lambda_term::{TermId, TermStore};

use super::{Argument, EntryIndex, Journal, Source, Sources, UnpackError, Unpacker};

/// An application the run reduced, and the beta-steps of the run it took:
/// from `start`, the beta-steps before it, to `end`, those after it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Interval {
    /// The application's entry.
    pub entry: EntryIndex,
    /// The name of its component.
    pub component: &'static str,
    /// The beta-steps of the run before it.
    pub start: u64,
    /// The beta-steps of the run once it is reduced.
    pub end: u64,
}

/// What a term of the run stands for.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Role {
    /// A constant held whole, by its name: a table, a vocabulary.
    Constant(HeldName),
    /// A row of a matrix held by rows, by the matrix's name and the row.
    Row(HeldName, u32),
    /// A value: one given, the result of an earlier application, or
    /// entries of a list the run keeps.
    Value,
    /// A value with the definition named applied to it, by the value it
    /// is prepared from.
    Prepared(&'static str),
}

/// A term of the run a frame can mark: what it stands for, and its term
/// in the frame's store.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Part {
    /// What it stands for.
    pub role: Role,
    /// Its term.
    pub term: TermId,
}

/// What a frame of a run's term at a beta-step can mark.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Tracked {
    /// The application the run reduces then; none once it has reduced
    /// them all.
    pub interval: Option<Interval>,
    /// The page the run shows then, the result of the last append that
    /// began before that application, or of the last of all once the run
    /// has reduced them all; none before the first. Its entry, and its
    /// term in the frame's store, made as
    /// [`value_term`](Unpacker::value_term) makes it.
    pub page: Option<(EntryIndex, TermId)>,
    /// The arguments of the application the run reduces then, in order,
    /// each as the run's term binds it; none once it has reduced them all.
    pub arguments: Vec<Part>,
}

/// What `argument` stands for.
fn role(journal: &Journal, argument: Argument) -> Role {
    match argument {
        Argument::Constant(name) | Argument::Built(name) => {
            Role::Constant(journal.name(name).clone())
        }
        Argument::Row { matrix, row } => Role::Row(journal.name(matrix).clone(), row),
        Argument::Value(_)
        | Argument::Result(_)
        | Argument::Kept { .. }
        | Argument::Entry { .. } => Role::Value,
        Argument::Prepared { by, .. } => Role::Prepared(journal.definition(by)),
    }
}

/// What `argument` is prepared from, or itself if it is not prepared.
fn unprepared(argument: Argument) -> Argument {
    match argument {
        Argument::Prepared { from, .. } => from.into(),
        Argument::Value(_)
        | Argument::Result(_)
        | Argument::Constant(_)
        | Argument::Built(_)
        | Argument::Kept { .. }
        | Argument::Row { .. }
        | Argument::Entry { .. } => argument,
    }
}

/// The constant `argument` is or is prepared from, if it is one.
fn constant(argument: Argument) -> Option<Argument> {
    match argument {
        Argument::Constant(_) | Argument::Built(_) | Argument::Row { .. } => Some(argument),
        Argument::Prepared { from: from @ Source::Row { .. }, .. } => Some(from.into()),
        Argument::Prepared { .. }
        | Argument::Value(_)
        | Argument::Result(_)
        | Argument::Kept { .. }
        | Argument::Entry { .. } => None,
    }
}

impl Journal {
    /// The applications the run reduced, in order, each with the
    /// beta-steps of the run it took: one after another, from none to all
    /// the run took.
    #[must_use]
    pub fn intervals(&self) -> Vec<Interval> {
        let mut start = 0_u64;
        (0..self.len())
            .map(EntryIndex::new)
            .filter_map(|entry| {
                let journaled = self.entry(entry);
                let cost = journaled.cost_in_run?;
                let end = start.saturating_add(cost.beta_steps);
                let component = self.component(journaled.component).name;
                let interval = Interval { entry, component, start, end };
                start = end;
                Some(interval)
            })
            .collect()
    }

    /// The application the run reduces after `beta_steps` of its
    /// beta-steps: the first whose interval ends past them, none past the
    /// last.
    #[must_use]
    pub fn interval_at(&self, beta_steps: u64) -> Option<Interval> {
        self.intervals().into_iter().find(|interval| interval.end > beta_steps)
    }

    /// The last application of what the run shows
    /// ([`shown`](Self::shown)) that began before `entry`, or the last of
    /// all for none.
    fn shown_before(&self, entry: Option<EntryIndex>) -> Option<EntryIndex> {
        let shown = self.shown();
        match entry {
            None => shown.last().copied(),
            Some(entry) => {
                let before = shown.partition_point(|&append| append < entry);
                before.checked_sub(1).map(|last| shown[last])
            }
        }
    }
}

impl Unpacker {
    /// What a frame of the run's term after `beta_steps` of the run's
    /// beta-steps can mark ([`Tracked`]), its terms made in `store`, the
    /// store the frame's term is built in.
    ///
    /// # Errors
    ///
    /// Fails where [`value_term`](Self::value_term) does on the page.
    pub fn tracked_at(
        &mut self,
        sources: Sources<'_, '_>,
        beta_steps: u64,
        store: &mut TermStore,
    ) -> Result<Tracked, UnpackError> {
        let journal = sources.journal;
        let interval = journal.interval_at(beta_steps);
        let page = match journal.shown_before(interval.map(|interval| interval.entry)) {
            None => None,
            Some(append) => {
                let value = journal.entry(append).result;
                let value = value.ok_or(UnpackError::Unfinished { entry: append })?;
                Some((append, self.value_term(sources, value, store)?))
            }
        };
        let mut arguments = Vec::new();
        if let Some(interval) = interval {
            for &argument in journal.arguments(journal.entry(interval.entry)) {
                let term = self.argument_term(sources, unprepared(argument), store)?;
                arguments.push(Part { role: role(journal, argument), term });
            }
        }
        Ok(Tracked { interval, page, arguments })
    }

    /// Every constant and row of one that the run's term binds, once
    /// each, in the order the run first read it, its term made in `store`,
    /// the store a frame's term is built in: the same in every frame, and
    /// found in one until the reductions that read it have taken it apart.
    ///
    /// # Errors
    ///
    /// Fails where a constant's term or a row's cannot be built.
    pub fn constants(
        &mut self,
        sources: Sources<'_, '_>,
        store: &mut TermStore,
    ) -> Result<Vec<Part>, UnpackError> {
        let journal = sources.journal;
        let mut seen = HashSet::new();
        let mut parts = Vec::new();
        for interval in journal.intervals() {
            for &argument in journal.arguments(journal.entry(interval.entry)) {
                let Some(constant) = constant(argument) else { continue };
                let role = role(journal, constant);
                if seen.insert(role.clone()) {
                    let term = self.argument_term(sources, constant, store)?;
                    parts.push(Part { role, term });
                }
            }
        }
        Ok(parts)
    }
}
