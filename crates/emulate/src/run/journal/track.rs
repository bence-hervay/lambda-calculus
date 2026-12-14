//! Where a run is at a beta-step: the application it is reducing, from
//! the beta-steps each application took in the run's session, and the
//! page it shows then, so that a frame of the run's term can be told what
//! to mark.
//!
//! The run's term reduces its applications one after another, each to its
//! normal form, in the order of the journal, as the session did; so the
//! application reduced at a beta-step of the run is the one whose interval
//! of the run's beta-steps holds it.

use lambda_term::{TermId, TermStore};

use super::{EntryIndex, Journal, Sources, UnpackError, Unpacker};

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

/// What a frame of a run's term at a beta-step can mark.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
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
        Ok(Tracked { interval, page })
    }
}
