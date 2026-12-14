//! A session's state written as one term: its [`SessionForm`].

use lambda_term::{NodeLimit, TermStore};

use super::{RootId, Session, SessionError};
use crate::machine::heap::ThunkId;
use crate::machine::{SharedForm, SharedFormOptions};

/// A [`Session`]'s state written as one term: the chain of bindings the
/// session stands for, with what each root has become,
///
/// ```text
/// (λr₀. (λr₁. … (λf. f r₀ r₁ …) D₁) D₀
/// ```
///
/// in the [shared form](SharedForm) of the session's machine. Its tuple
/// holds the roots not released, in the order they were made, and each is
/// a binding however often it is used, defined as what its thunk holds:
/// the term entered or the application of earlier roots, not yet started;
/// a value; a normal form; or, for a run paused, the frames of its work so
/// far. The machine's other thunks used twice are bound among them, as in
/// a machine's shared form, so that the term is in proportion to what the
/// session holds.
///
/// Before any run it is the chain itself, but for the closed subterms
/// used more than once, which the form binds as a machine's does. At any
/// moment, a run paused included, it reduces to the tuple of the normal
/// forms the session gives its roots, and contracting its
/// [bindings](SharedForm::bindings) writes it out by substitution. A root
/// released leaves the tuple, and the chain too once nothing held reaches
/// it; if it was being normalised, the work its run has done on thunks
/// that held roots reach is what those thunks are defined as.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SessionForm {
    /// The term and its bindings, in the store it was written into.
    pub form: SharedForm,
    /// The roots the tuple holds, in order.
    pub roots: Vec<RootId>,
}

impl Session {
    /// The session's state as one term, written into `into`: its
    /// [`SessionForm`], which a frame of a staged run is drawn from. It
    /// can be taken at any moment, a run paused included, and changes
    /// nothing the session does after.
    ///
    /// It takes time, and nodes, in proportion to what the session holds,
    /// as a [machine's](crate::Machine::shared_form) does. The terms of the
    /// session's store it is made of, the normal forms the machine read
    /// back, are copied into `into` as [`read`](Self::read) copies them.
    ///
    /// # Errors
    ///
    /// [`MachineError::TooManyNodes`](crate::MachineError::TooManyNodes) if
    /// it may add more than `limit` nodes to `into`, as
    /// [`shared_form_nodes`](Self::shared_form_nodes) counts them, and
    /// [`MachineError::TooManyBinders`](crate::MachineError::TooManyBinders)
    /// if it is more than 2^29 binders deep; nothing is built then. After a
    /// run failed, the error of the run, until it is
    /// [abandoned](Self::abandon).
    pub fn shared_form(
        &mut self,
        into: &mut TermStore,
        limit: NodeLimit,
    ) -> Result<SessionForm, SessionError> {
        self.shared_form_with(into, limit, SharedFormOptions::DEFAULT)
    }

    /// The [`shared_form`](Self::shared_form), written as `options` say.
    ///
    /// # Errors
    ///
    /// As for [`shared_form`](Self::shared_form).
    pub fn shared_form_with(
        &mut self,
        into: &mut TermStore,
        limit: NodeLimit,
        options: SharedFormOptions,
    ) -> Result<SessionForm, SessionError> {
        if let Some(error) = self.failed {
            return Err(SessionError::Machine(error));
        }
        let (roots, thunks) = self.tuple();
        let reading = &mut self.reading;
        let form =
            self.machine.session_form(&self.store, &thunks, into, reading, limit, options)?;
        Ok(SessionForm { form, roots })
    }

    /// The nodes that taking the [`shared_form`](Self::shared_form) now adds
    /// to a store at most: those it builds, and every distinct subterm of
    /// the terms it copies from the session's store, which a store that
    /// holds some of them already does not add again.
    ///
    /// # Errors
    ///
    /// As for [`shared_form`](Self::shared_form), but for the limit.
    pub fn shared_form_nodes(&mut self) -> Result<u64, SessionError> {
        self.shared_form_nodes_with(SharedFormOptions::DEFAULT)
    }

    /// The nodes that taking the
    /// [`shared_form_with`](Self::shared_form_with) these `options` now
    /// adds to a store at most.
    ///
    /// # Errors
    ///
    /// As for [`shared_form`](Self::shared_form), but for the limit.
    pub fn shared_form_nodes_with(
        &mut self,
        options: SharedFormOptions,
    ) -> Result<u64, SessionError> {
        if let Some(error) = self.failed {
            return Err(SessionError::Machine(error));
        }
        let (_, thunks) = self.tuple();
        Ok(self.machine.session_form_nodes(&self.store, &thunks, options)?)
    }

    /// The roots not released, in the order they were made, and their
    /// thunks.
    fn tuple(&self) -> (Vec<RootId>, Vec<ThunkId>) {
        let mut held: Vec<(u32, u32, ThunkId)> = (self.machine.roots.iter().enumerate())
            .filter_map(|(entry, thunk)| {
                let entry_number = u32::try_from(entry).expect("fewer roots than 2^32");
                thunk.map(|thunk| (self.numbers[entry], entry_number, thunk))
            })
            .collect();
        held.sort_unstable_by_key(|&(number, ..)| number);
        let session = self.identity;
        held.into_iter()
            .map(|(number, entry, thunk)| (RootId { session, number, entry }, thunk))
            .unzip()
    }
}
