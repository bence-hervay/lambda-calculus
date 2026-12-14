//! Arguments entered into the session a staged evaluator reduces in: each
//! the root of a term entered, or a root held from before.

use std::collections::HashMap;

use lambda_reduce::{RootId, Session, SessionError};
use lambda_term::{TermId, TermStore};

use super::letters::Letters;
use super::lifetime::Holding;
use super::shared::{Keeping, TermCell};
use super::stepped::Stepped;
use crate::library::Library;

/// How an argument reached the reduction of its application, which says
/// which chain of bindings the application stands for.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Passing {
    /// Its term was entered for this application: a binding of its own,
    /// whose definition is the term, a normal form.
    Entered,
    /// As a root held from before, or made now to be held: a constant, a
    /// row or an entry, a value passed to many applications, or the root
    /// that produced it. Every application it is passed to shares one
    /// binding, and what its runs forced. A value with a definition
    /// applied to it is passed so only once it is held: found again, the
    /// binding of the application that made it.
    Root,
    /// A value with a definition applied to it, made by this application
    /// and held from here on: a binding of its own, the definition's
    /// applied to the value's, which later applications pass as a
    /// [`Root`](Self::Root).
    Made,
    /// The root of the application that returned the value, held since:
    /// a value a native definition carries from one application to the
    /// next ([`Carried`](super::Carried)), passed as the binding of that
    /// application rather than its normal form entered again.
    Returned,
}

/// How each argument of an application reached its reduction, in order.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Passings {
    count: u8,
    roots: u8,
    made: u8,
    returned: u8,
}

impl Passings {
    /// The most arguments a component takes.
    pub const MAXIMUM: usize = 8;

    /// The passings `passings`, in order.
    ///
    /// # Panics
    ///
    /// Panics if there are more than [`MAXIMUM`](Self::MAXIMUM).
    #[must_use]
    pub fn new(passings: &[Passing]) -> Self {
        assert!(passings.len() <= Self::MAXIMUM, "at most eight arguments");
        let mask = |kind: Passing| {
            passings
                .iter()
                .enumerate()
                .filter(|(_, passing)| **passing == kind)
                .fold(0_u8, |mask, (index, _)| mask | (1 << index))
        };
        Self {
            count: passings.len() as u8,
            roots: mask(Passing::Root),
            made: mask(Passing::Made),
            returned: mask(Passing::Returned),
        }
    }

    /// How many arguments there are.
    #[must_use]
    pub const fn len(self) -> usize {
        self.count as usize
    }

    /// Whether there are none.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.count == 0
    }

    /// How argument `index` was passed, if there is one.
    #[must_use]
    pub const fn get(self, index: usize) -> Option<Passing> {
        if index >= self.count as usize {
            None
        } else if self.roots & (1 << index) != 0 {
            Some(Passing::Root)
        } else if self.made & (1 << index) != 0 {
            Some(Passing::Made)
        } else if self.returned & (1 << index) != 0 {
            Some(Passing::Returned)
        } else {
            Some(Passing::Entered)
        }
    }
}

/// An argument entered: the root to apply to, and how it was passed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Entered {
    /// The root.
    pub root: RootId,
    /// How it was passed.
    pub passing: Passing,
}

/// How long a value with a definition applied to it is held, and how long
/// the application.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Applying {
    /// How long the value's own root is held.
    pub(crate) value: Holding,
    /// How long the application is held.
    pub(crate) applied: Holding,
}

/// What entering the arguments of one application needs: the library,
/// in whose store what is held for the session is built; a scratch store,
/// in which what is entered for this application or for this step alone
/// is built, which the evaluator replaces when it has grown; the session; the
/// roots of the definitions the arguments apply; and the roots to release
/// after the application and at the end of the step.
pub struct Entering<'a> {
    pub(crate) library: &'a mut Library,
    pub(crate) scratch: &'a mut TermStore,
    pub(crate) session: &'a mut Session,
    /// The root of every definition entered, by name.
    pub(crate) definitions: &'a HashMap<&'static str, RootId>,
    pub(crate) step: u64,
    /// Roots that only this application uses.
    pub(crate) transient: &'a mut Vec<RootId>,
    /// Roots held until the end of the step, or until the cell that
    /// holds one is dropped.
    pub(crate) stepped: &'a mut Stepped,
    /// The terms of small values the scratch store holds.
    pub(crate) scratch_letters: &'a mut Letters,
    /// The terms of small values the library's store holds.
    pub(crate) library_letters: &'a mut Letters,
}

impl Entering<'_> {
    /// The term `build` builds in the scratch store, entered as a root that
    /// only this application uses.
    pub(crate) fn fresh(
        &mut self,
        build: impl FnOnce(&mut TermStore) -> TermId,
    ) -> Result<Entered, SessionError> {
        self.fresh_over(|store, _| build(store))
    }

    /// [`fresh`](Self::fresh), with `build` handed the terms of small
    /// values the scratch store holds.
    fn fresh_over(
        &mut self,
        build: impl FnOnce(&mut TermStore, &mut Letters) -> TermId,
    ) -> Result<Entered, SessionError> {
        let term = build(self.scratch, self.scratch_letters);
        let root = self.session.enter(self.scratch, term)?;
        self.transient.push(root);
        Ok(Entered { root, passing: Passing::Entered })
    }

    /// The root of the application that returned the value `cell` stands
    /// for, if the cell holds it in this session; otherwise the term
    /// `build` builds in the scratch store, entered as a root that only
    /// this application uses.
    pub(crate) fn carried(
        &mut self,
        cell: &TermCell,
        build: impl FnOnce(&mut TermStore) -> TermId,
    ) -> Result<Entered, SessionError> {
        match cell.returned(self.session) {
            Some(root) => Ok(Entered { root, passing: Passing::Returned }),
            None => self.fresh(build),
        }
    }

    /// The term `build` builds in the library's store, entered as a root
    /// that only this application uses: a list of terms held there.
    pub(crate) fn fresh_in_library(
        &mut self,
        build: impl FnOnce(&mut TermStore) -> TermId,
    ) -> Result<Entered, SessionError> {
        let term = build(self.library.store_mut());
        let root = self.session.enter(self.library.store(), term)?;
        self.transient.push(root);
        Ok(Entered { root, passing: Passing::Entered })
    }

    /// The root `cell` holds in this session, or the term `build` gives
    /// entered as `holding` says: held in `cell` for the session's life,
    /// built in the library's store; held in it to the end of the step,
    /// built in the scratch store; or entered for this application alone,
    /// built in the scratch store and not held.
    pub(crate) fn held(
        &mut self,
        cell: &TermCell,
        holding: Holding,
        build: impl FnOnce(&mut TermStore) -> TermId,
    ) -> Result<Entered, SessionError> {
        self.held_over(cell, holding, |store, _| build(store))
    }

    /// [`held`](Self::held), with `build` handed the terms of small values
    /// the store it builds in holds.
    pub(crate) fn held_over(
        &mut self,
        cell: &TermCell,
        holding: Holding,
        build: impl FnOnce(&mut TermStore, &mut Letters) -> TermId,
    ) -> Result<Entered, SessionError> {
        let keeping = match holding {
            Holding::Application => return self.fresh_over(build),
            Holding::Session => Keeping::ForTheSession,
            Holding::Step => Keeping::ForTheStep(self.step),
        };
        if let Some(root) = cell.root(self.session, self.step) {
            return Ok(Entered { root, passing: Passing::Root });
        }
        let root = match keeping {
            Keeping::ForTheSession => {
                let term = build(self.library.store_mut(), self.library_letters);
                let root = self.session.enter(self.library.store(), term)?;
                cell.hold_for_the_session(root);
                root
            }
            Keeping::ForTheStep(step) => {
                let term = build(self.scratch, self.scratch_letters);
                let root = self.session.enter(self.scratch, term)?;
                self.stepped.hold(cell, step, root);
                root
            }
        };
        Ok(Entered { root, passing: Passing::Root })
    }

    /// The root `cell` holds in this session, or the definition `name`
    /// applied to the root of a value, which [`held`](Self::held) gives
    /// with the value's cell, `holding.value` and `build`, and held in
    /// `cell` as `holding.applied` says: a cell a native definition makes
    /// for one step does not keep a root alive past it, and an application
    /// made for one application alone is not kept.
    pub(crate) fn applied(
        &mut self,
        name: &'static str,
        cell: &TermCell,
        value: &TermCell,
        holding: Applying,
        build: impl FnOnce(&mut TermStore) -> TermId,
    ) -> Result<Entered, SessionError> {
        self.applied_over(name, cell, value, holding, |store, _| build(store))
    }

    /// [`applied`](Self::applied), with `build` handed the terms of small
    /// values the store it builds in holds.
    pub(crate) fn applied_over(
        &mut self,
        name: &'static str,
        cell: &TermCell,
        value: &TermCell,
        holding: Applying,
        build: impl FnOnce(&mut TermStore, &mut Letters) -> TermId,
    ) -> Result<Entered, SessionError> {
        if holding.applied != Holding::Application
            && let Some(root) = cell.root(self.session, self.step)
        {
            return Ok(Entered { root, passing: Passing::Root });
        }
        let value = self.held_over(value, holding.value, build)?.root;
        let definition = *self
            .definitions
            .get(name)
            .unwrap_or_else(|| panic!("the root of `{name}` was entered before its arguments"));
        let root = self.session.apply(definition, &[value])?;
        match holding.applied {
            Holding::Application => {
                self.transient.push(root);
                return Ok(Entered { root, passing: Passing::Entered });
            }
            Holding::Step => self.stepped.hold(cell, self.step, root),
            Holding::Session => cell.hold_for_the_session(root),
        }
        Ok(Entered { root, passing: Passing::Made })
    }
}
