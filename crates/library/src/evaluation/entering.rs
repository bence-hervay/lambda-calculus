//! Arguments entered into the session a staged evaluator reduces in: each
//! the root of a term entered, or a root held from before.

use std::collections::HashMap;

use lambda_reduce::{RootId, Session, SessionError};
use lambda_term::{TermId, TermStore};

use super::shared::{Keeping, SessionStamp, TermCell};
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
    /// binding, and what its runs forced.
    Root,
}

/// How each argument of an application reached its reduction, in order.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Passings {
    count: u8,
    roots: u8,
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
        let roots = passings
            .iter()
            .enumerate()
            .filter(|(_, passing)| **passing == Passing::Root)
            .fold(0_u8, |roots, (index, _)| roots | (1 << index));
        Self { count: passings.len() as u8, roots }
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
        } else if self.roots & (1 << index) == 0 {
            Some(Passing::Entered)
        } else {
            Some(Passing::Root)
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

/// What entering the arguments of one application needs: the library
/// whose store their terms are built in, the session, the roots of the
/// definitions they apply, and the roots to release after the application
/// and at the end of the step.
pub struct Entering<'a> {
    pub(crate) library: &'a mut Library,
    pub(crate) session: &'a mut Session,
    /// The root of every definition entered, by name.
    pub(crate) definitions: &'a HashMap<&'static str, RootId>,
    pub(crate) stamp: SessionStamp,
    pub(crate) step: u64,
    /// Roots that only this application uses.
    pub(crate) transient: &'a mut Vec<RootId>,
    /// Roots held until the end of the step.
    pub(crate) stepped: &'a mut Vec<RootId>,
}

impl Entering<'_> {
    /// The store terms are built in.
    pub(crate) fn store(&mut self) -> &mut TermStore {
        self.library.store_mut()
    }

    /// `term` entered as a root that only this application uses.
    pub(crate) fn transient(&mut self, term: TermId) -> Result<Entered, SessionError> {
        let root = self.session.enter(self.library.store(), term)?;
        self.transient.push(root);
        Ok(Entered { root, passing: Passing::Entered })
    }

    /// The root `cell` holds in this session, or the term `build` gives
    /// entered and held in it, for the session's life if `for_the_session`
    /// and to the end of the step otherwise.
    pub(crate) fn held(
        &mut self,
        cell: &TermCell,
        for_the_session: bool,
        build: impl FnOnce(&mut TermStore) -> TermId,
    ) -> Result<Entered, SessionError> {
        if let Some(root) = cell.root(self.stamp, self.step) {
            return Ok(Entered { root, passing: Passing::Root });
        }
        let term = build(self.library.store_mut());
        let root = self.session.enter(self.library.store(), term)?;
        self.keep(cell, for_the_session, root);
        Ok(Entered { root, passing: Passing::Root })
    }

    /// The root `cell` holds in this session, or the definition `name`
    /// applied to the root of a value, which [`held`](Self::held) gives
    /// with the value's cell, `for_the_session` and `build`, held to the
    /// end of the step: a cell a native definition makes for one step does
    /// not keep a root alive past it.
    pub(crate) fn prepared(
        &mut self,
        name: &'static str,
        cell: &TermCell,
        value: &TermCell,
        for_the_session: bool,
        build: impl FnOnce(&mut TermStore) -> TermId,
    ) -> Result<Entered, SessionError> {
        if let Some(root) = cell.root(self.stamp, self.step) {
            return Ok(Entered { root, passing: Passing::Root });
        }
        let value = self.held(value, for_the_session, build)?.root;
        let definition = *self
            .definitions
            .get(name)
            .unwrap_or_else(|| panic!("the root of `{name}` was entered before its arguments"));
        let root = self.session.apply(definition, &[value])?;
        self.keep(cell, false, root);
        Ok(Entered { root, passing: Passing::Root })
    }

    /// Holds `root` in `cell`, for the session's life if `for_the_session`
    /// and to the end of the step otherwise.
    fn keep(&mut self, cell: &TermCell, for_the_session: bool, root: RootId) {
        let keeping = if for_the_session {
            Keeping::ForTheSession
        } else {
            self.stepped.push(root);
            Keeping::ForTheStep(self.step)
        };
        cell.hold(self.stamp, keeping, root);
    }
}
