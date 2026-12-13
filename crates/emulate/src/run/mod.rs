//! A run of the library's components: the [`Staged`] evaluator applying
//! them as a policy says, and the [journal] and the
//! [ledger](crate::evidence::Ledger) observing the same run.
//!
//! [`Staged`]: lambda_library::evaluation::Staged

pub mod journal;

use lambda_library::evaluation::{Application, Component, Observer, Output, Passed};

/// Two observers of one run, each told of every application: the journal
/// and the ledger, say.
#[derive(Debug, Default)]
pub struct Both<A, B> {
    /// The first told.
    pub first: A,
    /// The second told.
    pub second: B,
}

impl<A: Observer, B: Observer> Observer for Both<A, B> {
    fn entered<C: Component>(&mut self, application: &Application, arguments: &Passed<'_, C>) {
        self.first.entered::<C>(application, arguments);
        self.second.entered::<C>(application, arguments);
    }

    fn finished<C: Component>(&mut self, application: &Application, output: &Output<C>) {
        self.first.finished::<C>(application, output);
        self.second.finished::<C>(application, output);
    }
}
