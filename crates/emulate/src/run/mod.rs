//! A run of the library's components: the [`Staged`] evaluator applying
//! them as a policy says, and the [journal] and the
//! [ledger](crate::evidence::Ledger) observing the same run.
//!
//! A [`Runner`] runs the library's Llama on weights held in its library:
//! every step of the model by `step_with`, the next token chosen by the
//! library's `model_llama_choose` or `sample_logits`, a text encoded and
//! decoded by its tokenizer's components, all through one evaluator for
//! the whole run, so that what it has compiled is compiled once. What
//! each component is computed by is a [`ComponentPolicy`]: a [`Rule`] for
//! each component named, and one for the rest.
//!
//! [`Staged`]: lambda_library::evaluation::Staged

pub mod journal;
mod policy;
mod runner;
#[cfg(test)]
mod tests;

use lambda_library::evaluation::{Application, Component, Observer, Output, Passed};

pub use self::policy::{ComponentPolicy, Rule, UnknownPolicy, UnknownRule};
pub use self::runner::{Choice, RunError, RunOptions, Runner, hold_vocabulary};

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
