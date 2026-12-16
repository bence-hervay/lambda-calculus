//! A run of the library's components: the [`Staged`] evaluator applying
//! them as a policy says, and the [journal] and the
//! [ledger](crate::evidence::Ledger) observing the same run.
//!
//! A [`Runner`] runs a [`Pass`], the library's Llama on integers or the
//! float pass on the library's binary32 components: every step of the
//! model by its `step_with`, the next token of the integer pass chosen by
//! the library's `model_llama_choose` or `sample_logits`, a text encoded and
//! decoded by its tokenizer's components, a vocabulary's or a whole
//! tokenizer's ([`RunTokenizer`]), all through one evaluator for the
//! whole run, so that what it has compiled is compiled once. What
//! each component is computed by is a [`ComponentPolicy`]: a [`Rule`] for
//! each component named, and one for the rest.
//!
//! The run's inputs, every call it was made with and what each gave
//! ([`RunInput`]), are kept with its journal, and a run with another
//! policy [replays](Runner::replay) them and checks it is the same run.
//!
//! A run that shows its text is [saved](saved) with its journal under a
//! key that digests its inputs and the program, so that a later process
//! finds it again instead of making it again.
//!
//! [`Staged`]: lambda_library::evaluation::Staged

mod inputs;
pub mod journal;
pub mod pages;
mod policy;
mod runner;
pub mod saved;
#[cfg(test)]
mod tests;
pub mod timelapse;
pub mod window;

use lambda_library::evaluation::{Application, Component, Observer, Output, Passed};

pub use self::inputs::{Chosen, ReplayError, ReplayProblem, RunInput};
pub use self::policy::{ComponentPolicy, Rule, UnknownPolicy, UnknownRule};
pub use self::runner::{
    IntegerChoice, Pass, RunError, RunOptions, RunTokenizer, Runner, hold_pipeline, hold_vocabulary,
};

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
