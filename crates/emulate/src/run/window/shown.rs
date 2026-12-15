//! A run in a rolling window that shows its text: the prompt shown and
//! encoded by the library's components, then the model's loop that shows
//! every token it puts out, all applied through one staged evaluator, so
//! that the journal holds every stage from the prompt's bytes to the last
//! shown state.

use lambda_library::components::control::generate::{
    GenerateWindowDrawnShown, GenerateWindowShown, HeldArgument, HeldShow, ShownSampledGeneration,
    Sink,
};
use lambda_library::components::text::token::Encode;
use lambda_library::evaluation::{
    CarriedValue, Component, Evaluator, Policy, Staged, StagedError, TermCell,
};
use lambda_library::number::Natural;
use lambda_library::{Library, TermType};
use lambda_reduce::Fuel;
use lambda_syntax::graph::ByteLimit;

use super::{Drawing, Journaled, PassedConstants, PassedTable, Progress, WindowOptions};
use crate::model::TokenId;
use crate::run::journal::Journal;

/// A prompt as a run that shows its text takes it: its bytes, its tokens
/// or how they are found, and what is shown before the prompt.
#[derive(Clone, Copy, Debug)]
pub struct ShownPrompt<'p, V> {
    /// The bytes.
    pub bytes: &'p [u8],
    /// The tokens.
    pub tokens: PromptTokens<'p>,
    /// What is shown before them: an empty page.
    pub empty: &'p V,
}

/// How a run that shows its text finds its prompt's tokens.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PromptTokens<'p> {
    /// The show's vocabulary encodes the bytes after a space, after the
    /// token a text begins with, as llama2c encodes a prompt, by an
    /// application of `token_encode`; an empty prompt is that token alone.
    Spaced {
        /// The token a text begins with.
        begin: TokenId,
    },
    /// Found already, by a tokenizer the run does not apply, such as a
    /// whole tokenizer, whose special tokens and pieces are found natively.
    Given(&'p [TokenId]),
}

/// What a staged run that shows its text gave.
#[derive(Debug)]
pub struct ShownRun<V> {
    /// The prompt's tokens, the beginning first.
    pub prompt: Vec<TokenId>,
    /// The tokens it put out.
    pub tokens: Vec<TokenId>,
    /// What is shown at the end: the prompt, then every token.
    pub shown: V,
    /// The model's steps it took.
    pub steps: u64,
    /// The journal of every application.
    pub journal: Journal,
}

/// The run of `G`'s loop that shows its text on the sink `K`, applied
/// once through a staged evaluator with `policy`: first the sink's append
/// shows the prompt's bytes on what is shown before it, then the
/// prompt's tokens are found as [`PromptTokens`] says, and the loop puts
/// out the tokens and shows each, chosen or drawn as `drawing` says. Every one of
/// these is an application of the journal, reduced, native, compared or
/// descended into as the policy says; `progress` is told every step and
/// every token picked.
///
/// # Errors
///
/// Fails where an application fails.
///
/// # Panics
///
/// Panics if a roll would keep `width` tokens or more.
pub fn shown<'a, G: ShownSampledGeneration, K: Sink>(
    library: &mut Library,
    (constants, show): (PassedConstants<'a, G>, &HeldShow<K>),
    prompt: ShownPrompt<'_, <K::State as TermType>::Value>,
    options: WindowOptions,
    drawing: Drawing<PassedTable<'a, G>>,
    policy: impl Policy,
    progress: impl FnMut(Progress),
) -> Result<ShownRun<<K::State as TermType>::Value>, StagedError> {
    let journal = Journal::new(ByteLimit::DEFAULT);
    let step = <G::Step as Component>::NAME;
    let picks = [<G::Choice as Component>::NAME, <G::Draw as Component>::NAME];
    let observer = Journaled { journal, step, picks, steps: 0, progress, ledger: None };
    let mut run = Staged::with_observer(library, policy, observer, Fuel::UNLIMITED);
    let bytes = prompt.bytes.to_vec();
    let nothing_carried = TermCell::new();
    let empty = CarriedValue::new(prompt.empty, &nothing_carried);
    let first = run.apply::<K::Append>((show.held(), empty, &bytes))?;
    let tokens = match prompt.tokens {
        PromptTokens::Spaced { begin } if bytes.is_empty() => vec![begin],
        PromptTokens::Spaced { begin } => {
            let spaced = [b" ", prompt.bytes].concat();
            let encoded = run.apply::<Encode>((show.vocabulary(), &spaced))?;
            std::iter::once(begin).chain(encoded).collect()
        }
        PromptTokens::Given(tokens) => tokens.to_vec(),
    };
    let (count, end) = (Natural::from(options.count), options.end);
    let size = (Natural::from(options.width), Natural::from(options.keep));
    let (generated, shown) = match drawing {
        Drawing::Greatest => {
            let constants = <G::Constants as HeldArgument>::again(&constants);
            run.apply::<GenerateWindowShown<G, K>>((
                constants, show, &first, &count, &end, &size, &tokens,
            ))?
        }
        Drawing::Drawn { table, seed } => {
            let constants = <G::Constants as HeldArgument>::again(&constants);
            let table = <G::Table as HeldArgument>::again(&table);
            let from = (Natural::from(seed), first);
            run.apply::<GenerateWindowDrawnShown<G, K>>((
                constants, table, show, &from, &count, &end, &size, &tokens,
            ))?
        }
    };
    let Journaled { journal, steps, .. } = run.into_observer();
    Ok(ShownRun { prompt: tokens, tokens: generated, shown, steps, journal })
}
