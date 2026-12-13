//! A run of a forward pass on the library: its steps, the choice of each
//! next token and the text around them, every application staged by one
//! policy and observed by the journal and the ledger.

use std::fmt;
use std::rc::Rc;

use lambda_library::components::model::llama::components::{Choose, HeldSamplingTable, Sample};
use lambda_library::components::model::llama::{ForwardError, ModelForward, StepError};
use lambda_library::components::text::token::{
    Decode, Encode, HeldVocabulary, TooManyNodes, Vocabulary, hold,
};
use lambda_library::evaluation::{Evaluator, HeldName, Policy, Staged, StagedError};
use lambda_library::number::Natural;
use lambda_library::{Integer, Library};
use lambda_reduce::{Fuel, MachineMetrics};
use lambda_syntax::blc::BitLimit;
use lambda_term::NodeLimit;

use super::Both;
use super::journal::{Journal, RecordError};
use crate::evidence::Ledger;
use crate::float::FloatComponentForward;
use crate::model::{Position, TokenId};

/// Why a run stopped.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum RunError {
    /// The token is past the vocabulary, or the context is full.
    Forward(ForwardError),
    /// An application could not be computed: its reduction failed, or
    /// disagreed with its native definition.
    Staged(StagedError),
    /// The journal could not record an application.
    Journal(RecordError),
    /// The run holds no vocabulary to encode or decode with.
    NoVocabulary,
}

impl fmt::Display for RunError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Forward(error) => error.fmt(formatter),
            Self::Staged(error) => error.fmt(formatter),
            Self::Journal(error) => error.fmt(formatter),
            Self::NoVocabulary => formatter.write_str("the run holds no vocabulary"),
        }
    }
}

impl std::error::Error for RunError {}

/// How the next token is chosen.
pub enum IntegerChoice {
    /// The token of the first greatest logit, by `model_llama_choose`.
    Greatest,
    /// A token drawn by `sample_logits` with a table of weights, its term
    /// built once, and the state of the generator.
    Drawn {
        /// The table.
        table: HeldSamplingTable,
        /// The generator's state before the next draw.
        state: Natural,
    },
}

impl fmt::Debug for IntegerChoice {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Greatest => formatter.write_str("Greatest"),
            Self::Drawn { table, state } => formatter
                .debug_struct("Drawn")
                .field("table", table.name())
                .field("state", state)
                .finish(),
        }
    }
}

/// The choices of a run fixed when it starts.
#[derive(Clone, Copy, Debug)]
pub struct RunOptions {
    /// The fuel of each reduction.
    pub fuel: Fuel,
    /// The longest value the journal keeps, in bits.
    pub value_limit: BitLimit,
}

impl RunOptions {
    /// No limit on a reduction but memory, and values of up to 2²⁹ bits.
    pub const DEFAULT: Self = Self { fuel: Fuel::UNLIMITED, value_limit: BitLimit::DEFAULT };
}

impl Default for RunOptions {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The vocabulary `vocabulary` held as `name` for a run on `library`, its
/// term built once.
///
/// # Errors
///
/// Fails, having built nothing, if the term would take more than `limit`
/// nodes.
pub fn hold_vocabulary(
    library: &mut Library,
    name: HeldName,
    vocabulary: Rc<Vocabulary>,
    limit: NodeLimit,
) -> Result<HeldVocabulary, TooManyNodes> {
    hold(name, vocabulary, library.store_mut(), limit)
}

/// A forward pass a run steps through its evaluator: the library's
/// Llama on integers, or the float pass on the library's binary32
/// components.
pub trait Pass {
    /// A token's score.
    type Score;

    /// The position the next step computes.
    fn position(&self) -> usize;

    /// Forgets every position, to start a new sequence.
    fn reset(&mut self);

    /// Computes the next position with `token` at it through `evaluator`,
    /// and gives every token's score for the position after.
    ///
    /// # Errors
    ///
    /// Fails if the token is past the vocabulary or the context is full,
    /// and with the evaluator's error if an application fails.
    fn step_with<E: Evaluator>(
        &mut self,
        evaluator: &mut E,
        token: TokenId,
    ) -> Result<Vec<Self::Score>, StepError<E::Error>>;
}

impl Pass for ModelForward<'_> {
    type Score = Integer;

    fn position(&self) -> usize {
        ModelForward::position(self)
    }

    fn reset(&mut self) {
        ModelForward::reset(self);
    }

    fn step_with<E: Evaluator>(
        &mut self,
        evaluator: &mut E,
        token: TokenId,
    ) -> Result<Vec<Integer>, StepError<E::Error>> {
        ModelForward::step_with(self, evaluator, token)
    }
}

impl Pass for FloatComponentForward<'_, '_> {
    type Score = f32;

    fn position(&self) -> usize {
        FloatComponentForward::position(self)
    }

    fn reset(&mut self) {
        FloatComponentForward::reset(self);
    }

    fn step_with<E: Evaluator>(
        &mut self,
        evaluator: &mut E,
        token: TokenId,
    ) -> Result<Vec<f32>, StepError<E::Error>> {
        FloatComponentForward::step_with(self, evaluator, token)
    }
}

/// A run of a [`Pass`] on the library: one [`Staged`] evaluator for its
/// whole life, so that what its normalizer has compiled, the held
/// matrices first, is compiled once; the journal and the ledger told of
/// every application, each knowing the position it belongs to.
pub struct Runner<'l, P, F> {
    staged: Staged<'l, P, Both<Journal, Ledger>>,
    pass: F,
    vocabulary: Option<&'l HeldVocabulary>,
    /// The first application that failed, for the ledger.
    failed: Option<StagedError>,
}

impl<P: Policy, F: Pass> fmt::Debug for Runner<'_, P, F> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Runner")
            .field("position", &self.pass.position())
            .field("entries", &self.staged.observer().first.len())
            .finish_non_exhaustive()
    }
}

impl<'l, P: Policy, F: Pass> Runner<'l, P, F> {
    /// A run of `pass` on `library` with `policy`, encoding and decoding
    /// by `vocabulary` if there is one, held in `library`.
    pub fn new(
        library: &'l mut Library,
        pass: F,
        vocabulary: Option<&'l HeldVocabulary>,
        policy: P,
        options: RunOptions,
    ) -> Self {
        let observers = Both { first: Journal::new(options.value_limit), second: Ledger::new() };
        Self {
            staged: Staged::with_observer(library, policy, observers, options.fuel),
            pass,
            vocabulary,
            failed: None,
        }
    }

    /// The position the next step computes.
    #[must_use]
    pub fn position(&self) -> usize {
        self.pass.position()
    }

    /// What every reduction of the run has cost, in the one session of
    /// the machine the run reduces in: what the run's term costs, less one
    /// beta-step a binding.
    #[must_use]
    pub fn session_metrics(&self) -> &MachineMetrics {
        self.staged.session_metrics()
    }

    /// The journal so far.
    #[must_use]
    pub const fn journal(&self) -> &Journal {
        &self.staged.observer().first
    }

    /// The ledger so far.
    #[must_use]
    pub const fn ledger(&self) -> &Ledger {
        &self.staged.observer().second
    }

    /// Computes the next position with `token` at it, and gives every
    /// token's score for the position after.
    ///
    /// # Errors
    ///
    /// Fails if the token is past the vocabulary or the context is full,
    /// if an application fails, or if the journal cannot record one.
    pub fn step(&mut self, token: TokenId) -> Result<Vec<F::Score>, RunError> {
        let position =
            Position(u32::try_from(self.pass.position()).expect("a context within a u32"));
        let observers = self.staged.observer();
        observers.first.set_position(position);
        observers.second.set_position(position);
        let logits = self.pass.step_with(&mut self.staged, token).map_err(|error| match error {
            StepError::Forward(error) => RunError::Forward(error),
            StepError::Evaluation(error) => {
                self.failed.get_or_insert_with(|| error.clone());
                RunError::Staged(error)
            }
        })?;
        self.journal_failure()?;
        Ok(logits)
    }

    /// The tokens of `bytes`, by the run's vocabulary.
    ///
    /// # Errors
    ///
    /// Fails if the run holds no vocabulary, or the application fails or
    /// cannot be recorded.
    pub fn encode(&mut self, bytes: &[u8]) -> Result<Vec<TokenId>, RunError> {
        let vocabulary = self.vocabulary.ok_or(RunError::NoVocabulary)?;
        let encoded = self.staged.apply::<Encode>((vocabulary, &bytes.to_vec()));
        let encoded = self.note(encoded)?;
        self.journal_failure()?;
        Ok(encoded)
    }

    /// The bytes of `tokens`, by the run's vocabulary.
    ///
    /// # Errors
    ///
    /// Fails if the run holds no vocabulary, or the application fails or
    /// cannot be recorded.
    pub fn decode(&mut self, tokens: &[TokenId]) -> Result<Vec<u8>, RunError> {
        let vocabulary = self.vocabulary.ok_or(RunError::NoVocabulary)?;
        let decoded = self.staged.apply::<Decode>((vocabulary, &tokens.to_vec()));
        let decoded = self.note(decoded)?;
        self.journal_failure()?;
        Ok(decoded)
    }

    /// Forgets every position, to start a new sequence; the journal goes
    /// on.
    pub fn reset(&mut self) {
        self.pass.reset();
    }

    /// The journal and the ledger of the run, the ledger told of the
    /// application that failed, if one did.
    #[must_use]
    pub fn finish(self) -> (Journal, Ledger) {
        let Both { first: journal, second: mut ledger } = self.staged.into_observer();
        if let Some(error) = &self.failed {
            ledger.record_error(error);
        }
        (journal, ledger)
    }

    /// `result`, its failure kept for the ledger.
    fn note<T>(&mut self, result: Result<T, StagedError>) -> Result<T, RunError> {
        result.map_err(|error| {
            self.failed.get_or_insert_with(|| error.clone());
            RunError::Staged(error)
        })
    }

    /// The journal's failure, if it has one.
    fn journal_failure(&self) -> Result<(), RunError> {
        self.journal().failure().map_or(Ok(()), |failure| Err(RunError::Journal(failure.clone())))
    }
}

/// The choice of a token is a component on the integer scores alone: the
/// library has none on binary32 scores yet, so a float run chooses
/// natively.
impl<P: Policy, F: Pass<Score = Integer>> Runner<'_, P, F> {
    /// The next token after `logits`, chosen as `choice` says, a drawn
    /// one moving its generator on.
    ///
    /// # Errors
    ///
    /// Fails if the application fails or cannot be recorded.
    pub fn choose(
        &mut self,
        logits: &[Integer],
        choice: &mut IntegerChoice,
    ) -> Result<TokenId, RunError> {
        let logits = logits.to_vec();
        let chosen = match choice {
            IntegerChoice::Greatest => self.staged.apply::<Choose>((&logits,)),
            IntegerChoice::Drawn { table, state } => {
                self.staged.apply::<Sample>((table, &logits, state)).map(|(index, next)| {
                    *state = next;
                    usize::try_from(&index)
                        .ok()
                        .and_then(TokenId::from_index)
                        .expect("a drawn token is a token of the logits")
                })
            }
        };
        let chosen = self.note(chosen)?;
        self.journal_failure()?;
        Ok(chosen)
    }
}
