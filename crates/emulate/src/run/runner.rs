//! A run of a forward pass on the library: its steps, the choice of each
//! next token and the text around them, every application staged by one
//! policy and observed by the journal and the ledger.

use std::fmt;
use std::rc::Rc;

use lambda_library::components::model::llama::components::{Choose, HeldSamplingTable, Sample};
use lambda_library::components::model::llama::{ForwardError, ModelForward, StepError};
use lambda_library::components::text::pipeline::{self, HeldPipeline, Pipeline};
use lambda_library::components::text::token::{self, HeldVocabulary, TooManyNodes, Vocabulary};
use lambda_library::evaluation::{Evaluator, HeldName, Policy, Staged, StagedError};
use lambda_library::number::Natural;
use lambda_library::{Integer, Library};
use lambda_reduce::{
    CollectionPolicy, CompactionPolicy, Fuel, MachineMetrics, MachineOptions, SessionOptions,
    SessionSize,
};
use lambda_syntax::graph::ByteLimit;
use lambda_term::NodeLimit;

use super::Both;
use super::inputs::{Chosen, ReplayError, ReplayProblem, RunInput};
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
    /// The run holds no tokenizer to encode or decode with.
    NoTokenizer,
    /// The bytes to encode are no UTF-8 text, which a whole tokenizer
    /// takes.
    NotText {
        /// The length of their longest prefix that is UTF-8.
        valid_up_to: usize,
    },
    /// The pass's scores have no component to choose a token from them.
    NoChoice,
}

impl fmt::Display for RunError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Forward(error) => error.fmt(formatter),
            Self::Staged(error) => error.fmt(formatter),
            Self::Journal(error) => error.fmt(formatter),
            Self::NoTokenizer => formatter.write_str("the run holds no tokenizer"),
            Self::NotText { valid_up_to } => write!(
                formatter,
                "the bytes to encode are no UTF-8 text past their first {valid_up_to}"
            ),
            Self::NoChoice => {
                formatter.write_str("the library has no component that chooses from these scores")
            }
        }
    }
}

impl std::error::Error for RunError {}

/// How the next token is chosen from integer scores.
pub enum IntegerChoice<'t> {
    /// The token of the first greatest logit, by `model_llama_choose`.
    Greatest,
    /// A token drawn by `sample_logits` with a table of weights, its term
    /// built once, and the state of the generator.
    Drawn {
        /// The table.
        table: &'t HeldSamplingTable,
        /// The generator's state before the next draw.
        state: Natural,
    },
}

impl fmt::Debug for IntegerChoice<'_> {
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
    /// The longest value the journal keeps, in bytes of its shorter
    /// encoding, as a tree or as its graph.
    pub value_limit: ByteLimit,
    /// When the run's session takes back what no root still reaches: what
    /// was entered for one application or one step, a row of a constant
    /// entered for each application among them.
    pub compaction: CompactionPolicy,
    /// When the machine of the run's session collects its heap: the whole
    /// heap only by default, or the young objects alone in a window between
    /// collections of the whole, which pays in products of large matrices.
    pub collection: CollectionPolicy,
}

impl RunOptions {
    /// No limit on a reduction but memory, values written in up to 2²⁶
    /// bytes, the session compacted by the machine's default policy, and
    /// its heap collected whole.
    pub const DEFAULT: Self = Self {
        fuel: Fuel::UNLIMITED,
        value_limit: ByteLimit::DEFAULT,
        compaction: CompactionPolicy::DEFAULT,
        collection: CollectionPolicy::DEFAULT,
    };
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
    token::hold(name, vocabulary, library.store_mut(), limit)
}

/// The tokenizer `pipeline` held as `name` for a run on `library`, its
/// term built once.
///
/// # Errors
///
/// Fails, having built nothing, if the term would take more than `limit`
/// nodes.
pub fn hold_pipeline(
    library: &mut Library,
    name: HeldName,
    pipeline: Rc<Pipeline>,
    limit: NodeLimit,
) -> Result<HeldPipeline, TooManyNodes> {
    pipeline::hold(name, pipeline, library.store_mut(), limit)
}

/// What a run encodes text and decodes tokens with, held in its library.
#[derive(Clone, Copy)]
pub enum RunTokenizer<'l> {
    /// A vocabulary alone, applied as `token_encode` to the bytes and as
    /// `token_decode` to the tokens, the caller framing both: llama2.c's
    /// tokenizer.
    Vocabulary(&'l HeldVocabulary),
    /// A whole tokenizer, its special tokens, its split and its
    /// vocabulary, applied as `pipeline_encode` to a text and as
    /// `pipeline_decode` to the tokens: a `tokenizer.json` of Hugging
    /// Face's.
    Pipeline(&'l HeldPipeline),
}

impl fmt::Debug for RunTokenizer<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Vocabulary(held) => {
                formatter.debug_tuple("Vocabulary").field(held.name()).finish()
            }
            Self::Pipeline(held) => formatter.debug_tuple("Pipeline").field(held.name()).finish(),
        }
    }
}

/// A forward pass a run steps through its evaluator: the library's
/// Llama on integers, or the float pass on the library's binary32
/// components.
pub trait Pass {
    /// A token's score.
    type Score: Clone + PartialEq;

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

    /// The token `choice` picks from `scores` through `evaluator`, a drawn
    /// one moving its generator on, if the library has a component that
    /// chooses from these scores.
    ///
    /// # Errors
    ///
    /// Fails with the evaluator's error if the application fails.
    fn choose_with<E: Evaluator>(
        evaluator: &mut E,
        scores: &[Self::Score],
        choice: &mut IntegerChoice<'_>,
    ) -> Option<Result<TokenId, E::Error>> {
        let _ = (evaluator, scores, choice);
        None
    }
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

    /// By `model_llama_choose`, or drawn by `sample_logits`.
    fn choose_with<E: Evaluator>(
        evaluator: &mut E,
        scores: &[Integer],
        choice: &mut IntegerChoice<'_>,
    ) -> Option<Result<TokenId, E::Error>> {
        let logits = scores.to_vec();
        Some(match choice {
            IntegerChoice::Greatest => evaluator.apply::<Choose>((&logits,)),
            IntegerChoice::Drawn { table, state } => {
                evaluator.apply::<Sample>((table, &logits, state)).map(|(index, next)| {
                    *state = next;
                    usize::try_from(&index)
                        .ok()
                        .and_then(TokenId::from_index)
                        .expect("a drawn token is a token of the logits")
                })
            }
        })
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
pub struct Runner<'l, P, F: Pass> {
    staged: Staged<'l, P, Both<Journal, Ledger>>,
    pass: F,
    tokenizer: Option<RunTokenizer<'l>>,
    /// The first application that failed, for the ledger.
    failed: Option<StagedError>,
    /// Every call so far that gave what it was asked for.
    inputs: Vec<RunInput>,
    /// The scores of the last step.
    last_scores: Option<Vec<F::Score>>,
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
    /// by `tokenizer` if there is one, held in `library`.
    pub fn new(
        library: &'l mut Library,
        pass: F,
        tokenizer: Option<RunTokenizer<'l>>,
        policy: P,
        options: RunOptions,
    ) -> Self {
        let observers = Both { first: Journal::new(options.value_limit), second: Ledger::new() };
        Self {
            staged: Staged::with_observer(library, policy, observers, options.fuel).in_session(
                SessionOptions {
                    machine: MachineOptions {
                        collection: options.collection,
                        ..MachineOptions::DEFAULT
                    },
                    compaction: options.compaction,
                },
            ),
            pass,
            tokenizer,
            failed: None,
            inputs: Vec::new(),
            last_scores: None,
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

    /// What the run's session holds now.
    #[must_use]
    pub fn session_size(&self) -> SessionSize {
        self.staged.session_size()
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

    /// The calls so far that gave what they were asked for, and what each
    /// gave: the run's inputs, which [`finish`](Self::finish) keeps with
    /// the journal.
    #[must_use]
    pub fn inputs(&self) -> &[RunInput] {
        &self.inputs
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
        self.inputs.push(RunInput::Step { token });
        self.last_scores = Some(logits.clone());
        Ok(logits)
    }

    /// The tokens of `bytes`, by the run's tokenizer: a text, if it is a
    /// whole tokenizer.
    ///
    /// # Errors
    ///
    /// Fails if the run holds no tokenizer, if it holds a whole one and
    /// the bytes are no UTF-8 text, or if the application fails or cannot
    /// be recorded.
    pub fn encode(&mut self, bytes: &[u8]) -> Result<Vec<TokenId>, RunError> {
        let encoded = match self.tokenizer.ok_or(RunError::NoTokenizer)? {
            RunTokenizer::Vocabulary(vocabulary) => {
                self.staged.apply::<token::Encode>((vocabulary, &bytes.to_vec()))
            }
            RunTokenizer::Pipeline(pipeline) => {
                let text = std::str::from_utf8(bytes)
                    .map_err(|error| RunError::NotText { valid_up_to: error.valid_up_to() })?;
                self.staged.apply::<pipeline::Encode>((pipeline, &text.to_owned()))
            }
        };
        let encoded = self.note(encoded)?;
        self.journal_failure()?;
        self.inputs.push(RunInput::Encode { bytes: bytes.to_vec(), tokens: encoded.clone() });
        Ok(encoded)
    }

    /// The bytes of `tokens`, by the run's tokenizer.
    ///
    /// # Errors
    ///
    /// Fails if the run holds no tokenizer, or the application fails or
    /// cannot be recorded.
    pub fn decode(&mut self, tokens: &[TokenId]) -> Result<Vec<u8>, RunError> {
        let decoded = match self.tokenizer.ok_or(RunError::NoTokenizer)? {
            RunTokenizer::Vocabulary(vocabulary) => {
                self.staged.apply::<token::Decode>((vocabulary, &tokens.to_vec()))
            }
            RunTokenizer::Pipeline(pipeline) => {
                self.staged.apply::<pipeline::Decode>((pipeline, &tokens.to_vec()))
            }
        };
        let decoded = self.note(decoded)?;
        self.journal_failure()?;
        self.inputs.push(RunInput::Decode { tokens: tokens.to_vec(), bytes: decoded.clone() });
        Ok(decoded)
    }

    /// Forgets every position, to start a new sequence; the journal goes
    /// on.
    pub fn reset(&mut self) {
        self.pass.reset();
        self.inputs.push(RunInput::Reset);
    }

    /// The next token after `scores`, chosen as `choice` says, a drawn one
    /// moving its generator on.
    ///
    /// # Errors
    ///
    /// Fails if the library has no component that chooses from the pass's
    /// scores, as for the float pass, or if the application fails or
    /// cannot be recorded.
    pub fn choose(
        &mut self,
        scores: &[F::Score],
        choice: &mut IntegerChoice<'_>,
    ) -> Result<TokenId, RunError> {
        let chosen = match choice {
            IntegerChoice::Greatest => Chosen::Greatest,
            IntegerChoice::Drawn { table, state } => {
                Chosen::Drawn { table: table.name().clone(), state: state.clone() }
            }
        };
        let from_last_step = self.last_scores.as_deref() == Some(scores);
        let token = F::choose_with(&mut self.staged, scores, choice).ok_or(RunError::NoChoice)?;
        let token = self.note(token)?;
        self.journal_failure()?;
        self.inputs.push(RunInput::Choose { chosen, from_last_step, token });
        Ok(token)
    }

    /// Makes the calls `inputs` records again, in order, with this run's
    /// policy, and checks that each gives what it gave: a run of the same
    /// inputs, whose journal can be unpacked where the first run's skipped
    /// an application. A drawn token is drawn with the table of `tables`
    /// that has the name the input records, from the state it records.
    ///
    /// # Errors
    ///
    /// Fails at the first input that fails or gives something else, that
    /// chose from scores the inputs do not keep, or that drew with a table
    /// not given.
    pub fn replay(
        &mut self,
        inputs: &[RunInput],
        tables: &[&HeldSamplingTable],
    ) -> Result<(), ReplayError> {
        for (index, input) in inputs.iter().enumerate() {
            let fail = |problem| ReplayError { input: index, problem };
            let run = |error| fail(ReplayProblem::Run(error));
            let same = |same: bool| if same { Ok(()) } else { Err(fail(ReplayProblem::Differs)) };
            match input {
                RunInput::Encode { bytes, tokens } => {
                    same(self.encode(bytes).map_err(run)? == *tokens)?;
                }
                RunInput::Step { token } => {
                    self.step(*token).map_err(run)?;
                }
                RunInput::Choose { chosen, from_last_step, token } => {
                    let scores = self
                        .last_scores
                        .clone()
                        .filter(|_| *from_last_step)
                        .ok_or_else(|| fail(ReplayProblem::ScoresNotKept))?;
                    let mut choice = match chosen {
                        Chosen::Greatest => IntegerChoice::Greatest,
                        Chosen::Drawn { table, state } => {
                            let held = tables.iter().find(|held| held.name() == table);
                            let held = held.ok_or_else(|| {
                                fail(ReplayProblem::NoTable { name: table.clone() })
                            })?;
                            IntegerChoice::Drawn { table: held, state: state.clone() }
                        }
                    };
                    same(self.choose(&scores, &mut choice).map_err(run)? == *token)?;
                }
                RunInput::Decode { tokens, bytes } => {
                    same(self.decode(tokens).map_err(run)? == *bytes)?;
                }
                RunInput::Reset => self.reset(),
            }
        }
        Ok(())
    }

    /// The journal, with the run's inputs, and the ledger of the run, the
    /// ledger told of the application that failed, if one did.
    #[must_use]
    pub fn finish(self) -> (Journal, Ledger) {
        let Both { first: mut journal, second: mut ledger } = self.staged.into_observer();
        if let Some(error) = &self.failed {
            ledger.record_error(error);
        }
        journal.set_inputs(self.inputs);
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
