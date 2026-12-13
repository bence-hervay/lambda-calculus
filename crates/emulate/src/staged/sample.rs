//! The next token chosen from integer logits as a step: drawn at a
//! temperature by the library's `sample_logits` and a table of weights,
//! or the first greatest by `integer_vector_argmax`.

use lambda_library::components::control::random::MinimalStandard;
use lambda_library::components::control::sample::{SamplingTable, TableTooLarge};
use lambda_library::cost::NodeLimit;
use lambda_library::{
    Binary, Components, Function, Function3, Integer, Library, List, Natural, Pair, Signed, Trie,
    Typed,
};
use lambda_term::{TermId, TermStore};

use super::error::StagedError;
use super::report::Work;
use super::runner::Runner;
use super::step::Step;
use crate::journal::{ModelPart, RowRange, UnpackError, WeightSource, WeightsRef};
use crate::model::TokenId;

/// The term of a table: the pair of its length and its trie.
type Table = Pair<Binary, Trie<Binary>>;

/// `sample_logits`: a token drawn from logits by a table, and the state
/// of the generator after.
type SampleLogits = Function3<Table, List<Signed>, Binary, Pair<Binary, Binary>>;

/// How the next token is chosen.
#[derive(Clone, Debug)]
pub enum Sampling {
    /// The first token with the greatest logit.
    Greatest,
    /// A token drawn by this table of weights, which holds the
    /// temperature.
    Drawn(SamplingTable),
}

/// The choice of the next token as a step of [`Step::Sample`], the term
/// and the native reference one definition: the library's
/// `sample_logits` and [`SamplingTable::draw`], or `integer_vector_argmax`
/// and the first greatest logit. It keeps the generator's state from one
/// token to the next.
pub struct SampleSteps {
    choice: Choice,
    state: Natural,
}

/// The component of a choice, and its table.
enum Choice {
    Greatest { argmax: Typed<Function<List<Signed>, Binary>> },
    Drawn { table: SamplingTable, sample: Typed<SampleLogits>, limit: NodeLimit },
}

impl SampleSteps {
    /// Steps that choose by `sampling`, the generator seeded with `seed`
    /// as `random_seed` seeds it, with the components of `components`. A
    /// table's term is made in each step's store, and by
    /// [`WeightSource::weights`], if it takes no more nodes than `limit`.
    ///
    /// # Errors
    ///
    /// Fails, having made nothing, if the term of the table may take more
    /// nodes than `limit`.
    pub fn new(
        sampling: Sampling,
        seed: u64,
        components: &Components,
        limit: NodeLimit,
    ) -> Result<Self, TableTooLarge> {
        let choice = match sampling {
            // The argmax is one term for every length of vector; a list
            // of logits is written as a vector is.
            Sampling::Greatest => Choice::Greatest {
                argmax: Typed::assume(components.data.vector.integer_argmax::<1>().term().term()),
            },
            Sampling::Drawn(table) => {
                let nodes = table.term_nodes();
                if nodes > limit.get() {
                    return Err(TableTooLarge { nodes, limit });
                }
                Choice::Drawn { table, sample: components.control.sample.logits().term(), limit }
            }
        };
        let state = MinimalStandard::seeded(&Natural::from(seed)).state;
        Ok(Self { choice, state })
    }

    /// The state the generator is in.
    #[must_use]
    pub const fn state(&self) -> &Natural {
        &self.state
    }

    /// The table by reference: every distance it holds a weight for.
    fn table_reference(table: &SamplingTable) -> WeightsRef {
        WeightsRef { part: ModelPart::SamplingTable, rows: RowRange::first(table.entries().len()) }
    }

    /// The token chosen from `logits`, as a step of [`Step::Sample`].
    ///
    /// # Errors
    ///
    /// Fails where the step fails, and if the token drawn is past what a
    /// [`TokenId`] numbers.
    ///
    /// # Panics
    ///
    /// Panics if there are no logits.
    pub fn choose(
        &mut self,
        runner: &mut Runner,
        library: &Library,
        logits: &[i64],
    ) -> Result<TokenId, StagedError> {
        assert!(!logits.is_empty(), "a logit to choose from");
        let values: Vec<Integer> = logits.iter().map(|&logit| Integer::from(logit)).collect();
        let tokens = logits.len() as u64;
        let index = match &self.choice {
            Choice::Greatest { argmax } => {
                let argmax = *argmax;
                // A comparison a token.
                runner.run(
                    library,
                    Step::Sample,
                    Work::Operations(tokens),
                    |recipe| {
                        let argmax = recipe.component("integer_vector_argmax", argmax)?;
                        let logits = recipe.value::<List<Signed>>(&values)?;
                        Ok(recipe.apply(argmax, logits))
                    },
                    || Ok(first_greatest(logits)),
                )?
            }
            Choice::Drawn { table, sample, limit } => {
                let (sample, limit) = (*sample, *limit);
                let reference = Self::table_reference(table);
                let state = &self.state;
                // The greatest, a distance, a weight, a sum and a
                // comparison a token, and the draw.
                let (index, after) = runner.run(
                    library,
                    Step::Sample,
                    Work::Operations(5 * tokens + 1),
                    |recipe| {
                        let sample = recipe.component("sample_logits", sample)?;
                        let table = recipe.weights(reference, |building| {
                            let term = table.term(building.store, limit);
                            let term = term.unwrap_or_else(|_| unreachable!("measured when made"));
                            term.term()
                        });
                        let drawing = recipe.apply(sample, table);
                        let logits = recipe.argument(&drawing, &values)?;
                        let drawing = recipe.apply(drawing, logits);
                        let state = recipe.argument(&drawing, state)?;
                        Ok(recipe.apply(drawing, state))
                    },
                    || {
                        let drawn = table.draw(&values, state.clone());
                        Ok((drawn.index, drawn.state))
                    },
                )?;
                self.state = after;
                index
            }
        };
        u32::try_from(&index)
            .map(TokenId::new)
            .map_err(|_| StagedError::TooLarge { step: Step::Sample })
    }
}

/// The table, the one thing a draw reads that is not a value of the run.
impl WeightSource for SampleSteps {
    fn weights(&self, weights: WeightsRef, store: &mut TermStore) -> Result<TermId, UnpackError> {
        let Choice::Drawn { table, limit, .. } = &self.choice else {
            return Err(UnpackError::NoWeights { weights });
        };
        if weights != Self::table_reference(table) {
            return Err(UnpackError::NoWeights { weights });
        }
        match table.term(store, *limit) {
            Ok(term) => Ok(term.term().term()),
            Err(error) => Err(UnpackError::WeightsTooLarge {
                weights,
                nodes: error.nodes as u64,
                limit: error.limit,
            }),
        }
    }
}

/// The position of the first greatest of `logits`, which are not empty.
fn first_greatest(logits: &[i64]) -> Natural {
    let mut best = 0;
    for (position, &logit) in logits.iter().enumerate() {
        if logit > logits[best] {
            best = position;
        }
    }
    Natural::from(best as u64)
}
