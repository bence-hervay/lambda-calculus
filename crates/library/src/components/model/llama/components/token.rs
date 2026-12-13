//! A token's row of the embedding, where a step begins, and the next token
//! drawn at random by the control family's sampler, where it ends.

use lambda_term::{NodeLimit, TermStore};

use crate::components::control::sample::{SamplingTable, TableTooLarge};
use crate::components::model::llama::types::EmbeddingRows;
use crate::evaluation::{Built, Component, Constant, Evaluator, Held, HeldName, HeldTerm, Passed};
use crate::number::{Integer, Natural};
use crate::typed::number::Binary;
use crate::typed::{Church, List, Pair, Signed, Trie};

/// `model_llama_embed table t`: row `t` of the embedding `table`, the
/// token a Church numeral, `index table t` with the empty row past the
/// end: the stream a step begins with, looked up by an application so
/// that it is the result of one.
pub struct Embed;

impl Component for Embed {
    const NAME: &'static str = "model_llama_embed";
    type Arguments = (Constant<EmbeddingRows>, Church);
    type Result = List<Signed>;

    fn native<E: Evaluator>(
        _: &mut E,
        (table, token): Passed<'_, Self>,
    ) -> Result<Vec<Integer>, E::Error> {
        let table = table.value();
        let row = usize::try_from(*token).ok().filter(|&token| token < table.len());
        Ok(row.map(|token| table.row(token)).unwrap_or_default())
    }
}

/// The term of a [`SamplingTable`]: its length and a trie from a distance
/// below the greatest logit to a weight.
pub type SamplingTerm = Pair<Binary, Trie<Binary>>;

/// A sampling table held under its name, with its term built once.
pub type HeldSamplingTable = HeldTerm<SamplingTable, SamplingTerm>;

/// `sample_logits table logits state`: the token drawn from `logits` by
/// the weights of `table`, and the state of the generator after, as
/// [`SamplingTable::draw`] draws them. The table's term is built once, by
/// [`Sample::hold`].
pub struct Sample;

impl Sample {
    /// `table` held as `name`, its term built in `store`.
    ///
    /// # Errors
    ///
    /// Fails with [`TableTooLarge`], having built nothing, if the term
    /// would add more than `limit` nodes.
    pub fn hold(
        name: HeldName,
        table: SamplingTable,
        store: &mut TermStore,
        limit: NodeLimit,
    ) -> Result<HeldSamplingTable, TableTooLarge> {
        let term = table.term(store, limit)?.term();
        Ok(HeldTerm::new(Held::new(name, table), term, store))
    }
}

impl Component for Sample {
    const NAME: &'static str = "sample_logits";
    type Arguments = (Built<SamplingTable, SamplingTerm>, List<Signed>, Binary);
    type Result = Pair<Binary, Binary>;

    fn native<E: Evaluator>(
        _: &mut E,
        (table, logits, state): Passed<'_, Self>,
    ) -> Result<(Natural, Natural), E::Error> {
        let drawn = table.value().draw(logits, state.clone());
        Ok((drawn.index, drawn.state))
    }
}
