//! A token drawn at random from a step's scores, by the library's sampler
//! and a table the scores reach.

use std::fmt;

use lambda_term::{NodeLimit, TermStore};

use super::classify::{Scored, ScoredValue};
use crate::TokenId;
use crate::components::control::sample::{SamplingTable, TableTooLarge};
use crate::components::model::bitnet::classifier::Reach;
use crate::components::model::bitnet::model::ModelWeights;
use crate::components::model::llama::components::SamplingTerm;
use crate::evaluation::{Built, Component, Evaluator, Held, HeldName, HeldTerm, Passed};
use crate::number::Natural;
use crate::typed::Pair;
use crate::typed::number::Binary;

/// A [`SamplingTable`] made for logits of a number of bits after the
/// point, whose draws a model's candidates cover: made only by
/// [`DrawTable::new`], which refuses a table the model's
/// [`Reach`] is short of, so that a draw over the candidates is always
/// the draw over every token. It answers for the model it was made with
/// alone: a run that draws from another model's scores makes the table
/// again with that model's weights.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DrawTable {
    table: SamplingTable,
    logits: u32,
}

/// A table that a model's candidates do not cover, or that draws nothing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DrawError {
    /// The model's candidates reach fewer entries than the table has, or
    /// are read with logits of other bits.
    Reach {
        /// The reach of the model's candidates.
        model: Reach,
        /// The reach the table needs.
        table: Reach,
    },
    /// A table that gives the greatest logit no weight, which would draw
    /// nothing and give the first candidate.
    NoWeight,
}

impl fmt::Display for DrawError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reach { model, table } => write!(
                formatter,
                "a table of {} entries for logits of {} bits after the point; the model's \
                 candidates reach {} entries of logits of {} bits",
                table.entries, table.logits, model.entries, model.logits
            ),
            Self::NoWeight => {
                formatter.write_str("a table that gives the greatest logit no weight")
            }
        }
    }
}

impl std::error::Error for DrawError {}

impl DrawTable {
    /// `table`, made for logits of `logits` bits after the point, to draw
    /// from the scores of `weights`.
    ///
    /// # Errors
    ///
    /// Fails if the reach of the model's candidates does not cover the
    /// table, which would draw among the candidates otherwise than among
    /// every token, or if the table gives the greatest logit no weight.
    pub fn new<const P: usize, const W: usize>(
        table: SamplingTable,
        logits: u32,
        weights: &ModelWeights<P, W>,
    ) -> Result<Self, DrawError> {
        let model = weights.classifier().reach;
        if !model.covers(&table, logits) {
            return Err(DrawError::Reach { model, table: Reach::of(&table, logits) });
        }
        if table.entries().first().is_none_or(|&weight| weight == 0) {
            return Err(DrawError::NoWeight);
        }
        Ok(Self { table, logits })
    }

    /// The table.
    #[must_use]
    pub const fn table(&self) -> &SamplingTable {
        &self.table
    }

    /// The bits after the point of the logits it was made for.
    #[must_use]
    pub const fn logits(&self) -> u32 {
        self.logits
    }

    /// The table held as `name`, the term of its [`SamplingTable`] built
    /// in `store`: the store of the staged run that passes it to a
    /// [`Draw`].
    ///
    /// # Errors
    ///
    /// Fails with [`TableTooLarge`], having built nothing, if the term
    /// would add more than `limit` nodes.
    pub fn hold(
        self,
        name: HeldName,
        store: &mut TermStore,
        limit: NodeLimit,
    ) -> Result<HeldDrawTable, TableTooLarge> {
        let term = self.table.term(store, limit)?.term();
        Ok(HeldTerm::new(Held::new(name, self), term, store))
    }
}

/// A [`DrawTable`] held under its name, with the term of its
/// [`SamplingTable`] built once.
pub type HeldDrawTable = HeldTerm<DrawTable, SamplingTerm>;

/// The token of `tokens` at the index a draw gave.
///
/// # Panics
///
/// Panics if the index is past the tokens, which a draw among their
/// logits never gives.
fn token_at(tokens: &[TokenId], index: &Natural) -> Natural {
    let token = usize::try_from(index).ok().and_then(|index| tokens.get(index));
    Natural::from(u64::from(token.expect("a draw gives the index of a candidate").get()))
}

/// `model_bitnet_draw table scores state`: the candidate drawn from the
/// logits of `scores` by the weights of `table`, as `sample_logits`
/// draws an index ([`SamplingTable::draw`]), and the state of the
/// generator after. Over the candidates of a reach that covers the table
/// it is the draw over every token's logits: the same token and the same
/// state.
pub struct Draw<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Draw<P, W> {
    const NAME: &'static str = "model_bitnet_draw";
    type Arguments = (Built<DrawTable, SamplingTerm>, Scored<P, W>, Binary);
    type Result = Pair<Binary, Binary>;

    fn native<E: Evaluator>(
        _: &mut E,
        (table, (tokens, (_, logits)), state): Passed<'_, Self>,
    ) -> Result<(Natural, Natural), E::Error> {
        let drawn = table.value().table.draw(logits, state.clone());
        Ok((token_at(tokens, &drawn.index), drawn.state))
    }
}

/// The meaning of `model_bitnet_draw table scores state`, the table its
/// length and its trie, as `sample_logits` reads it.
///
/// # Errors
///
/// Fails where the trie's meaning does.
pub(in crate::components::model::bitnet) fn drawn_from<const P: usize, const W: usize>(
    table: &<SamplingTerm as crate::typed::TermType>::Value,
    (tokens, (_, logits)): &ScoredValue<P, W>,
    state: Natural,
) -> Result<(Natural, Natural), crate::reference::ReferenceOverflow> {
    let (index, after) = crate::components::control::sample::drawn_by(table, logits, state)?;
    Ok((token_at(tokens, &index), after))
}
