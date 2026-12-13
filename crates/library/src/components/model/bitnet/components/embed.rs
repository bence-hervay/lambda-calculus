//! A token's row of the embedding, where a step begins: the row looked
//! up, and widened into the format.

use crate::components::float::components::Widen;
use crate::components::model::bitnet::embedding::{Bfloat16, Embedding};
use crate::components::model::bitnet::types::BfloatRows;
use crate::evaluation::{Component, Constant, Evaluator, Passed};
use crate::number::Floating;
use crate::typed::{Church, Float, FloatFormat, List};

/// `model_llama_embed table t`: row `t` of the embedding `table`, `index
/// table t` with the empty row past the end. It is the Llama's lookup,
/// the same definition, which is written for no kind of number: the
/// selection of a row is an application of its own, which a journal
/// records and rebuilds as a term, whether a run reduces it or computes
/// it natively.
pub struct Lookup;

impl Component for Lookup {
    const NAME: &'static str = "model_llama_embed";
    type Arguments = (Constant<BfloatRows>, Church);
    type Result = List<Float<8, 8>>;

    fn native<E: Evaluator>(
        _: &mut E,
        (table, token): Passed<'_, Self>,
    ) -> Result<Vec<Bfloat16>, E::Error> {
        let table: &Embedding = table.value();
        Ok(usize::try_from(*token)
            .ok()
            .filter(|&token| token < table.rows())
            .map_or_else(Vec::new, |token| table.row(token)))
    }
}

/// `model_bitnet_embed format row`: a token's row of the embedding, its
/// [`Lookup`], every number widened from bfloat16 into the format, a
/// [`Widen`].
pub struct Embed<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Embed<P, W> {
    const NAME: &'static str = "model_bitnet_embed";
    type Arguments = (FloatFormat<P, W>, List<Float<8, 8>>);
    type Result = List<Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), row): Passed<'_, Self>,
    ) -> Result<Vec<Floating<P, W>>, E::Error> {
        row.iter().map(|x| evaluator.apply::<Widen<8, 8, P, W>>((&(), &(), x))).collect()
    }
}
