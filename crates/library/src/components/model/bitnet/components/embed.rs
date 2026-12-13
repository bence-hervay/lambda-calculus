//! A token's row of the embedding, where a step begins.

use crate::components::float::components::Widen;
use crate::components::model::bitnet::embedding::Embedding;
use crate::components::model::bitnet::types::BfloatRows;
use crate::evaluation::{Component, Constant, Evaluator, Passed};
use crate::number::Floating;
use crate::typed::{Church, FloatFormat, List};

/// `model_bitnet_embed format table t`: row `t` of the embedding `table`,
/// every number widened from bfloat16 into the format, a [`Widen`]; the
/// empty row past the end.
pub struct Embed<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Embed<P, W> {
    const NAME: &'static str = "model_bitnet_embed";
    type Arguments = (FloatFormat<P, W>, Constant<BfloatRows>, Church);
    type Result = List<crate::typed::Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), table, token): Passed<'_, Self>,
    ) -> Result<Vec<Floating<P, W>>, E::Error> {
        let table: &Embedding = table.value();
        let Some(token) = usize::try_from(*token).ok().filter(|&token| token < table.rows()) else {
            return Ok(Vec::new());
        };
        table
            .row(token)
            .iter()
            .map(|x| evaluator.apply::<Widen<8, 8, P, W>>((&(), &(), x)))
            .collect()
    }
}
