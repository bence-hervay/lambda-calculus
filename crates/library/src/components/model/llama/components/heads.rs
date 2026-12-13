//! A vector cut into the vectors of its heads, and the heads' vectors
//! joined again: applications of their own, so that every value a step
//! passes is the result of an application or a constant, never a native
//! slice of one.

use crate::evaluation::{Component, Evaluator, Passed, Shared};
use crate::number::Integer;
use crate::typed::{Church, List, Signed};

/// `model_llama_slice s c x`: the `c` entries of `x` from the `s`th on,
/// `take c (drop s x)`, both counts Church numerals: the vector of one
/// head, of the query, the key or the value. Fewer if `x` ends sooner.
/// `x` is [`Shared`], since every head of it is cut from the same term.
pub struct Slice;

impl Component for Slice {
    const NAME: &'static str = "model_llama_slice";
    type Arguments = (Church, Church, Shared<List<Signed>>);
    type Result = List<Signed>;

    fn native<E: Evaluator>(
        _: &mut E,
        (start, count, x): Passed<'_, Self>,
    ) -> Result<Vec<Integer>, E::Error> {
        let start = usize::try_from(*start).unwrap_or(usize::MAX);
        let count = usize::try_from(*count).unwrap_or(usize::MAX);
        Ok(x.iter().skip(start).take(count).cloned().collect())
    }
}

/// `append a b`: the entries of `a` followed by those of `b`, the list
/// family's own: what the heads of a block receive, joined into the input
/// of its output matrix.
pub struct Append;

impl Component for Append {
    const NAME: &'static str = "append";
    type Arguments = (List<Signed>, List<Signed>);
    type Result = List<Signed>;

    fn native<E: Evaluator>(
        _: &mut E,
        (front, back): Passed<'_, Self>,
    ) -> Result<Vec<Integer>, E::Error> {
        Ok(front.iter().chain(back).cloned().collect())
    }
}
