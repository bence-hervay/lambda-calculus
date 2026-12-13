//! A whole tokenizer as a term: its vocabulary, its splitter, its special
//! tokens and the token of its beginning.

use std::rc::Rc;

use lambda_term::{NodeLimit, TermStore};

use super::Pipeline;
use crate::components::text::split::{Automaton, Shared, build_splitter};
use crate::components::text::token::{TooManyNodes, build_vocabulary};
use crate::encoding::build::{Count, DataBuilder, Nodes};
use crate::reference::Specified;
use crate::typed::{TextTokenizer, Typed};

impl Pipeline {
    /// An upper bound on the nodes that [`pipeline_term`] adds to a store,
    /// counted without making any: the count of the vocabulary's term,
    /// which is most of it, the splitter's, the special tokens' and the
    /// beginning's.
    #[must_use]
    pub fn term_nodes(&self) -> usize {
        let mut count = Count(0);
        build(self, &mut count);
        count.0
    }
}

/// The term of `pipeline`, which the components of
/// [`pipeline`](super) read: the tuple `λt. t vocabulary splitter
/// special begin` of the term of its vocabulary
/// ([`vocabulary_term`](crate::components::text::token::vocabulary_term)),
/// the term of its splitter
/// ([`split_term`](crate::components::text::split::split_term)) and a
/// trie of byte strings of its special tokens, whose nodes are pairs of
/// `some token` or `none` and a trie from the next byte to `some node`,
/// or `none` for a byte that no special token goes on with; and `some
/// token` for the token of its beginning, or `none`. The size is
/// counted first ([`Pipeline::term_nodes`]) and checked against `limit`,
/// and only then is the term made.
///
/// # Errors
///
/// Fails with [`TooManyNodes`], having made nothing, if the upper bound on
/// the nodes the term adds is more than `limit`.
pub fn pipeline_term(
    pipeline: &Rc<Pipeline>,
    store: &mut TermStore,
    limit: NodeLimit,
) -> Result<Specified<TextTokenizer>, TooManyNodes> {
    let nodes = pipeline.term_nodes();
    if !limit.allows(nodes as u64) {
        return Err(TooManyNodes { nodes, limit });
    }
    let term = build(pipeline, store);
    Ok(Specified::new(Typed::assume(term), Rc::clone(pipeline)))
}

/// Makes the term of `pipeline` with `nodes`.
fn build<N: Nodes>(pipeline: &Pipeline, nodes: &mut N) -> N::Node {
    let vocabulary = build_vocabulary(pipeline.vocabulary(), nodes);
    let splitter = build_splitter(Automaton::get(), pipeline.split(), nodes);
    let special = {
        let mut shared = Shared::new(DataBuilder::new(nodes));
        let mut entries: Vec<(&[u8], usize)> = Vec::new();
        for (text, token) in pipeline.special().tokens() {
            let numeral = shared.data.numeral(u64::from(token.get()));
            entries.push((text.as_bytes(), shared.adopt(numeral)));
        }
        entries.sort_unstable();
        let root = shared.byte_strings(&entries);
        shared.made[root]
    };
    let mut data = DataBuilder::new(nodes);
    let begin = match pipeline.begin() {
        Some(token) => {
            let numeral = data.numeral(u64::from(token.get()));
            data.some(numeral)
        }
        None => data.none,
    };
    let body = data.apply(data.variables[0], &[vocabulary, splitter, special, begin]);
    data.nodes.abs(body)
}
