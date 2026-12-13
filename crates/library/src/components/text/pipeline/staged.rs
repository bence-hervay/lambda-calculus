//! The pipeline in a staged run: the special tokens and the pieces found
//! natively, and every piece encoded by an application of [`Encode`].

use std::rc::Rc;

use lambda_term::{NodeLimit, TermStore};

use super::parts::{Pipeline, Segment};
use crate::components::text::token::{self, Decode, Encode, HeldVocabulary, TokenId, TooManyNodes};
use crate::evaluation::{Evaluator, HeldName};

impl Pipeline {
    /// The pipeline's vocabulary held as `name`, its term built in
    /// `store`: the store of the staged run that encodes with it.
    ///
    /// # Errors
    ///
    /// Fails with [`TooManyNodes`], having built nothing, if the term would
    /// add more than `limit` nodes.
    pub fn hold_vocabulary(
        &self,
        name: HeldName,
        store: &mut TermStore,
        limit: NodeLimit,
    ) -> Result<HeldVocabulary, TooManyNodes> {
        token::hold(name, Rc::clone(self.vocabulary()), store, limit)
    }

    /// The tokens of `text`, as [`encode`](Self::encode) gives them, with
    /// every piece encoded by an application of [`Encode`] through
    /// `evaluator`, which reduces it, computes it natively or compares the
    /// two, as its policy says. The token of the beginning, the special
    /// tokens and the pieces are found natively.
    ///
    /// # Errors
    ///
    /// Fails where the evaluator fails on an application.
    ///
    /// # Panics
    ///
    /// Panics if `vocabulary` holds another vocabulary than the
    /// pipeline's, as [`hold_vocabulary`](Self::hold_vocabulary) makes
    /// it.
    pub fn encode_with<E: Evaluator>(
        &self,
        evaluator: &mut E,
        vocabulary: &HeldVocabulary,
        text: &str,
    ) -> Result<Vec<TokenId>, E::Error> {
        self.check_held(vocabulary);
        let mut tokens: Vec<TokenId> = self.begin().into_iter().collect();
        for segment in self.segments(text) {
            match segment {
                Segment::Special(special) => tokens.push(special),
                Segment::Piece(bytes) => {
                    tokens.extend(evaluator.apply::<Encode>((vocabulary, &bytes.to_vec()))?);
                }
            }
        }
        Ok(tokens)
    }

    /// The bytes of `tokens` by one application of [`Decode`] through
    /// `evaluator`: nothing for a number that is no token, where
    /// [`decode`](Self::decode) rejects it.
    ///
    /// # Errors
    ///
    /// Fails where the evaluator fails on the application.
    ///
    /// # Panics
    ///
    /// Panics if `vocabulary` holds another vocabulary than the
    /// pipeline's.
    pub fn decode_with<E: Evaluator>(
        &self,
        evaluator: &mut E,
        vocabulary: &HeldVocabulary,
        tokens: &[TokenId],
    ) -> Result<Vec<u8>, E::Error> {
        self.check_held(vocabulary);
        evaluator.apply::<Decode>((vocabulary, &tokens.to_vec()))
    }

    /// Panics unless `vocabulary` holds the pipeline's vocabulary.
    fn check_held(&self, vocabulary: &HeldVocabulary) {
        assert!(
            Rc::ptr_eq(vocabulary.value(), self.vocabulary()),
            "the vocabulary held as `{}` is not the pipeline's",
            vocabulary.name()
        );
    }
}
