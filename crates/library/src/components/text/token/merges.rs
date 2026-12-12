//! Whether a list of merges agrees with a vocabulary's ranks.

use std::collections::HashMap;
use std::fmt;

use super::specification::{merged, start};
use super::{Entry, Rank, TokenId, Vocabulary};

/// One line of a merges list, such as a Hugging Face tokenizer has: two
/// texts that merge into the text of both, before every merge that comes
/// later in the list.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Merge {
    /// The bytes of the left text.
    pub left: Vec<u8>,
    /// The bytes of the right text.
    pub right: Vec<u8>,
}

/// How a merges list disagrees with a vocabulary's ranks.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum MergesError {
    /// A part of a merge, or the two parts together, is no text.
    NotAText {
        /// The position of the merge in the list.
        merge: usize,
        /// The bytes that are no text.
        bytes: Vec<u8>,
    },
    /// A merge makes a text whose rank is not after the rank of the text
    /// the merge before it makes. Since ranks grow down the list, no text
    /// is made twice, and no pair is named twice.
    OutOfOrder {
        /// The position of the merge in the list.
        merge: usize,
        /// The rank of the text it makes.
        rank: Rank,
        /// The rank of the text the merge before it makes.
        previous: Rank,
    },
    /// The text of a token is encoded into other tokens by the list, which
    /// merges the listed pair that comes first, than by the ranks, which
    /// merge any pair that makes a text, the one of least rank first.
    Disagrees {
        /// The token whose text was encoded.
        token: TokenId,
        /// The tokens the list makes of it.
        by_list: Vec<TokenId>,
        /// The tokens the ranks make of it.
        by_ranks: Vec<TokenId>,
    },
}

impl fmt::Display for MergesError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAText { merge, bytes } => {
                write!(formatter, "merge {merge}: {:?} is no text", String::from_utf8_lossy(bytes))
            }
            Self::OutOfOrder { merge, rank, previous } => write!(
                formatter,
                "merge {merge} makes a text of rank {rank}, which is not after rank {previous} of \
                 the merge before it"
            ),
            Self::Disagrees { token, by_list, by_ranks } => write!(
                formatter,
                "the text of token {token} is encoded as {} by the list and as {} by the ranks",
                Tokens(by_list),
                Tokens(by_ranks)
            ),
        }
    }
}

impl std::error::Error for MergesError {}

/// Tokens, written as their numbers between brackets.
struct Tokens<'a>(&'a [TokenId]);

impl fmt::Display for Tokens<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("[")?;
        for (position, token) in self.0.iter().enumerate() {
            if position > 0 {
                formatter.write_str(", ")?;
            }
            write!(formatter, "{token}")?;
        }
        formatter.write_str("]")
    }
}

impl Vocabulary {
    /// Whether a merges list agrees with the ranks of the vocabulary.
    ///
    /// A list agrees if every merge joins two texts into a third and makes
    /// a text of greater rank than the merge before it does; and if the
    /// text of every token is
    /// encoded into the same tokens by the list as by the ranks. The list
    /// merges only the pairs it names, the one that comes first in it
    /// first; the ranks merge every pair whose bytes together are a text.
    /// The two can differ when a pair that the list does not name meets in
    /// a byte string, and the texts of the vocabulary are where such a
    /// difference shows first.
    ///
    /// It takes two encodings of every text, natively: no more than a few
    /// seconds for the largest vocabularies.
    ///
    /// # Errors
    ///
    /// Fails with the first disagreement, as a [`MergesError`].
    pub fn check_merges(&self, merges: &[Merge]) -> Result<(), MergesError> {
        let mut listed: HashMap<(TokenId, TokenId), (usize, TokenId)> =
            HashMap::with_capacity(merges.len());
        let mut previous: Option<Rank> = None;
        for (position, merge) in merges.iter().enumerate() {
            let text = |bytes: &[u8]| {
                self.text(bytes)
                    .ok_or_else(|| MergesError::NotAText { merge: position, bytes: bytes.to_vec() })
            };
            let left = text(&merge.left)?;
            let right = text(&merge.right)?;
            let both = [merge.left.as_slice(), merge.right.as_slice()].concat();
            let made = text(&both)?;
            let rank = self.rank(made).expect("a text has a rank");
            if let Some(previous) = previous {
                if rank <= previous {
                    return Err(MergesError::OutOfOrder { merge: position, rank, previous });
                }
            }
            previous = Some(rank);
            listed.insert((left, right), (position, made));
        }
        for (index, entry) in self.entries().iter().enumerate() {
            if let Entry::Text { bytes, .. } = entry {
                let started = start(self, bytes);
                let by_list =
                    merged(started.clone(), |left, right| listed.get(&(left, right)).copied());
                let by_ranks = merged(started, |left, right| self.ranked_pair(left, right));
                if by_list != by_ranks {
                    let token =
                        TokenId::from_index(index).expect("a vocabulary numbers its entries");
                    return Err(MergesError::Disagrees { token, by_list, by_ranks });
                }
            }
        }
        Ok(())
    }
}
