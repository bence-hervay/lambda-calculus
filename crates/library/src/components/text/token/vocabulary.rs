//! A vocabulary: its entries, and the tables encoding reads.

use std::collections::hash_map::Entry as Slot;
use std::collections::{BTreeMap, HashMap};

use super::{Entry, Rank, Shortcut, Start, TokenId, VocabularyError};

/// The tokens of a model, each with what it stands for, and how a byte
/// string is encoded into them.
///
/// Its tokens are numbered by their places in the list of [entries](Entry)
/// it is made from. It keeps the tables that encoding reads: the token of
/// every text, the token every byte falls back to, and every *pair*, two
/// texts whose bytes one after the other are a third, with that third.
/// The pairs are found once, when the vocabulary is made, by splitting
/// every text in two at every place: they are the merges a tokenizer that
/// looks up the concatenation of two tokens can make.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Vocabulary {
    entries: Vec<Entry>,
    start: Start,
    shortcut: Shortcut,
    texts: HashMap<Vec<u8>, TokenId>,
    fallbacks: [Option<TokenId>; 256],
    pairs: BTreeMap<(TokenId, TokenId), TokenId>,
}

impl Vocabulary {
    /// The vocabulary of these entries, the first of them token 0, whose
    /// byte strings start as `start` says and take the `shortcut`.
    ///
    /// # Errors
    ///
    /// Fails with the first thing found wrong, as a [`VocabularyError`]:
    /// more entries than token numbers, a text without bytes, two texts
    /// with the same bytes, two tokens that one byte falls back to, or a
    /// byte that the start needs a token for and that has none.
    pub fn new(
        entries: Vec<Entry>,
        start: Start,
        shortcut: Shortcut,
    ) -> Result<Self, VocabularyError> {
        check_count(entries.len())?;
        let mut texts = HashMap::with_capacity(entries.len());
        let mut fallbacks = [None; 256];
        for (index, entry) in entries.iter().enumerate() {
            let token = TokenId::from_index(index).expect("the count was checked");
            match entry {
                Entry::Text { bytes, .. } => {
                    if bytes.is_empty() {
                        return Err(VocabularyError::EmptyText { token });
                    }
                    match texts.entry(bytes.clone()) {
                        Slot::Occupied(first) => {
                            return Err(VocabularyError::RepeatedText {
                                token,
                                first: *first.get(),
                            });
                        }
                        Slot::Vacant(slot) => {
                            slot.insert(token);
                        }
                    }
                }
                Entry::Byte(byte) => {
                    let slot = &mut fallbacks[usize::from(*byte)];
                    if let Some(first) = *slot {
                        return Err(VocabularyError::RepeatedByte { byte: *byte, token, first });
                    }
                    *slot = Some(token);
                }
                Entry::Special(_) => {}
            }
        }
        match start {
            Start::Bytes => {
                if let Some(byte) =
                    (0..=u8::MAX).find(|byte| !texts.contains_key([*byte].as_slice()))
                {
                    return Err(VocabularyError::MissingByte { byte });
                }
            }
            Start::Characters => {
                if let Some(byte) =
                    (0..=u8::MAX).find(|byte| fallbacks[usize::from(*byte)].is_none())
                {
                    return Err(VocabularyError::MissingFallback { byte });
                }
            }
        }
        let mut pairs = BTreeMap::new();
        for (index, entry) in entries.iter().enumerate() {
            if let Entry::Text { bytes, .. } = entry {
                let made = TokenId::from_index(index).expect("the count was checked");
                for split in 1..bytes.len() {
                    let left = texts.get(&bytes[..split]);
                    let right = texts.get(&bytes[split..]);
                    if let (Some(&left), Some(&right)) = (left, right) {
                        pairs.insert((left, right), made);
                    }
                }
            }
        }
        Ok(Self { entries, start, shortcut, texts, fallbacks, pairs })
    }

    /// The entries, token 0 first.
    #[must_use]
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// How many tokens there are.
    #[must_use]
    pub fn token_count(&self) -> usize {
        self.entries.len()
    }

    /// What `token` stands for, if the vocabulary has it.
    #[must_use]
    pub fn entry(&self, token: TokenId) -> Option<&Entry> {
        self.entries.get(token.index())
    }

    /// How byte strings start as tokens.
    #[must_use]
    pub const fn start(&self) -> Start {
        self.start
    }

    /// Whether a byte string that is a text is that token at once.
    #[must_use]
    pub const fn shortcut(&self) -> Shortcut {
        self.shortcut
    }

    /// The token whose text is `bytes`, if there is one.
    #[must_use]
    pub fn text(&self, bytes: &[u8]) -> Option<TokenId> {
        self.texts.get(bytes).copied()
    }

    /// The token that `byte` falls back to, if there is one.
    #[must_use]
    pub const fn fallback(&self, byte: u8) -> Option<TokenId> {
        self.fallbacks[byte as usize]
    }

    /// The rank of `token`, if it is a text.
    #[must_use]
    pub fn rank(&self, token: TokenId) -> Option<Rank> {
        match self.entry(token) {
            Some(Entry::Text { rank, .. }) => Some(*rank),
            Some(Entry::Byte(_) | Entry::Special(_)) | None => None,
        }
    }

    /// The text that `left` and `right` merge into: the text whose bytes
    /// are theirs one after the other, if both are texts and it is one.
    #[must_use]
    pub fn pair(&self, left: TokenId, right: TokenId) -> Option<TokenId> {
        self.pairs.get(&(left, right)).copied()
    }

    /// How many pairs of texts merge into a third.
    #[must_use]
    pub fn pair_count(&self) -> usize {
        self.pairs.len()
    }

    /// Every pair, as the left text, the right text and the text they
    /// merge into, in the order of the left text and then the right.
    pub fn pairs(&self) -> impl Iterator<Item = (TokenId, TokenId, TokenId)> + '_ {
        self.pairs.iter().map(|(&(left, right), &made)| (left, right, made))
    }

    /// The rank of the text that `left` and `right` merge into, and that
    /// text.
    pub(super) fn ranked_pair(&self, left: TokenId, right: TokenId) -> Option<(Rank, TokenId)> {
        let made = self.pair(left, right)?;
        Some((self.rank(made).expect("a pair makes a text"), made))
    }
}

/// Fails unless `count` entries can each have a token number.
pub(super) fn check_count(count: usize) -> Result<(), VocabularyError> {
    match count.checked_sub(1) {
        Some(last) if TokenId::from_index(last).is_none() => {
            Err(VocabularyError::TooManyTokens { count })
        }
        _ => Ok(()),
    }
}
