//! A `tokenizer.json`: the vocabulary, merges and settings of a Hugging
//! Face tokenizer, read into a description that says what the file says
//! and is checked to agree with itself, but runs nothing.
//!
//! The reader takes version 1.0 with a BPE model, and of each kind of step
//! (normalizer, pre-tokenizer, post-processor, decoder) the types the
//! [description](TokenizerFile) has; a step of another type, truncation,
//! padding, dropout, or a subword prefix or suffix is refused by name, so
//! that nothing the file asks for is silently left undone.

mod description;
mod error;
mod read;

#[cfg(test)]
mod tests;

pub use description::{
    AddedToken, Bpe, Decoder, Merge, Normalizer, Pattern, PostProcessor, PreTokenizer,
    PrependScheme, SplitBehavior, TokenizerFile,
};
pub use error::{TokenizerFileError, VocabularyErrorKind};
pub use read::{read_tokenizer_file, read_tokenizer_file_with};
