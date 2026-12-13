//! What a `tokenizer.json` says: its vocabulary, merges and settings, as
//! the file writes them, checked but not run.

use crate::model::TokenId;

/// A `tokenizer.json`, described.
///
/// The strings are the file's own: a byte-level tokenizer writes each byte
/// as a printable character (a space as `Ġ`), and that alphabet is kept
/// here; undoing it is a conversion's work, not the description's.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TokenizerFile {
    /// The added tokens, in the order of the file.
    pub added_tokens: Vec<AddedToken>,
    /// The normalizers, applied in order: a sequence flattened, empty for
    /// none.
    pub normalizers: Vec<Normalizer>,
    /// The pre-tokenizers, applied in order: a sequence flattened, empty
    /// for none.
    pub pre_tokenizers: Vec<PreTokenizer>,
    /// The model.
    pub model: Bpe,
    /// The post-processors, applied in order: a sequence flattened, empty
    /// for none.
    pub post_processors: Vec<PostProcessor>,
    /// The decoders, applied in order: a sequence flattened, empty for
    /// none.
    pub decoders: Vec<Decoder>,
}

/// A token added beside the model's vocabulary, matched before the model
/// sees the text.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct AddedToken {
    /// Its number.
    pub id: TokenId,
    /// Its text.
    pub content: String,
    /// Whether it is special: left out when decoding skips special tokens.
    pub special: bool,
    /// Whether it matches only a whole word.
    pub single_word: bool,
    /// Whether it takes the white space to its left (`lstrip`).
    pub strip_left: bool,
    /// Whether it takes the white space to its right (`rstrip`).
    pub strip_right: bool,
    /// Whether it is matched against the normalized text.
    pub normalized: bool,
}

/// A byte-pair-encoding model.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Bpe {
    /// Each token's string, by number: `vocabulary[id]`, the numbers dense
    /// from zero.
    pub vocabulary: Vec<String>,
    /// The merges in order of priority, the first merging first.
    pub merges: Vec<Merge>,
    /// The token for what the vocabulary cannot spell (`unk_token`).
    pub unknown: Option<TokenId>,
    /// Whether unknown tokens next to each other become one (`fuse_unk`).
    pub fuse_unknown: bool,
    /// Whether a character the vocabulary cannot spell falls back to the
    /// tokens of its bytes (`byte_fallback`).
    pub byte_fallback: bool,
    /// Whether a word that is a token is taken whole, before any merge
    /// (`ignore_merges`).
    pub ignore_merges: bool,
}

/// A merge: two tokens next to each other become a third, whose string is
/// theirs, one after the other.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Merge {
    /// The token on the left.
    pub left: TokenId,
    /// The token on the right.
    pub right: TokenId,
    /// The token they become.
    pub merged: TokenId,
}

/// What a replacement or a split looks for.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Pattern {
    /// This text, exactly.
    String(String),
    /// Text that this regular expression matches, as the file writes it.
    Regex(String),
}

/// A step that rewrites the text before it is split.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Normalizer {
    /// Unicode normalization form C.
    Nfc,
    /// Unicode normalization form D.
    Nfd,
    /// Unicode normalization form KC.
    Nfkc,
    /// Unicode normalization form KD.
    Nfkd,
    /// Every letter in lower case.
    Lowercase,
    /// This text before the text.
    Prepend(String),
    /// Every match of the pattern replaced by the content.
    Replace {
        /// What is replaced.
        pattern: Pattern,
        /// What replaces it.
        content: String,
    },
    /// White space taken from the ends.
    Strip {
        /// From the left end.
        left: bool,
        /// From the right end.
        right: bool,
    },
}

/// A step that splits the text into the pieces the model encodes one by
/// one.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum PreTokenizer {
    /// Bytes written as printable characters, the text first split by the
    /// byte-level regular expression if `use_regex`.
    ByteLevel {
        /// Whether a space goes before the text.
        add_prefix_space: bool,
        /// Whether offsets leave out white space (offsets only).
        trim_offsets: bool,
        /// Whether the text is split by the byte-level regular expression.
        use_regex: bool,
    },
    /// Digits split from what is not a digit.
    Digits {
        /// Whether each digit is a piece of its own.
        individual_digits: bool,
    },
    /// The text split at matches of a pattern.
    Split {
        /// What is split at.
        pattern: Pattern,
        /// What becomes of the matches.
        behavior: SplitBehavior,
        /// Whether the pattern's complement is split at instead.
        invert: bool,
    },
    /// Spaces replaced by a character and split at.
    Metaspace {
        /// The character.
        replacement: char,
        /// When the character goes before the text.
        prepend_scheme: PrependScheme,
        /// Whether the text is split at the character.
        split: bool,
    },
}

/// What a split does with the matches of its pattern.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SplitBehavior {
    /// They are left out.
    Removed,
    /// Each is a piece of its own.
    Isolated,
    /// Each joins the piece before it.
    MergedWithPrevious,
    /// Each joins the piece after it.
    MergedWithNext,
    /// Matches next to each other are one piece.
    Contiguous,
}

lambda_term::option::named_option! {
    SplitBehavior: "split behavior" {
        Removed => "Removed",
        Isolated => "Isolated",
        MergedWithPrevious => "MergedWithPrevious",
        MergedWithNext => "MergedWithNext",
        Contiguous => "Contiguous",
    }
}

/// When a metaspace goes before the text.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PrependScheme {
    /// Before the first piece only.
    First,
    /// Never.
    Never,
    /// Before every piece.
    Always,
}

lambda_term::option::named_option! {
    PrependScheme: "prepend scheme" {
        First => "first",
        Never => "never",
        Always => "always",
    }
}

/// A step after encoding.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum PostProcessor {
    /// Offsets trimmed of white space (offsets only).
    ByteLevel {
        /// Whether offsets leave out white space.
        trim_offsets: bool,
    },
    /// A `TemplateProcessing` of the one shape the reader takes: the
    /// template of a single text is one special token and then the text's
    /// tokens. The template of a pair of texts is checked and passed over,
    /// as nothing here encodes pairs.
    Template {
        /// The special token's name, as the template writes it.
        name: String,
        /// Its number, from the template's `special_tokens`.
        id: TokenId,
    },
}

/// A step that turns tokens back into text.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Decoder {
    /// Printable characters back into the bytes they stand for.
    ByteLevel,
    /// Tokens such as `<0x41>` back into their byte.
    ByteFallback,
    /// The tokens' strings joined into one.
    Fuse,
    /// Every match of the pattern replaced by the content.
    Replace {
        /// What is replaced.
        pattern: Pattern,
        /// What replaces it.
        content: String,
    },
    /// Characters taken from each token's ends.
    Strip {
        /// The character.
        content: char,
        /// How many from the start.
        start: usize,
        /// How many from the end.
        stop: usize,
    },
    /// The metaspace character back into a space.
    Metaspace {
        /// The character.
        replacement: char,
        /// When it went before the text.
        prepend_scheme: PrependScheme,
        /// Whether the text was split at it.
        split: bool,
    },
}
