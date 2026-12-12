//! The sizes of a Llama-style model, checked to fit together.

use std::fmt;

use lambda_term::option::named_option;

/// The sizes of a model, as a file states them, before they are checked.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Sizes {
    /// The width of the residual stream: entries a position holds.
    pub width: usize,
    /// The width of the hidden layer of a feed-forward block.
    pub hidden: usize,
    /// How many blocks of attention and feed-forward layer.
    pub layers: usize,
    /// How many heads of attention a block has, each with its own queries.
    pub heads: usize,
    /// How many heads have keys and values of their own; every group of
    /// `heads / key_value_heads` query heads shares one.
    pub key_value_heads: usize,
    /// How many tokens the vocabulary has.
    pub vocabulary: usize,
    /// The most positions a sequence may have.
    pub context: usize,
}

/// One of the [`Sizes`], by name, for errors.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Size {
    /// [`Sizes::width`].
    Width,
    /// [`Sizes::hidden`].
    Hidden,
    /// [`Sizes::layers`].
    Layers,
    /// [`Sizes::heads`].
    Heads,
    /// [`Sizes::key_value_heads`].
    KeyValueHeads,
    /// [`Sizes::vocabulary`].
    Vocabulary,
    /// [`Sizes::context`].
    Context,
}

named_option! {
    Size: "size" {
        Width => "width",
        Hidden => "hidden",
        Layers => "layers",
        Heads => "heads",
        KeyValueHeads => "key-value-heads",
        Vocabulary => "vocabulary",
        Context => "context",
    }
}

impl Sizes {
    /// The value of the size `size`.
    #[must_use]
    pub const fn get(&self, size: Size) -> usize {
        match size {
            Size::Width => self.width,
            Size::Hidden => self.hidden,
            Size::Layers => self.layers,
            Size::Heads => self.heads,
            Size::KeyValueHeads => self.key_value_heads,
            Size::Vocabulary => self.vocabulary,
            Size::Context => self.context,
        }
    }
}

/// Sizes that do not make a model.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ShapeError {
    /// A size is zero.
    Zero {
        /// Which.
        size: Size,
    },
    /// The heads do not split the width into equal parts.
    HeadsDoNotDivideWidth {
        /// The width.
        width: usize,
        /// The heads.
        heads: usize,
    },
    /// The query heads do not fall into equal groups, one a key-value head.
    KeyValueHeadsDoNotDivideHeads {
        /// The query heads.
        heads: usize,
        /// The key-value heads.
        key_value_heads: usize,
    },
    /// A head's width is odd, so its entries do not fall into the pairs
    /// that rotary positions turn.
    OddHeadWidth {
        /// The width of a head.
        head_width: usize,
    },
}

impl fmt::Display for ShapeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Zero { size } => write!(formatter, "the {size} of the model is zero"),
            Self::HeadsDoNotDivideWidth { width, heads } => {
                write!(formatter, "{heads} heads do not divide the width {width}")
            }
            Self::KeyValueHeadsDoNotDivideHeads { heads, key_value_heads } => write!(
                formatter,
                "{key_value_heads} key-value heads do not divide the {heads} query heads"
            ),
            Self::OddHeadWidth { head_width } => write!(
                formatter,
                "a head is {head_width} wide, an odd width that rotary positions cannot pair"
            ),
        }
    }
}

impl std::error::Error for ShapeError {}

/// The sizes of a model, checked: every size positive, the width split
/// evenly among the heads, the heads evenly among the key-value heads, and
/// every head of even width.
///
/// ```
/// use lambda_library::{Shape, Sizes};
///
/// // stories260K
/// let shape = Shape::new(Sizes {
///     width: 64,
///     hidden: 172,
///     layers: 5,
///     heads: 8,
///     key_value_heads: 4,
///     vocabulary: 512,
///     context: 512,
/// })?;
/// assert_eq!((shape.head_width(), shape.key_value_width(), shape.group()), (8, 32, 2));
/// # Ok::<(), lambda_library::ShapeError>(())
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Shape {
    sizes: Sizes,
}

impl Shape {
    /// Checks `sizes`.
    ///
    /// # Errors
    ///
    /// Fails if a size is zero or the sizes do not fit together.
    pub fn new(sizes: Sizes) -> Result<Self, ShapeError> {
        if let Some(&size) = Size::ALL.iter().find(|&&size| sizes.get(size) == 0) {
            return Err(ShapeError::Zero { size });
        }
        let Sizes { width, heads, key_value_heads, .. } = sizes;
        if width % heads != 0 {
            return Err(ShapeError::HeadsDoNotDivideWidth { width, heads });
        }
        if heads % key_value_heads != 0 {
            return Err(ShapeError::KeyValueHeadsDoNotDivideHeads { heads, key_value_heads });
        }
        let head_width = width / heads;
        if head_width % 2 != 0 {
            return Err(ShapeError::OddHeadWidth { head_width });
        }
        Ok(Self { sizes })
    }

    /// The sizes.
    #[must_use]
    pub const fn sizes(&self) -> &Sizes {
        &self.sizes
    }

    /// The width of the residual stream.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.sizes.width
    }

    /// The width of the hidden layer of a feed-forward block.
    #[must_use]
    pub const fn hidden(&self) -> usize {
        self.sizes.hidden
    }

    /// The number of blocks.
    #[must_use]
    pub const fn layers(&self) -> usize {
        self.sizes.layers
    }

    /// The number of query heads.
    #[must_use]
    pub const fn heads(&self) -> usize {
        self.sizes.heads
    }

    /// The number of key-value heads.
    #[must_use]
    pub const fn key_value_heads(&self) -> usize {
        self.sizes.key_value_heads
    }

    /// The number of tokens.
    #[must_use]
    pub const fn vocabulary(&self) -> usize {
        self.sizes.vocabulary
    }

    /// The most positions a sequence may have.
    #[must_use]
    pub const fn context(&self) -> usize {
        self.sizes.context
    }

    /// The width of one head: of its query, its key and its value.
    #[must_use]
    pub const fn head_width(&self) -> usize {
        self.sizes.width / self.sizes.heads
    }

    /// The pairs of entries of one head that rotary positions turn.
    #[must_use]
    pub const fn pairs(&self) -> usize {
        self.head_width() / 2
    }

    /// The width of all keys of a position together, and of all values.
    #[must_use]
    pub const fn key_value_width(&self) -> usize {
        self.head_width() * self.sizes.key_value_heads
    }

    /// How many query heads share one key-value head.
    #[must_use]
    pub const fn group(&self) -> usize {
        self.sizes.heads / self.sizes.key_value_heads
    }
}
