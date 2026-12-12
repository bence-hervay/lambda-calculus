//! Pieces of a source text that know where they stand.

use crate::source::Span;
use crate::text::lexer::name_length;

/// A piece of a source text together with its position in that text.
///
/// The methods carve smaller fragments out of a fragment and keep the
/// position right, so that a reader can take a line apart and still say
/// where in the file each part stands: [`span`](Self::span) for the part
/// itself, [`Span::offset_by`] or
/// [`SyntaxError::offset_by`](crate::SyntaxError::offset_by) with the
/// [`offset`](Self::offset) for anything found inside it later.
///
/// ```
/// use lambda_syntax::Span;
/// use lambda_syntax::entries::entries;
///
/// let source = "-- A truth value.\ntrue  = λa b. a   -- the first of two\n";
/// let head = entries(source)?[0].head();
/// let (name, rest) = head.split_name().expect("the line starts with a name");
/// assert_eq!((name.text, name.span()), ("true", Span::new(18, 22)));
/// let term = rest.trimmed_start().after("=".len()).without_comment().trimmed();
/// assert_eq!(term.text, "λa b. a");
/// assert_eq!(term.span().text(source), "λa b. a");
/// # Ok::<(), lambda_syntax::entries::EntriesError>(())
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Fragment<'source> {
    /// The text of the piece.
    pub text: &'source str,
    /// The byte offset in the source at which the text starts.
    pub offset: u32,
}

impl<'source> Fragment<'source> {
    /// Where the fragment stands in its source.
    #[must_use]
    pub fn span(self) -> Span {
        Span::new(self.offset, self.end_offset())
    }

    /// The empty span just before the fragment: where something that is
    /// missing in front of it would stand.
    #[must_use]
    pub const fn start(self) -> Span {
        Span::empty(self.offset)
    }

    /// The empty span just after the fragment: where something that is
    /// missing behind it would stand.
    #[must_use]
    pub fn end(self) -> Span {
        Span::empty(self.end_offset())
    }

    /// Whether the fragment has no text.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.text.is_empty()
    }

    /// The first `length` bytes.
    ///
    /// # Panics
    ///
    /// Panics if the fragment is shorter than `length` bytes or the cut
    /// would split a character, like slicing a `str`.
    #[must_use]
    pub fn before(self, length: usize) -> Self {
        Self { text: &self.text[..length], offset: self.offset }
    }

    /// The part after the first `length` bytes.
    ///
    /// # Panics
    ///
    /// Panics if the fragment is shorter than `length` bytes or the cut
    /// would split a character, like slicing a `str`.
    #[must_use]
    pub fn after(self, length: usize) -> Self {
        Self { text: &self.text[length..], offset: self.offset_after(length) }
    }

    /// The fragment without surrounding white space.
    #[must_use]
    pub fn trimmed(self) -> Self {
        self.trimmed_start().trimmed_end()
    }

    /// The fragment without leading white space.
    #[must_use]
    pub fn trimmed_start(self) -> Self {
        self.after(self.text.len() - self.text.trim_start().len())
    }

    /// The fragment without trailing white space.
    #[must_use]
    pub fn trimmed_end(self) -> Self {
        self.before(self.text.trim_end().len())
    }

    /// The fragment up to its first `--`, which starts a comment; the whole
    /// fragment if there is none.
    ///
    /// Only meaningful for a fragment within one line, since a comment ends
    /// with its line and the text of the lines below is not a comment.
    #[must_use]
    pub fn without_comment(self) -> Self {
        self.before(self.text.find("--").unwrap_or(self.text.len()))
    }

    /// The first line of the fragment, without the line ending and without
    /// white space at its end.
    #[must_use]
    pub fn first_line(self) -> Self {
        self.before(self.text.find('\n').unwrap_or(self.text.len())).trimmed_end()
    }

    /// The words of the fragment: the parts that white space separates.
    pub fn words(self) -> impl Iterator<Item = Fragment<'source>> {
        let mut rest = self;
        std::iter::from_fn(move || {
            let word_onwards = rest.trimmed_start();
            if word_onwards.is_empty() {
                return None;
            }
            let text = word_onwards.text;
            let length = text.find(char::is_whitespace).unwrap_or(text.len());
            rest = word_onwards.after(length);
            Some(word_onwards.before(length))
        })
    }

    /// The name the fragment starts with and what follows it, or `None` if
    /// the fragment does not start with a name.
    ///
    /// A name is what [`is_name`](crate::named::is_name) accepts, and it
    /// extends as far as the lexer would read it: `x'=y` splits into `x'`
    /// and `=y`.
    #[must_use]
    pub fn split_name(self) -> Option<(Self, Self)> {
        let length = name_length(self.text);
        (length > 0).then(|| (self.before(length), self.after(length)))
    }

    /// The offset in the source of the byte `length` bytes into the
    /// fragment. A fragment of a source text ends before 4 GiB, so this
    /// saturates only for a fragment that was made up.
    fn offset_after(self, length: usize) -> u32 {
        self.offset.saturating_add(u32::try_from(length).unwrap_or(u32::MAX))
    }

    fn end_offset(self) -> u32 {
        self.offset_after(self.text.len())
    }
}
