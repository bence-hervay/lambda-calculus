//! Decisions read from a sequence of bytes, so that proptest can shrink a
//! generated term by shrinking the bytes.

/// The bytes a term is decoded from, read one decision at a time. Past the
/// end every decision is zero, the simplest choice, so that every sequence
/// decodes to something and a shorter one to something simpler.
pub struct Choices<'bytes> {
    bytes: &'bytes [u8],
    position: usize,
}

impl<'bytes> Choices<'bytes> {
    /// Decisions read from `bytes`.
    pub const fn new(bytes: &'bytes [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    /// The next decision: a number below `bound`, which must be positive.
    pub fn below(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "a decision needs a choice");
        let byte = self.bytes.get(self.position).copied().unwrap_or(0);
        self.position += 1;
        usize::from(byte) % bound
    }

    /// The next decision, as one of `options`.
    pub fn pick<T: Copy>(&mut self, options: &[T]) -> T {
        options[self.below(options.len())]
    }
}
