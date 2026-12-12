//! Writing many small pieces to a writer in few calls.

use std::io::{self, Write};

/// How many bytes are collected before they are handed to the writer.
const CHUNK: usize = 8 * 1024;

/// A writer that receives its bytes in chunks.
///
/// The text of a term is produced a few bytes at a time. Passing each piece
/// on by itself would cost a call into the writer, and for a file or a
/// terminal a system call, per piece. Collecting them here keeps the memory
/// in use at one chunk however long the output is, and makes the speed
/// independent of whether the caller's writer is buffered.
pub(crate) struct Buffered<W: Write> {
    writer: W,
    pending: Vec<u8>,
}

impl<W: Write> Buffered<W> {
    pub(crate) fn new(writer: W) -> Self {
        Self { writer, pending: Vec::with_capacity(CHUNK) }
    }

    /// Appends `bytes` to the output.
    pub(crate) fn push(&mut self, bytes: &[u8]) -> io::Result<()> {
        if self.pending.len() + bytes.len() > CHUNK {
            self.hand_over()?;
        }
        if bytes.len() >= CHUNK {
            self.writer.write_all(bytes)
        } else {
            self.pending.extend_from_slice(bytes);
            Ok(())
        }
    }

    /// Hands the bytes that are still held to the writer. The writer itself
    /// is not flushed: that is its owner's decision.
    pub(crate) fn finish(mut self) -> io::Result<()> {
        self.hand_over()
    }

    fn hand_over(&mut self) -> io::Result<()> {
        let result = self.writer.write_all(&self.pending);
        self.pending.clear();
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A writer that records the size of every call it receives.
    #[derive(Default)]
    struct Calls {
        sizes: Vec<usize>,
        bytes: Vec<u8>,
    }

    impl Write for &mut Calls {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.sizes.push(bytes.len());
            self.bytes.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            unreachable!("the writer is never flushed")
        }
    }

    #[test]
    fn small_pieces_arrive_in_whole_chunks_and_in_order() {
        let mut calls = Calls::default();
        let mut buffered = Buffered::new(&mut calls);
        let mut expected = Vec::new();
        for piece in 0..10_000_u32 {
            let bytes = piece.to_string().into_bytes();
            buffered.push(&bytes).unwrap();
            expected.extend_from_slice(&bytes);
        }
        buffered.finish().unwrap();
        assert_eq!(calls.bytes, expected);
        assert!(calls.sizes.len() <= expected.len() / (CHUNK - 8) + 1, "{:?}", calls.sizes);
        assert!(calls.sizes.iter().all(|&size| size <= CHUNK));
    }

    #[test]
    fn pieces_that_fill_a_chunk_exactly_arrive_as_one_chunk() {
        let mut calls = Calls::default();
        let mut buffered = Buffered::new(&mut calls);
        let half = vec![b'x'; CHUNK / 2];
        for _ in 0..4 {
            buffered.push(&half).unwrap();
        }
        buffered.finish().unwrap();
        assert_eq!(calls.sizes, [CHUNK, CHUNK]);
    }

    #[test]
    fn a_piece_larger_than_a_chunk_is_passed_on_after_what_came_before() {
        let mut calls = Calls::default();
        let mut buffered = Buffered::new(&mut calls);
        let large = vec![b'x'; 3 * CHUNK];
        buffered.push(b"before").unwrap();
        buffered.push(&large).unwrap();
        buffered.push(b"after").unwrap();
        buffered.finish().unwrap();
        assert_eq!(calls.sizes, [6, 3 * CHUNK, 5]);
        assert_eq!(calls.bytes.len(), 6 + 3 * CHUNK + 5);
        assert!(calls.bytes.starts_with(b"beforex") && calls.bytes.ends_with(b"xafter"));
    }

    #[test]
    fn nothing_is_written_for_no_output() {
        let mut calls = Calls::default();
        Buffered::new(&mut calls).finish().unwrap();
        assert_eq!(calls.bytes, b"");
    }

    #[test]
    fn a_failing_writer_is_reported() {
        struct Full;
        impl Write for Full {
            fn write(&mut self, _bytes: &[u8]) -> io::Result<usize> {
                Err(io::Error::new(io::ErrorKind::StorageFull, "no space"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut buffered = Buffered::new(Full);
        buffered.push(b"held back").unwrap();
        assert_eq!(buffered.finish().unwrap_err().kind(), io::ErrorKind::StorageFull);
        let mut buffered = Buffered::new(Full);
        let error = buffered.push(&vec![0; CHUNK]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::StorageFull);
    }
}
