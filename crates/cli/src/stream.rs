//! The streams a command reads and writes, and the files it writes instead.

use std::fmt;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;

use crate::error::Error;

/// The path that stands for a standard stream instead of a file.
pub const STANDARD_STREAM: &str = "-";

/// The three streams of a run. The process hands over its own; a test
/// hands over buffers.
pub struct Streams<'stream> {
    /// Where a term is read from when no argument and no file gives it.
    pub input: &'stream mut dyn Read,
    /// Where results go.
    pub output: &'stream mut dyn Write,
    /// Where problems and notes go.
    pub error: &'stream mut dyn Write,
}

impl Streams<'_> {
    /// Tells the user something about a result that is not a failure.
    ///
    /// The note goes to the error stream, once everything written to the
    /// output so far has been delivered: where both streams end up on one
    /// terminal, the result is read first and the note about it second.
    ///
    /// # Errors
    ///
    /// Fails if the output cannot be delivered.
    pub fn note(&mut self, note: fmt::Arguments<'_>) -> Result<(), Error> {
        self.output.flush()?;
        write_note(self.error, note);
        Ok(())
    }

    /// The error stream, for something about a result that is not the
    /// result and must not be mixed with it: whoever reads the output
    /// reads the result alone.
    ///
    /// Everything written to the output so far is delivered first, as for
    /// a [note](Self::note).
    ///
    /// # Errors
    ///
    /// Fails if the output cannot be delivered.
    pub fn aside(&mut self) -> Result<&mut dyn Write, Error> {
        self.output.flush()?;
        Ok(&mut *self.error)
    }
}

/// Bytes that were read, and a name for where they came from.
pub struct Source {
    /// `<argument>`, `<standard input>` or the path of a file, as messages
    /// name it.
    pub origin: String,
    /// What was read.
    pub bytes: Vec<u8>,
}

/// Reads the whole file at `path`, or standard input for `-`.
///
/// # Errors
///
/// Fails if it cannot be read, naming it.
pub fn read_source(path: &Path, input: &mut dyn Read) -> Result<Source, Error> {
    if path.as_os_str() != STANDARD_STREAM {
        let origin = path.display().to_string();
        return match std::fs::read(path) {
            Ok(bytes) => Ok(Source { origin, bytes }),
            Err(error) => Err(Error::Read { origin, error }),
        };
    }
    let mut bytes = Vec::new();
    match input.read_to_end(&mut bytes) {
        Ok(_) => Ok(Source { origin: "<standard input>".to_owned(), bytes }),
        Err(error) => Err(Error::Read { origin: "standard input".to_owned(), error }),
    }
}

/// Writes a note on the error stream of a run.
pub fn write_note(error: &mut dyn Write, note: fmt::Arguments<'_>) {
    // If the error stream is gone there is nobody left to tell.
    let _ = writeln!(error, "note: {note}");
}

/// Where the main result of a command goes: a file the user named, or
/// standard output.
pub enum Destination<'stream> {
    /// The output stream of the run.
    Standard(&'stream mut dyn Write),
    /// A file, created or emptied when the destination was opened.
    File {
        /// The path, for messages.
        path: String,
        /// The file, buffered: writers of this crate write line by line.
        file: BufWriter<File>,
    },
}

impl<'stream> Destination<'stream> {
    /// Opens the file at `path`, or takes `output` if there is no path or
    /// the path is `-`.
    ///
    /// # Errors
    ///
    /// Fails if the file cannot be created.
    pub fn open(path: Option<&Path>, output: &'stream mut dyn Write) -> Result<Self, Error> {
        match path {
            Some(path) if path.as_os_str() != STANDARD_STREAM => {
                let name = path.display().to_string();
                match File::create(path) {
                    Ok(file) => Ok(Self::File { path: name, file: BufWriter::new(file) }),
                    Err(error) => Err(Error::Write { target: name, error }),
                }
            }
            _ => Ok(Self::Standard(output)),
        }
    }

    /// Makes sure everything written has reached the file.
    ///
    /// # Errors
    ///
    /// Fails if the last of it cannot be written.
    pub fn finish(self) -> Result<(), Error> {
        match self {
            // Whoever owns the stream flushes it.
            Self::Standard(_) => Ok(()),
            Self::File { path, mut file } => {
                file.flush().map_err(|error| Error::Write { target: path, error })
            }
        }
    }
}

impl Write for Destination<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        match self {
            Self::Standard(output) => output.write(bytes),
            Self::File { file, .. } => file.write(bytes),
        }
    }

    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        match self {
            Self::Standard(output) => output.write_all(bytes),
            Self::File { file, .. } => file.write_all(bytes),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Standard(output) => output.flush(),
            Self::File { file, .. } => file.flush(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    /// A stream that keeps what it is given until it is flushed, as the
    /// buffered output of the process does, and then adds it to a record
    /// it shares with other streams.
    struct Held<'record> {
        held: Vec<u8>,
        delivered: &'record RefCell<Vec<u8>>,
    }

    impl Write for Held<'_> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.held.extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            self.delivered.borrow_mut().append(&mut self.held);
            Ok(())
        }
    }

    /// A stream that delivers at once, as the error stream of the process
    /// does.
    struct Immediate<'record>(&'record RefCell<Vec<u8>>);

    impl Write for Immediate<'_> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.borrow_mut().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// A stream that writes to two streams, to watch one of them alone
    /// and both in the order of a terminal.
    struct Both<First, Second>(First, Second);

    impl<First: Write, Second: Write> Write for Both<First, Second> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.write_all(bytes)?;
            self.1.write_all(bytes)?;
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            self.0.flush()?;
            self.1.flush()
        }
    }

    #[test]
    fn a_note_follows_the_output_it_is_about() {
        let terminal = RefCell::new(Vec::new());
        let mut output = Held { held: Vec::new(), delivered: &terminal };
        let mut error = Immediate(&terminal);
        let mut streams =
            Streams { input: &mut io::empty(), output: &mut output, error: &mut error };
        streams.output.write_all("the result\n".as_bytes()).unwrap();
        streams.note(format_args!("it is only part of {}", "the answer")).unwrap();
        streams.output.write_all("more\n".as_bytes()).unwrap();
        assert_eq!(
            String::from_utf8(terminal.take()).unwrap(),
            "the result\nnote: it is only part of the answer\n",
            "what follows the note is delivered when the run ends"
        );
    }

    #[test]
    fn an_aside_follows_the_output_it_is_about_and_stays_out_of_it() {
        let terminal = RefCell::new(Vec::new());
        let on_error = RefCell::new(Vec::new());
        let mut output = Held { held: Vec::new(), delivered: &terminal };
        let mut error = Both(Immediate(&terminal), Immediate(&on_error));
        let mut streams =
            Streams { input: &mut io::empty(), output: &mut output, error: &mut error };
        streams.output.write_all("the result\n".as_bytes()).unwrap();
        streams.aside().unwrap().write_all("what it cost\n".as_bytes()).unwrap();
        streams.output.flush().unwrap();
        assert_eq!(String::from_utf8(terminal.take()).unwrap(), "the result\nwhat it cost\n");
        assert_eq!(String::from_utf8(on_error.take()).unwrap(), "what it cost\n");
    }

    #[test]
    fn a_note_is_not_written_about_output_that_cannot_be_delivered() {
        struct Closed;
        impl Write for Closed {
            fn write(&mut self, _bytes: &[u8]) -> io::Result<usize> {
                Err(io::ErrorKind::BrokenPipe.into())
            }

            fn flush(&mut self) -> io::Result<()> {
                Err(io::ErrorKind::BrokenPipe.into())
            }
        }
        let mut error = Vec::new();
        let mut streams =
            Streams { input: &mut io::empty(), output: &mut Closed, error: &mut error };
        let problem = streams.note(format_args!("nobody reads this")).unwrap_err();
        assert!(problem.is_closed_pipe());
        assert!(streams.aside().is_err_and(|problem| problem.is_closed_pipe()));
        assert!(error.is_empty());
    }

    #[test]
    fn a_dash_and_no_path_both_stand_for_the_output_of_the_run() {
        let mut output = Vec::new();
        assert!(matches!(Destination::open(None, &mut output), Ok(Destination::Standard(_))));
        let dash = Path::new(STANDARD_STREAM);
        assert!(matches!(Destination::open(Some(dash), &mut output), Ok(Destination::Standard(_))));
    }
}
