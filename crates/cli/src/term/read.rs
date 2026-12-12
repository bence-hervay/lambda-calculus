//! From an argument, a file or standard input to a term in a store.

use std::io::Read;
use std::path::PathBuf;

use clap::Args;
use lambda_syntax::blc::{self, BitPosition, Bits, DecodeError, DecodeErrorKind, DecodeOptions};
use lambda_syntax::{de_bruijn, named};
use lambda_term::{TermId, TermStore};

use super::format::{Shape, TermFormat};
use super::free::FreeVariables;
use super::workspace::Workspace;
use crate::choice::choice;
use crate::error::{Error, InSource};
use crate::stream::STANDARD_STREAM;

/// Where a term comes from and how it is written: the same options on
/// every subcommand that takes a term.
#[derive(Args, Clone, Debug)]
#[command(next_help_heading = "The term")]
pub struct InputArguments {
    /// The term; without it and without --file, the term is read from standard input
    #[arg(value_name = "TERM", conflicts_with = "file")]
    pub term: Option<String>,

    /// Read the term from this file; `-` is standard input
    #[arg(short, long, value_name = "PATH")]
    pub file: Option<PathBuf>,

    /// The format the term is given in
    #[arg(
        long,
        value_name = "FORMAT",
        default_value_t = TermFormat::Named,
        value_parser = choice::<TermFormat>(TermFormat::NAMES)
    )]
    pub from: TermFormat,

    /// The free variables the term may use, by name, outermost first: `--free x,y`
    ///
    /// Without this option a term must be closed
    #[arg(long, value_name = "NAMES", value_delimiter = ',')]
    pub free: Vec<String>,

    /// How many free variables the term may use, for the formats that do not name them
    #[arg(long, value_name = "COUNT", conflicts_with = "free")]
    pub free_depth: Option<u32>,

    /// Let named text use the names of the standard library, such as `church_add`
    #[arg(long)]
    pub library: bool,
}

/// A term that has been read, in the store it was read into.
pub struct Loaded {
    /// The store that holds the term, and the library if it was asked for.
    pub workspace: Workspace,
    /// The term.
    pub term: TermId,
    /// The free variables that were declared for it, for printing it back.
    pub free: FreeVariables,
}

/// The text or bytes of a term, and a name for where they came from.
struct Source {
    /// `<argument>`, `<standard input>` or the path of a file.
    origin: String,
    bytes: Vec<u8>,
}

impl InputArguments {
    /// Reads the term these arguments describe. Standard input is read
    /// only if the term comes from there.
    ///
    /// # Errors
    ///
    /// Fails if the options contradict each other, if the source cannot be
    /// read, and if what is read is not a term of the format.
    pub fn load(&self, input: &mut dyn Read) -> Result<Loaded, Error> {
        let free = self.free_variables()?;
        let shape = self.from.shape();
        if self.library && shape != Shape::Named {
            return Err(Error::usage(format!(
                "--library lends its names to named text, and the term is read as {}",
                self.from
            )));
        }
        if shape == Shape::Named && free.are_nameless() {
            return Err(Error::usage(
                "--free-depth counts the free variables of a format without names; \
                 named text needs their names: `--free x,y`",
            ));
        }
        if shape == Shape::BitBytes && self.term.is_some() {
            return Err(Error::usage(format!(
                "a term in {} is bytes, which an argument cannot hold: \
                 give it with --file or on standard input",
                self.from
            )));
        }
        let source = self.read(input)?;
        let mut workspace =
            if self.library { Workspace::with_standard_library() } else { Workspace::new() };
        let term = parse(source, shape, &free, &mut workspace)?;
        Ok(Loaded { workspace, term, free })
    }

    /// The free variables these arguments declare, which is known before
    /// the term is read.
    ///
    /// # Errors
    ///
    /// Fails if a name is not a variable name or is given twice, or if the
    /// number is more than a term can have.
    pub fn free_variables(&self) -> Result<FreeVariables, Error> {
        FreeVariables::declared(&self.free, self.free_depth)
    }

    /// Reads the bytes of the term from wherever the arguments say.
    fn read(&self, input: &mut dyn Read) -> Result<Source, Error> {
        if let Some(term) = &self.term {
            return Ok(Source {
                origin: "<argument>".to_owned(),
                bytes: term.clone().into_bytes(),
            });
        }
        match &self.file {
            Some(path) if path.as_os_str() != STANDARD_STREAM => {
                let origin = path.display().to_string();
                match std::fs::read(path) {
                    Ok(bytes) => Ok(Source { origin, bytes }),
                    Err(error) => Err(Error::Read { origin, error }),
                }
            }
            _ => {
                let mut bytes = Vec::new();
                match input.read_to_end(&mut bytes) {
                    Ok(_) => Ok(Source { origin: "<standard input>".to_owned(), bytes }),
                    Err(error) => Err(Error::Read { origin: "standard input".to_owned(), error }),
                }
            }
        }
    }
}

/// Reads `source` as a term of the given shape into the store of
/// `workspace`.
fn parse(
    source: Source,
    shape: Shape,
    free: &FreeVariables,
    workspace: &mut Workspace,
) -> Result<TermId, Error> {
    let Source { origin, bytes } = source;
    let options = DecodeOptions { free_depth: free.depth() };
    if shape == Shape::BitBytes {
        let bits = Bits::from_bytes(&bytes);
        return decode(&bits, Padding::Allowed, &mut workspace.store, &options).map_err(|error| {
            Error::Source(Box::new(InSource {
                origin,
                text: None,
                error: error.into(),
                offset: None,
            }))
        });
    }
    let text = match String::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => {
            return Err(Error::NotText { origin, offset: error.utf8_error().valid_up_to() });
        }
    };
    let parsed: Result<TermId, (lambda_syntax::Error, Option<usize>)> = match shape {
        Shape::Named => {
            let names = free.names();
            let (store, definitions) = workspace.parts();
            let options = named::ParseOptions { free_variables: &names, definitions };
            named::parse_with(&text, store, &options).map_err(|error| (error.into(), None))
        }
        Shape::DeBruijn(base) => {
            let options = de_bruijn::ParseOptions { base, free_depth: free.depth() };
            de_bruijn::parse_with(&text, &mut workspace.store, &options)
                .map_err(|error| (error.into(), None))
        }
        Shape::BitText | Shape::BitBytes => match Bits::from_text(&text) {
            Ok(bits) => decode(&bits, Padding::Refused, &mut workspace.store, &options)
                .map_err(|error| (error.into(), Some(offset_of_bit(&text, error.position)))),
            Err(error) => Err((error.into(), None)),
        },
    };
    parsed.map_err(|(error, offset)| {
        Error::Source(Box::new(InSource { origin, text: Some(text), error, offset }))
    })
}

/// Whether zero bits may follow a term to fill its last byte.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Padding {
    /// Up to seven zero bits may follow: the term was packed into bytes.
    Allowed,
    /// The term ends with the bits: they were written one by one.
    Refused,
}

/// Decodes the one term `bits` consists of.
fn decode(
    bits: &Bits,
    padding: Padding,
    store: &mut TermStore,
    options: &DecodeOptions,
) -> Result<TermId, DecodeError> {
    match padding {
        Padding::Refused => blc::decode_with(bits, store, options),
        Padding::Allowed => {
            let (term, end) = blc::decode_prefix_with(bits, store, options)?;
            let rest = end.get()..bits.end().get();
            let is_zero = |position: u64| {
                usize::try_from(position).ok().and_then(|position| bits.get(position))
                    == Some(false)
            };
            if rest.end - rest.start < 8 && rest.clone().all(is_zero) {
                Ok(term)
            } else {
                Err(DecodeError { kind: DecodeErrorKind::TrailingBits, position: end })
            }
        }
    }
}

/// The byte of `text` at which its bit at `position` is written: the place
/// to point at for a problem the decoder counts in bits. A position past
/// the last bit is where the next bit would have been written.
fn offset_of_bit(text: &str, position: BitPosition) -> usize {
    let position = usize::try_from(position.get()).unwrap_or(usize::MAX);
    text.bytes()
        .enumerate()
        .filter(|(_, byte)| matches!(byte, b'0' | b'1'))
        .nth(position)
        .map_or(text.trim_end().len(), |(offset, _)| offset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bit_is_found_among_the_white_space_around_it() {
        let text = "00 10\n 0110\n";
        let offset = |bit: u64| offset_of_bit(text, BitPosition::new(bit));
        assert_eq!(offset(0), 0);
        assert_eq!(offset(2), 3);
        assert_eq!(offset(4), 7);
        assert_eq!(offset(7), 10);
        // One past the last bit: where the text ends, not its final line feed.
        assert_eq!(offset(8), 11);
        assert_eq!(offset(800), 11);
        assert_eq!(offset(u64::MAX), 11);
        assert_eq!(offset_of_bit("", BitPosition::START), 0);
    }

    #[test]
    fn padding_is_at_most_seven_zero_bits_and_only_for_packed_bits() {
        let options = DecodeOptions::default();
        let trailing =
            DecodeError { kind: DecodeErrorKind::TrailingBits, position: BitPosition::new(4) };
        let mut store = TermStore::new();
        // λx. x is 0010; packed into a byte it is followed by four zero bits.
        let packed = Bits::from_bytes(&[0b0010_0000]);
        let identity = decode(&packed, Padding::Allowed, &mut store, &options).unwrap();
        assert_eq!(decode(&packed, Padding::Refused, &mut store, &options), Err(trailing));
        let exact = Bits::from_text("0010").unwrap();
        assert_eq!(decode(&exact, Padding::Refused, &mut store, &options), Ok(identity));
        assert_eq!(decode(&exact, Padding::Allowed, &mut store, &options), Ok(identity));
        // A one among the padding, or a whole byte of zeros, is not padding.
        for bytes in [&[0b0010_0100][..], &[0b0010_0000, 0]] {
            let bits = Bits::from_bytes(bytes);
            assert_eq!(
                decode(&bits, Padding::Allowed, &mut store, &options),
                Err(trailing),
                "{bytes:?}"
            );
        }
    }
}
