//! From a term to text or bits, within the limits.

use std::io::{self, Write};
use std::path::PathBuf;

use clap::Args;
use lambda_library::LinkOptions;
use lambda_syntax::blc::{self, BitLimit, EncodingTooLong};
use lambda_syntax::{LambdaSymbol, TextLength, TextLimit, TextTooLong, de_bruijn, named};
use lambda_term::{TermId, TermStore};

use super::format::{Shape, TermFormat};
use super::free::FreeVariables;
use crate::choice::choice;
use crate::error::Error;
use crate::help::with_default_among;
use crate::limit::Limit;
use crate::report::JsonWriter;

/// The longest text a command writes or measures when no limit is asked
/// for: that of `lambda-syntax`.
pub const DEFAULT_TEXT_LIMIT: Limit = Limit::of(TextLimit::DEFAULT.get());

/// The longest binary encoding a command writes when no limit is asked
/// for: that of `lambda-syntax`.
pub const DEFAULT_BIT_LIMIT: Limit = Limit::of(BitLimit::DEFAULT.get());

/// How a term is written and where to: the same options on every
/// subcommand that prints a term.
#[derive(Args, Clone, Debug)]
#[command(next_help_heading = "Output")]
pub struct OutputArguments {
    /// The format the term is written in
    #[arg(
        long,
        value_name = "FORMAT",
        default_value_t = TermFormat::Named,
        value_parser = choice::<TermFormat>(TermFormat::NAMES)
    )]
    pub to: TermFormat,

    /// How the text formats write the lambda.
    #[arg(
        long,
        value_name = "SYMBOL",
        help = with_default_among(
            "How the text formats write the lambda",
            LambdaSymbol::default(),
            LambdaSymbol::NAMES
        ),
        hide_possible_values = true,
        value_parser = choice::<LambdaSymbol>(LambdaSymbol::NAMES)
    )]
    pub lambda: Option<LambdaSymbol>,

    /// The longest text that is written, in bytes, or `unlimited`
    ///
    /// A term is stored as a graph, and its text can be exponentially larger
    #[arg(long, value_name = "BYTES", default_value_t = DEFAULT_TEXT_LIMIT)]
    pub text_limit: Limit,

    /// The longest binary encoding that is written, in bits, or `unlimited`
    #[arg(long, value_name = "BITS", default_value_t = DEFAULT_BIT_LIMIT)]
    pub bit_limit: Limit,

    /// Write to this file instead of standard output
    #[arg(short, long, value_name = "PATH")]
    pub output: Option<PathBuf>,
}

impl OutputArguments {
    /// How these arguments say a term with the free variables `free` is
    /// written.
    ///
    /// # Errors
    ///
    /// Fails if a lambda symbol is asked for in a format that has none.
    pub fn notation(&self, free: &FreeVariables) -> Result<Notation, Error> {
        if self.lambda.is_some() && !self.to.has_lambda() {
            return Err(Error::usage(format!(
                "--lambda chooses the symbol of a text format, and {} writes none",
                self.to
            )));
        }
        Ok(Notation {
            format: self.to,
            lambda: self.lambda.unwrap_or_default(),
            free_variables: free.names().into_iter().map(str::to_owned).collect(),
            text_limit: TextLimit::bytes(self.text_limit.get()),
            bit_limit: BitLimit::bits(self.bit_limit.get()),
        })
    }
}

/// A format with everything it takes to write a term in it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Notation {
    format: TermFormat,
    lambda: LambdaSymbol,
    /// Names for the free variables, outermost first.
    free_variables: Vec<String>,
    text_limit: TextLimit,
    bit_limit: BitLimit,
}

impl Notation {
    /// The named notation with its defaults, for a closed term.
    #[must_use]
    pub const fn named() -> Self {
        Self {
            format: TermFormat::Named,
            lambda: LambdaSymbol::Greek,
            free_variables: Vec::new(),
            text_limit: TextLimit::DEFAULT,
            bit_limit: BitLimit::DEFAULT,
        }
    }

    /// The same notation with no names for free variables: for a subterm,
    /// whose free variables are not those of the term it is taken from.
    #[must_use]
    pub fn without_names(&self) -> Self {
        Self { free_variables: Vec::new(), ..self.clone() }
    }

    /// The format terms are written in.
    #[must_use]
    pub const fn format(&self) -> TermFormat {
        self.format
    }

    /// How a term is linked to be written in this notation: by the measure
    /// of its format.
    #[must_use]
    pub const fn link_options(&self) -> LinkOptions {
        LinkOptions { measure: self.format.link_measure() }
    }

    /// Refuses a term whose text or encoding is longer than the limit,
    /// before any of it is written. The size is worked out on the term as
    /// it is stored, so the refusal is quick however long the output would
    /// have been.
    ///
    /// # Errors
    ///
    /// Fails with the size and the limit if the term is over it.
    pub fn check(&self, store: &TermStore, term: TermId) -> Result<(), Error> {
        match self.format.shape() {
            Shape::Named => {
                // The exact length of a text without a limit can be costly
                // and decides nothing.
                if self.text_limit == TextLimit::UNLIMITED {
                    return Ok(());
                }
                let names = self.names();
                let options = self.named_options(&names);
                let length = named::printed_length_with(store, term, options, self.text_limit);
                self.check_text(length)
            }
            Shape::DeBruijn(base) => {
                let options = de_bruijn::PrintOptions { base, lambda: self.lambda };
                let length = de_bruijn::printed_length_with(store, term, options);
                self.check_text(match length {
                    u64::MAX => TextLength::AtLeast(length),
                    exact => TextLength::Exactly(exact),
                })
            }
            Shape::BitText | Shape::BitBytes => {
                let length = blc::encoded_length(store, term);
                if length > self.bit_limit.get() {
                    return Err(EncodingTooLong { length, limit: self.bit_limit }.into());
                }
                Ok(())
            }
        }
    }

    fn check_text(&self, length: TextLength) -> Result<(), Error> {
        if length.bytes() > self.text_limit.get() {
            return Err(TextTooLong { length, limit: self.text_limit }.into());
        }
        Ok(())
    }

    /// Writes the term, and nothing after it, without building its text or
    /// encoding in memory. The limits are not looked at here: see
    /// [`check`](Self::check).
    ///
    /// # Errors
    ///
    /// Fails if the writer does.
    pub fn write(&self, store: &TermStore, term: TermId, writer: &mut dyn Write) -> io::Result<()> {
        match self.format.shape() {
            Shape::Named => {
                let names = self.names();
                named::write_with(store, term, self.named_options(&names), writer)
            }
            Shape::DeBruijn(base) => {
                let options = de_bruijn::PrintOptions { base, lambda: self.lambda };
                de_bruijn::write_with(store, term, options, writer)
            }
            Shape::BitText => blc::write_text(store, term, writer),
            Shape::BitBytes => blc::write(store, term, writer),
        }
    }

    /// Checks the term against the limits and writes it, as a line of its
    /// own if the format is text.
    ///
    /// # Errors
    ///
    /// Fails if the term is over a limit, before anything is written, and
    /// if the writer fails.
    pub fn write_line(
        &self,
        store: &TermStore,
        term: TermId,
        writer: &mut dyn Write,
    ) -> Result<(), Error> {
        self.check(store, term)?;
        self.write(store, term, writer)?;
        if self.format.is_text() {
            writer.write_all(b"\n")?;
        }
        Ok(())
    }

    /// Writes the term as a JSON string, without building its text in
    /// memory. The limits are not looked at here: see
    /// [`check`](Self::check).
    ///
    /// # Errors
    ///
    /// Fails if the format is not text, and if the writer fails.
    pub fn write_json<Writer: Write>(
        &self,
        store: &TermStore,
        term: TermId,
        json: &mut JsonWriter<Writer>,
    ) -> Result<(), Error> {
        if !self.format.is_text() {
            return Err(Error::usage(format!(
                "a term in {} is bytes, which a JSON document cannot hold",
                self.format
            )));
        }
        json.string_from(|writer| self.write(store, term, writer))?;
        Ok(())
    }

    fn names(&self) -> Vec<&str> {
        self.free_variables.iter().map(String::as_str).collect()
    }

    fn named_options<'names>(&self, names: &'names [&'names str]) -> named::PrintOptions<'names> {
        named::PrintOptions { free_variables: names, lambda: self.lambda }
    }
}
