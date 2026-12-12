//! `lambda tokens check`: bytes encoded and decoded back, natively and as
//! terms, every result compared, and what the terms took.

use std::io::{self, Write};
use std::path::PathBuf;

use clap::Args;
use lambda_library::TokenId;
use lambda_library::components::text::token::specification;
use lambda_reduce::Outcome;

use super::runs::{AsTerm, Operation, Terms, agreed, describe_byte, describe_token, status_of};
use super::{FuelArguments, TokensError, VocabularyArguments};
use crate::engine::Metrics;
use crate::error::Error;
use crate::help::wrap;
use crate::limit::Limit;
use crate::report::{JsonWriter, Record, Value};
use crate::status::ExitStatus;
use crate::stream::Streams;

/// What `lambda tokens check --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Encode bytes as the tokens of a vocabulary and decode the tokens back, natively and \
         as lambda terms, compare every result, and report what the terms took.\n\n\
         Natively, the library's specification encodes the input, and decodes the tokens; the \
         decoding must be the input. As terms, token_encode is applied to the term of the \
         vocabulary and the input, and token_decode to it and the native tokens, and each is \
         reduced on the machine; each must reduce to what the specification gives.\n\n\
         The output is the number of bytes and of tokens, and then each run as a term with \
         the machine's metrics. If two results differ, nothing is written and the exit status \
         is 5. If a run as a term reaches its limit on beta-steps, it is reported as \
         unfinished and the exit status is 3.",
    )
}

/// The command line of `lambda tokens check`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda tokens check hello.vocabulary hello.text | head -2\n\
                  \x20\x20bytes   5\n\
                  \x20\x20tokens  2")]
pub struct Arguments {
    /// The vocabulary and the limit on its term.
    #[command(flatten)]
    pub vocabulary: VocabularyArguments,

    /// The file of the bytes to encode, or `-` for standard input
    #[arg(value_name = "INPUT", default_value = "-")]
    pub input: PathBuf,

    /// The limit on each run as a term.
    #[command(flatten)]
    pub fuel: FuelArguments,

    /// Write one JSON document: the counts, and each run as a term with its metrics
    #[arg(long, help_heading = "Output")]
    pub json: bool,
}

/// Carries out `lambda tokens check`.
///
/// # Errors
///
/// Fails if the vocabulary or the input cannot be read, if the term of the
/// vocabulary is over its limit, if two results differ, or if the report
/// cannot be written. A run as a term that reaches its limit is no error:
/// it is the status [`ExitStatus::Unfinished`].
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    let (vocabulary, input) = arguments.vocabulary.read(&arguments.input, streams.input)?;
    let bytes = input.bytes;
    let tokens = specification::encode(&vocabulary, &bytes);
    let decoded = specification::decode_total(&vocabulary, &tokens);
    let position = bytes.iter().zip(&decoded).position(|(a, b)| a != b);
    let position =
        position.or_else(|| (bytes.len() != decoded.len()).then(|| bytes.len().min(decoded.len())));
    if let Some(position) = position {
        let input = bytes.get(position).copied();
        let decoded = decoded.get(position).copied();
        return Err(TokensError::RoundTrip { position, input, decoded }.into());
    }
    let mut terms = Terms::new(&vocabulary, arguments.vocabulary.nodes)?;
    let fuel = arguments.fuel.fuel();
    let term = terms.encoding(&bytes);
    let encoded = terms.run(Operation::Encode, term, fuel)?;
    let term = terms.decoding(&tokens);
    let decoded = terms.run(Operation::Decode, term, fuel)?;
    agreed(Operation::Encode, Some(tokens.clone()), Some(&encoded), describe_token)?;
    agreed(Operation::Decode, Some(bytes.clone()), Some(&decoded), describe_byte)?;
    let report = Report {
        bytes: &bytes,
        tokens: &tokens,
        encoded: &encoded,
        decoded: &decoded,
        fuel: arguments.fuel.limit(),
    };
    if arguments.json {
        report.write_json(streams.output)?;
    } else {
        report.write_text(streams.output)?;
    }
    let encoding = status_of(Operation::Encode, Some(&encoded), streams)?;
    let decoding = status_of(Operation::Decode, Some(&decoded), streams)?;
    Ok(if encoding == ExitStatus::Success { decoding } else { encoding })
}

/// The facts of a run as a term, and the machine's metrics if it ended.
type Facts = (Record, Option<Record>);

/// What `lambda tokens check` reports.
struct Report<'run> {
    bytes: &'run [u8],
    tokens: &'run [TokenId],
    encoded: &'run AsTerm<Vec<TokenId>>,
    decoded: &'run AsTerm<Vec<u8>>,
    fuel: Limit,
}

impl Report<'_> {
    /// The counts of the input and of its tokens.
    fn counts(&self) -> Record {
        let count = |length: usize| Value::Count(u64::try_from(length).unwrap_or(u64::MAX));
        Record::new()
            .with("bytes", count(self.bytes.len()))
            .with("tokens", count(self.tokens.len()))
    }

    /// The facts of a run as a term: its fuel and outcome, and the
    /// machine's metrics if it ended. `unlimited` is how no limit is
    /// written.
    fn run<Element>(&self, run: &AsTerm<Element>, unlimited: &Value) -> Facts {
        let fuel = match self.fuel {
            Limit::AtMost(steps) => Value::Count(steps),
            Limit::Unlimited => unlimited.clone(),
        };
        let mut facts = Record::new().with("fuel", fuel);
        let metrics = match run {
            Ok(ran) => {
                facts.push("outcome", Value::text(Outcome::<()>::FINISHED_NAME));
                Some(Metrics::Machine(ran.metrics).record())
            }
            Err(_) => {
                facts.push("outcome", Value::text(Outcome::<()>::OUT_OF_FUEL_NAME));
                None
            }
        };
        (facts, metrics)
    }

    /// The two runs as terms, each with its key and heading.
    fn runs(&self, unlimited: &Value) -> [(&'static str, &'static str, Facts); 2] {
        [
            ("encode", "encode as a term", self.run(self.encoded, unlimited)),
            ("decode", "decode as a term", self.run(self.decoded, unlimited)),
        ]
    }

    /// Writes the report as text: the counts, and each run under a heading
    /// of its own, after a blank line.
    fn write_text(&self, writer: &mut dyn Write) -> io::Result<()> {
        self.counts().write_text(writer, "")?;
        for (_, heading, (mut facts, metrics)) in self.runs(&Value::text(Limit::UNLIMITED)) {
            for (key, value) in metrics.iter().flat_map(Record::fields) {
                facts.push(key.clone(), value.clone());
            }
            writeln!(writer, "\n{heading}")?;
            facts.write_text(writer, "  ")?;
        }
        Ok(())
    }

    /// Writes the report as one JSON document: the counts, and each run as
    /// an object with its metrics, `null` if it did not end.
    fn write_json(&self, writer: &mut dyn Write) -> io::Result<()> {
        let mut json = JsonWriter::new(writer);
        json.begin_object()?;
        self.counts().write_members(&mut json)?;
        for (key, _, (facts, metrics)) in self.runs(&Value::Absent) {
            json.key(key)?;
            json.begin_object()?;
            facts.write_members(&mut json)?;
            json.key("metrics")?;
            match metrics {
                Some(metrics) => metrics.write_json(&mut json)?,
                None => json.null()?,
            }
            json.end_object()?;
        }
        json.end_object()
    }
}
