//! `lambda measure`: the sizes of a term, and what reducing it costs.
//!
//! | file            | what it does                                          |
//! |-----------------|-------------------------------------------------------|
//! | `sizes.rs`      | how large the term is, in every way it can be written |
//! | `reductions.rs` | what reducing it costs, on every engine               |

mod reductions;
mod sizes;

use clap::Args;

use crate::choice::choice;
use crate::engine::{Engine, ReadBackLimit, read_back_limit};
use crate::error::Error;
use crate::help::{with_default, wrap};
use crate::limit::Limit;
use crate::picture::Style;
use crate::report::JsonWriter;
use crate::status::ExitStatus;
use crate::stream::Streams;
use crate::term::{DEFAULT_TEXT_LIMIT, InputArguments};

/// What `lambda measure --help` says the command is for.
#[must_use]
pub fn description() -> String {
    wrap(
        "Report the sizes of a term and, on request, what reducing it costs.\n\n\
         The sizes are those of the term as a tree and as it is stored, with equal \
         subterms shared; of its text in each notation and its binary encoding; and of \
         its diagram. All are worked out on the stored term and cost no more than \
         reading it once, however large the numbers are. A number too large to count \
         is reported as a lower bound: `at least` in text, {\"at_least\": n} in JSON.\n\n\
         With --reduce the term is also reduced by the machine, by the stepper in the \
         order of each strategy and by the specification, each on a copy of its own, \
         and what each run counted is reported. A run that does not finish is \
         reported as such and does not change the exit status.",
    )
}

/// The command line of `lambda measure`.
#[derive(Args, Debug)]
#[command(after_help = "Example:\n\
                  \x20\x20$ lambda measure 'λf x. f (f x)'\n\
                  \x20\x20tree nodes         7\n\
                  \x20\x20graph nodes        6\n\
                  \x20\x20variables          3\n\
                  \x20\x20height             4\n\
                  \x20\x20free depth         0\n\
                  \x20\x20normal form        yes\n\
                  \x20\x20named bytes        14\n\
                  \x20\x20de bruijn 0 bytes  13\n\
                  \x20\x20de bruijn 1 bytes  13\n\
                  \x20\x20blc bits           16\n\
                  \x20\x20blc bytes          2\n\
                  \x20\x20diagram width      11\n\
                  \x20\x20diagram height     9\n\
                  \x20\x20diagram segments   9")]
pub struct Arguments {
    /// Where the term comes from.
    #[command(flatten)]
    pub input: InputArguments,

    /// The style of the diagram that is measured
    #[arg(
        long,
        value_name = "STYLE",
        default_value_t = Style::Standard,
        value_parser = choice::<Style>(Style::NAMES),
        help_heading = "Measurement"
    )]
    pub style: Style,

    /// How far the length of the named text is followed, in bytes, or `unlimited`
    ///
    /// Past this the length may be reported as a lower bound
    #[arg(
        long,
        value_name = "BYTES",
        default_value_t = DEFAULT_TEXT_LIMIT,
        help_heading = "Measurement"
    )]
    pub text_limit: Limit,

    /// Also reduce the term with every engine and report what each run cost
    #[arg(long, help_heading = "Reduction")]
    pub reduce: bool,

    /// With --reduce, the most beta-steps each run may take, or `unlimited`.
    #[arg(
        long,
        value_name = "STEPS",
        requires = "reduce",
        help = with_default(
            "With --reduce, the most beta-steps each run may take, or `unlimited`",
            Engine::default_fuels()
        ),
        help_heading = "Reduction"
    )]
    pub fuel: Option<Limit>,

    /// With --reduce, the most steps the machine may take reading back.
    #[arg(
        long,
        value_name = "STEPS",
        requires = "reduce",
        help = with_default(
            "With --reduce, the most steps the machine may take reading back, or `unlimited`",
            ReadBackLimit::DEFAULT.get()
        ),
        help_heading = "Reduction"
    )]
    pub read_back: Option<Limit>,

    /// Report as JSON
    #[arg(long, help_heading = "Output")]
    pub json: bool,
}

/// Carries out `lambda measure`.
///
/// # Errors
///
/// Fails if the term cannot be read or the report cannot be written.
pub fn run(arguments: &Arguments, streams: &mut Streams<'_>) -> Result<ExitStatus, Error> {
    let loaded = arguments.input.load(streams.input)?;
    let sizes = sizes::measure(&loaded, arguments.style, arguments.text_limit);
    let reductions = match arguments.reduce {
        true => {
            let read_back = arguments.read_back.map_or(ReadBackLimit::DEFAULT, read_back_limit);
            reductions::measure(&loaded, arguments.fuel, read_back)?
        }
        false => Vec::new(),
    };
    if arguments.json {
        let mut json = JsonWriter::new(&mut *streams.output);
        json.begin_object()?;
        sizes.write_members(&mut json)?;
        if arguments.reduce {
            json.key("reductions")?;
            json.begin_array()?;
            for reduction in &reductions {
                reduction.write_json(&mut json)?;
            }
            json.end_array()?;
        }
        json.end_object()?;
    } else {
        sizes.write_text(streams.output, "")?;
        for reduction in &reductions {
            reduction.write_text(streams.output)?;
        }
    }
    Ok(ExitStatus::Success)
}
