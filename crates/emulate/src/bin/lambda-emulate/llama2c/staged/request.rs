//! What a staged run is asked for: its options, as clap reads them from
//! the command line, and the policies it runs under by default.

use clap::{ArgGroup, Args};
use lambda_emulate::TokenId;
use lambda_emulate::llama2c::BEGINNING;
use lambda_emulate::run::ComponentPolicy;
use lambda_library::components::control::sample::TableOptions;
use lambda_library::components::display::grid::Shape;
use lambda_library::components::display::interleaved::Cycles;
use lambda_term::option::named_option;

use crate::values::{self, End};

/// The definition of the model a run computes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Definition {
    /// The library's Llama on integers.
    Integer,
    /// The float pass on the library's binary32 components.
    Float,
}

named_option! {
    Definition: "pass" {
        Integer => "integer",
        Float => "float",
    }
}

/// What a run in a window is, by default: its loop, chosen or drawn,
/// descended into, the window's bookkeeping reduced as terms, the step and
/// the choice or the draw native.
pub const WINDOW_POLICY: &str = "native,model_llama_window=descend,model_llama_drawn=descend,\
                             model_llama_shown=descend,model_llama_drawn_shown=descend,\
                             generate_window_place=reduce,generate_window_next=reduce,\
                             display_text_append=reduce,display_interleaved_append=reduce";

/// What every product, the tokenizer and the choice are, by default.
pub const POLICY: &str = "native,model_llama_apply=compare,float_matrix_apply=compare,\
                      token_encode=compare,token_decode=compare,model_llama_choose=compare,\
                      sample_logits=compare";

/// What `--journal` asks of the run's journal.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum JournalCheck {
    /// Every application rebuilt and reduced alone.
    Check,
    /// Every application reduced twice in a row, to see what it touched.
    Touched,
}

named_option! {
    JournalCheck: "journal check" {
        Check => "check",
        Touched => "touched",
    }
}

/// Run a llama2.c model staged on the library's components
///
/// Every operation of the model's integer or float definition is a
/// component application, the prompt is encoded and every token decoded
/// by the library's tokenizer, and the integer pass's next token is
/// chosen by the library's components: each application computed
/// natively, reduced as its term, or both and compared, as the policy
/// says. Every position's scores are also computed by the plain native
/// pass and must be the same, bit for bit. Prints the text as it goes,
/// then the ledger of every component.
///
/// With `--window` it generates in a rolling window instead, as one
/// application of the integer pass's whole loop; with `--show` that loop
/// shows its text on a page of a display. An option a run would ignore
/// is refused: the ledger, the run's term and its timelapse belong to a
/// run of its steps, the end, the program and the page to a run in a
/// window.
#[derive(Args, Debug)]
#[command(
    group(ArgGroup::new("journal_users").args(["journal", "write_chain", "timelapse"]).multiple(true)),
    after_help = "Needs: models/stories260K/stories260K.bin and models/stories260K/tok512.bin (docs/models.md).\n\
                        Example: lambda-emulate llama2c staged models/stories260K/stories260K.bin \
                        models/stories260K/tok512.bin --tokens 2"
)]
pub struct Staged {
    /// The model's checkpoint, llama2.c's legacy `f32` format
    pub checkpoint: String,
    /// The model's tokenizer, llama2.c's format
    pub tokenizer: String,
    /// The prompt
    #[arg(long, default_value = "Once upon a time")]
    pub prompt: String,
    /// How many tokens to generate after the prompt
    #[arg(long, default_value_t = 4)]
    pub tokens: usize,
    /// What each component is, `rest,name=rule,…`: a rule for every
    /// component not named and one for each named, a rule `native`,
    /// `reduce`, `compare`, `descend` or `sample:N`. By default every
    /// product of a matrix with a vector, the tokenizer's two components
    /// and the integer pass's choice are compared and the rest is native;
    /// in a window, the loop is descended into, the window's bookkeeping
    /// reduced and the rest native
    #[arg(long)]
    policy: Option<ComponentPolicy>,
    /// The definition: `integer`, the library's Llama at stories260K's
    /// widths, or `float`, the float pass on the library's binary32
    /// components, which chooses natively
    #[arg(long = "pass", default_value_t = Definition::Integer)]
    pub definition: Definition,
    /// Draw every token by the library's sampler at this temperature;
    /// zero takes the first greatest logit
    #[arg(long, default_value_t = 0.0)]
    pub temperature: f64,
    /// The seed of the sampler
    #[arg(long, default_value_t = 1, requires = "temperature")]
    pub seed: u64,
    /// The bits of the sampler's table of weights
    #[arg(long, default_value_t = TableOptions::DEFAULT.power, requires = "temperature")]
    pub power: u32,
    /// Read the evidence of earlier runs from this file, if it exists:
    /// every component that agreed at a position after the first and never
    /// disagreed is computed natively, and every other one the policy
    /// would compute natively is compared; the run's ledger is added and
    /// written back
    #[arg(long, conflicts_with = "window")]
    pub ledger: Option<String>,
    /// `check` rebuilds every application from the journal, reduces each
    /// alone and checks its recorded result; `touched` reduces every
    /// application twice in a row in a session made from the run's term,
    /// and states which touched the session, on an interleaved display
    /// alone; `check` is not for a shown run
    #[arg(long, requires_if("touched", "show_cycles"))]
    journal: Option<JournalCheck>,
    /// Build the whole run as one term if it takes no more nodes, reduce
    /// it, and check it takes the run's beta-steps and one a binding
    #[arg(long, conflicts_with = "window", requires = "journal_users")]
    pub chain_limit: Option<u64>,
    /// Build the run's term at this beta-step of the run
    #[arg(long, conflicts_with = "window", requires = "journal")]
    pub term_at: Option<u64>,
    /// Write that term in binary lambda calculus, if it takes no more than
    /// 2²⁹ bits
    #[arg(long, requires = "term_at")]
    pub write_term: Option<String>,
    /// Write the run's term at its start, the program the session ran, in
    /// packed binary lambda calculus, read it back and reduce it on the
    /// plain machine, checking it reaches the run's results
    #[arg(long, conflicts_with = "window")]
    pub write_chain: Option<String>,
    /// Draw the run's term at evenly spaced beta-steps into PNG frames in
    /// this directory
    #[arg(long, conflicts_with = "window")]
    pub timelapse: Option<String>,
    /// How many frames the timelapse draws
    #[arg(long, default_value_t = 100, requires = "timelapse")]
    pub timelapse_frames: u64,
    /// The size of a timelapse frame, `WxH`
    #[arg(long, value_parser = values::size, default_value = "1280x720", requires = "timelapse")]
    pub timelapse_size: (u32, u32),
    /// Generate in a rolling window of `W` positions that keeps `K` tokens
    /// when it rolls, `W,K`
    #[arg(long, value_parser = values::window)]
    pub window: Option<(u64, u64)>,
    /// The token a run in a window stops before, or `none`; the beginning
    /// token by default
    #[arg(long, requires = "window")]
    end: Option<End>,
    /// Write the model with the same options as a program in binary lambda
    /// calculus, as the characters `0` and `1`, that reads its prompt and
    /// writes its continuation as bytes; with `--show`, the program that
    /// shows the same text on the same page, not on an interleaved display;
    /// a program chooses the first greatest score, so not with
    /// `--temperature`
    #[arg(long, requires = "window", conflicts_with_all = ["temperature", "show_cycles"])]
    pub write_program: Option<String>,
    /// Show the text on a page of `COLUMNSxROWS` cells of unscii-8's
    /// printable characters, every token decoded and appended to the page
    #[arg(long, value_parser = values::page, requires = "window")]
    pub show: Option<Shape>,
    /// Draw the prompt's page and the page after every token, made from
    /// the journal, into this directory
    #[arg(long, requires = "show")]
    pub show_frames: Option<String>,
    /// Show the text on an interleaved display of this many cycles a pixel
    #[arg(long, value_parser = values::cycles, requires = "show")]
    pub show_cycles: Option<Cycles>,
}

impl Staged {
    /// The policy asked for, or the default of a run in a window or of a
    /// run of its steps.
    pub fn policy(&self) -> ComponentPolicy {
        self.policy.clone().unwrap_or_else(|| {
            let default = if self.window.is_some() { WINDOW_POLICY } else { POLICY };
            default.parse().expect("the default policies parse")
        })
    }

    /// Whether every application is rebuilt from the journal and checked.
    pub fn checks_journal(&self) -> bool {
        self.journal == Some(JournalCheck::Check)
    }

    /// Whether the run states what each application touched.
    pub fn touched(&self) -> bool {
        self.journal == Some(JournalCheck::Touched)
    }

    /// What the options ask that no run does, where it depends on an
    /// option's value, which clap's attributes cannot see.
    pub fn conflict(&self) -> Option<&'static str> {
        if self.window.is_some() && self.definition == Definition::Float {
            return Some("a window runs the integer pass alone: --pass float takes no --window");
        }
        if self.show.is_some() && self.checks_journal() {
            return Some("a shown run's journal is not checked: --journal check takes no --show");
        }
        None
    }

    /// The token a run in a window stops before, if any.
    pub fn end(&self) -> Option<TokenId> {
        self.end.map_or(Some(BEGINNING), |end| end.0)
    }
}
