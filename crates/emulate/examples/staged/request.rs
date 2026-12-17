//! What a staged run is asked for: its options, read from the command
//! line, and the policies it runs under by default.

use lambda_emulate::TokenId;
use lambda_emulate::llama2c::BEGINNING;
use lambda_emulate::run::ComponentPolicy;
use lambda_library::components::control::sample::TableOptions;
use lambda_library::components::display::grid::Shape;
use lambda_library::components::display::interleaved::Cycles;
use lambda_term::option::named_option;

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

/// What the run is asked for.
pub struct Request {
    pub checkpoint: String,
    pub tokenizer: String,
    pub prompt: String,
    pub tokens: usize,
    pub policy: ComponentPolicy,
    pub definition: Definition,
    pub temperature: f64,
    pub seed: u64,
    pub power: u32,
    pub ledger: Option<String>,
    pub journal: bool,
    pub touched: bool,
    pub chain_limit: Option<u64>,
    pub term_at: Option<u64>,
    pub write_term: Option<String>,
    pub write_chain: Option<String>,
    pub timelapse: Option<String>,
    pub timelapse_frames: u64,
    pub timelapse_size: (u32, u32),
    pub window: Option<(u64, u64)>,
    pub end: Option<TokenId>,
    pub write_program: Option<String>,
    pub show: Option<Shape>,
    pub show_frames: Option<String>,
    pub show_cycles: Option<Cycles>,
}

pub fn request(arguments: &[String]) -> Result<Request, String> {
    let [checkpoint, tokenizer, options @ ..] = arguments else {
        return Err("CHECKPOINT TOKENIZER [--prompt TEXT] [--tokens N] [--pass PASS] \
                    [--policy POLICY] [--temperature T] [--seed S] [--power P] \
                    [--ledger FILE] [--journal check|touched] [--chain-limit NODES] \
                    [--term-at BETA-STEPS] [--write-term FILE] [--write-chain FILE] \
                    [--timelapse DIRECTORY [--timelapse-frames N] [--timelapse-size WxH]] \
                    [--window W,K] [--end TOKEN|none] [--write-program FILE] \
                    [--show COLUMNSxROWS [--show-frames DIRECTORY] [--show-cycles S]]"
            .to_owned());
    };
    let mut request = Request {
        checkpoint: checkpoint.clone(),
        tokenizer: tokenizer.clone(),
        prompt: "Once upon a time".to_owned(),
        tokens: 4,
        policy: POLICY.parse().map_err(|error| format!("{error}"))?,
        definition: Definition::Integer,
        temperature: 0.0,
        seed: 1,
        power: TableOptions::DEFAULT.power,
        ledger: None,
        journal: false,
        touched: false,
        chain_limit: None,
        term_at: None,
        write_term: None,
        write_chain: None,
        timelapse: None,
        timelapse_frames: 100,
        timelapse_size: (1280, 720),
        window: None,
        end: Some(BEGINNING),
        write_program: None,
        show: None,
        show_frames: None,
        show_cycles: None,
    };
    let mut policy_given = false;
    fn count<T: std::str::FromStr>(value: &str) -> Result<T, String> {
        value.parse().map_err(|_| format!("`{value}` is no count"))
    }
    for pair in options.chunks(2) {
        let [option, value] = pair else {
            return Err(format!("`{}` needs a value", pair[0]));
        };
        match option.as_str() {
            "--prompt" => request.prompt.clone_from(value),
            "--tokens" => request.tokens = count(value)?,
            "--pass" => request.definition = value.parse().map_err(|error| format!("{error}"))?,
            "--policy" => {
                request.policy = value.parse().map_err(|error| format!("{error}"))?;
                policy_given = true;
            }
            "--temperature" => {
                request.temperature =
                    value.parse().map_err(|_| format!("`{value}` is no temperature"))?;
            }
            "--seed" => request.seed = count(value)?,
            "--power" => request.power = count(value)?,
            "--ledger" => request.ledger = Some(value.clone()),
            "--journal" if value == "check" => request.journal = true,
            "--journal" if value == "touched" => request.touched = true,
            "--chain-limit" => request.chain_limit = Some(count(value)?),
            "--term-at" => request.term_at = Some(count(value)?),
            "--write-term" => request.write_term = Some(value.clone()),
            "--write-chain" => request.write_chain = Some(value.clone()),
            "--timelapse" => request.timelapse = Some(value.clone()),
            "--timelapse-frames" => request.timelapse_frames = count(value)?,
            "--timelapse-size" => {
                let (width, height) =
                    value.split_once('x').ok_or_else(|| format!("`{value}` is not WxH"))?;
                let pixels = |text: &str| text.parse().map_err(|_| format!("`{text}` is no size"));
                request.timelapse_size = (pixels(width)?, pixels(height)?);
            }
            "--window" => {
                let Some((width, keep)) = value.split_once(',') else {
                    return Err(format!("`{value}` is no window: W,K"));
                };
                request.window = Some((count(width)?, count(keep)?));
            }
            "--end" if value == "none" => request.end = None,
            "--end" => request.end = Some(TokenId::new(count(value)?)),
            "--write-program" => request.write_program = Some(value.clone()),
            "--show" => {
                let Some((columns, rows)) = value.split_once('x') else {
                    return Err(format!("`{value}` is no page: COLUMNSxROWS"));
                };
                request.show = Some(Shape { columns: count(columns)?, rows: count(rows)? });
            }
            "--show-frames" => request.show_frames = Some(value.clone()),
            "--show-cycles" => {
                let cycles = Cycles::new(count(value)?).map_err(|error| error.to_string())?;
                request.show_cycles = Some(cycles);
            }
            _ => return Err(format!("`{option}` is not an option")),
        }
    }
    if request.window.is_some() && !policy_given {
        request.policy = WINDOW_POLICY.parse().map_err(|error| format!("{error}"))?;
    }
    Ok(request)
}
