//! `llama generate`: a Llama's float pass, generating greedily.

use std::time::Instant;

use clap::Args;
use lambda_emulate::TokenId;
use lambda_emulate::float::argmax;

use super::compare::{Forward, Pass};
use super::reading::read_model;
use crate::failure::Failure;
use crate::files::read_ids;
use crate::values::Ids;

/// Generate greedily from a prompt's ids with a Llama's float pass
///
/// Feeds the prompt's ids and then each token it chooses, the greatest
/// score first, and prints the text of the tokens it generated.
#[derive(Args, Debug)]
#[command(after_help = "Needs: a Llama's directory (docs/models.md).\n\
                        Example: lambda-emulate llama generate models/SmolLM2-135M \
                        --ids 504,3575,282,4649,314 --tokens 16")]
pub struct Generate {
    /// The model's directory
    directory: String,
    /// The prompt's ids, between commas
    #[arg(long, required_unless_present = "case", conflicts_with = "case")]
    ids: Option<Ids>,
    /// A reference's case, whose `ids.txt` gives the prompt in its first line
    #[arg(long)]
    case: Option<String>,
    /// How many tokens to generate
    #[arg(long, default_value_t = 16)]
    tokens: usize,
    /// The pass, as `compare` names them
    #[arg(long, default_value_t = Pass::Float)]
    pass: Pass,
}

impl Generate {
    /// Prints the generated text.
    pub fn run(&self) -> Result<(), Failure> {
        let directory = self.directory.as_str();
        let (tokens, pass) = (self.tokens, self.pass);
        let prompt = match (&self.ids, &self.case) {
            (Some(ids), _) => ids.0.clone(),
            (None, Some(case)) => read_ids(case)?.0,
            (None, None) => Vec::new(),
        };
        let Some(&last) = prompt.last() else {
            return Err(Failure::from("no prompt: --ids or --case"));
        };
        let (model, pieces) = read_model(directory)?;
        let mut forward = Forward::new(&model, pass);
        let mut scores = Vec::new();
        let started = Instant::now();
        for &token in &prompt[..prompt.len() - 1] {
            forward.step(token, &mut scores)?;
        }
        let mut token = last;
        for _ in 0..tokens {
            forward.step(token, &mut scores)?;
            let narrowed: Vec<f32> = scores.iter().map(|&x| x as f32).collect();
            let best = argmax(&narrowed).and_then(|best| u32::try_from(best).ok()).unwrap_or(0);
            token = TokenId::new(best);
            let piece = pieces.get(token.index()).map_or(&b"?"[..], Vec::as_slice);
            print!("{}", String::from_utf8_lossy(piece));
        }
        println!();
        eprintln!(
            "{} positions of the {pass} pass in {:.1} s",
            prompt.len() - 1 + tokens,
            started.elapsed().as_secs_f64()
        );
        Ok(())
    }
}
