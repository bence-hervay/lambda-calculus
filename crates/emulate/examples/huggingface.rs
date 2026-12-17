//! Generates a few tokens from a Llama released on Hugging Face, read
//! from its directory by this crate's own readers, with the float pass,
//! greedily:
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example huggingface -- \
//!     models/SmolLM2-135M "The capital of France is"
//! ```
//!
//! `lambda-emulate llama token` runs a step of the same model as terms.

use std::path::Path;

use lambda_emulate::huggingface::tokenizer::read_tokenizer_file;
use lambda_emulate::huggingface::{Checkpoint, LlamaTensors, pipeline, read_config};
use lambda_emulate::sampling::first_greatest;
use lambda_emulate::{FloatForward, TokenId, safetensors};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [directory, prompt] = arguments.as_slice() else {
        return Err("DIRECTORY PROMPT".into());
    };
    let read = |name: &str| std::fs::read(Path::new(directory).join(name));
    let config = read_config(&read("config.json")?)?;
    let bytes = read("model.safetensors")?;
    let file = safetensors::read(&bytes)?;
    let model = LlamaTensors::new(&config, &Checkpoint::single(&file))?.float_model(&config)?;
    let pipeline = pipeline(&read_tokenizer_file(&read("tokenizer.json")?)?)?;
    let mut tokens = pipeline.encode(prompt);
    let given = tokens.len();
    let mut forward = FloatForward::new(&model);
    for position in 0..given + 8 {
        let logits = forward.step(tokens[position])?;
        if position + 1 >= given {
            tokens.push(TokenId::new(u32::try_from(first_greatest(logits))?));
        }
    }
    println!("{}", String::from_utf8_lossy(&pipeline.decode(&tokens)?));
    Ok(())
}
