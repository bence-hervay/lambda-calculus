//! One step of `BitNet` b1.58, read from its directory by this crate's own
//! readers, with its pass in binary64: the best token after a prompt.
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example bitnet -- \
//!     models/bitnet-b1.58-2B-4T "The capital of France is"
//! ```
//!
//! `lambda-emulate bitnet token` runs the same step as terms.

use std::path::Path;

use lambda_emulate::bitnet::{BitNetForward, BitNetModel};
use lambda_emulate::huggingface::bitnet::{BitNetTensors, read_config};
use lambda_emulate::huggingface::tokenizer::read_tokenizer_file;
use lambda_emulate::huggingface::{Checkpoint, pipeline};
use lambda_emulate::sampling::first_greatest;
use lambda_emulate::{TokenId, safetensors};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [directory, prompt] = arguments.as_slice() else {
        return Err("DIRECTORY PROMPT".into());
    };
    let read = |name: &str| std::fs::read(Path::new(directory).join(name));
    let config = read_config(&read("config.json")?)?;
    let bytes = read("model.safetensors")?;
    let file = safetensors::read(&bytes)?;
    let tensors = BitNetTensors::new(&config, &Checkpoint::single(&file))?;
    let model = BitNetModel::new(&config, &tensors)?;
    let pipeline = pipeline(&read_tokenizer_file(&read("tokenizer.json")?)?)?;
    let mut forward = BitNetForward::<f64>::new(&model);
    let mut best = TokenId::new(0);
    for &token in &pipeline.encode(prompt) {
        best = TokenId::new(u32::try_from(first_greatest(forward.step(token)?))?);
    }
    println!("{prompt}{}", String::from_utf8_lossy(&pipeline.decode(&[best])?));
    Ok(())
}
