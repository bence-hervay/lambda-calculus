//! Generates from a llama2.c model, read from its checkpoint and tokenizer
//! by this crate's own readers, with the float pass, greedily:
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example llama2c -- \
//!     models/stories260K/stories260K.bin models/stories260K/tok512.bin "Once upon a time"
//! ```
//!
//! `lambda-emulate llama2c staged` runs the same model on the library's
//! components, every application native, reduced as its term or both.

use lambda_emulate::llama2c::{
    BEGINNING, EncodeOptions, decode, encode, read_checkpoint, read_tokenizer, vocabulary,
};
use lambda_emulate::sampling::first_greatest;
use lambda_emulate::{FloatForward, TokenId};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [checkpoint, tokenizer, prompt] = arguments.as_slice() else {
        return Err("CHECKPOINT TOKENIZER PROMPT".into());
    };
    let model = read_checkpoint(&std::fs::read(checkpoint)?)?.model;
    let pieces = read_tokenizer(&std::fs::read(tokenizer)?, model.shape().vocabulary())?;
    let vocabulary = vocabulary(&pieces)?;
    let prompt = encode(&vocabulary, prompt.as_bytes(), EncodeOptions::PROMPT);
    let mut forward = FloatForward::new(&model);
    let (mut token, mut text) = (prompt[0], Vec::new());
    for position in 0..model.shape().context() {
        let logits = forward.step(token)?;
        let next = match prompt.get(position + 1) {
            Some(&given) => given,
            None => TokenId::new(u32::try_from(first_greatest(logits))?),
        };
        if next == BEGINNING {
            break;
        }
        decode(&vocabulary, token, next, &mut text)?;
        token = next;
    }
    println!("{}", String::from_utf8_lossy(&text));
    Ok(())
}
