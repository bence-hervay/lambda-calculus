//! `llama inspect`: what a Llama's directory from Hugging Face holds.

use crate::seconds::seconds;
use std::time::Instant;

use clap::Args;
use lambda_emulate::huggingface::{LlamaConfig, LlamaTensors, read_config, tokenizer_parts};

use crate::failure::Failure;
use crate::files::read_file;
use crate::huggingface::{
    build, print_shape, print_tensors, read_checkpoint, read_checkpoint_bytes, read_tokenizer,
};

/// Inspect a Llama's directory: its configuration, tensors and tokenizer
///
/// Prints the shape and constants `config.json` gives, the table of the
/// tensors of the checkpoint with their types and sizes, the number of
/// parameters, and what `tokenizer.json` holds and converts to. The
/// checkpoint is `model.safetensors` if the directory has it, and
/// otherwise the files `model.safetensors.index.json` names, checked
/// against the index. Nothing in the directory is executed.
#[derive(Args, Debug)]
#[command(
    after_help = "Needs: config.json, the checkpoint and tokenizer.json of a Llama (docs/models.md).\n\
                        Example: lambda-emulate llama inspect models/SmolLM2-135M"
)]
pub struct Inspect {
    /// The model's directory
    directory: String,
    /// Also read every weight into a `FloatModel`, converted to `f32`,
    /// which takes four bytes a parameter
    #[arg(long)]
    float: bool,
}

impl Inspect {
    /// Prints what the directory holds.
    pub fn run(&self) -> Result<(), Failure> {
        let (directory, float) = (self.directory.as_str(), self.float);
        let config = read_config(&read_file(directory, "config.json")?)
            .map_err(|error| error.to_string())?;
        print_config(&config);
        let bytes = read_checkpoint_bytes(directory)?;
        let (files, checkpoint) = read_checkpoint(&bytes)?;
        if checkpoint.files().len() > 1 {
            println!("checkpoint of {} files, each holding what the index says", files.len());
        }
        print_tensors(&files, &checkpoint);
        let tensors = LlamaTensors::new(&config, &checkpoint).map_err(|error| error.to_string())?;
        println!(
            "every tensor is a weight of the model, and every weight a tensor of the checkpoint"
        );
        if float {
            let started = Instant::now();
            let model = tensors.float_model(&config).map_err(|error| error.to_string())?;
            let weights = model.weights();
            let layer_entries: usize = weights
                .layers
                .iter()
                .map(|layer| {
                    layer.attention_norm.len()
                        + layer.feed_forward_norm.len()
                        + [
                            &layer.query,
                            &layer.key,
                            &layer.value,
                            &layer.output,
                            &layer.gate,
                            &layer.up,
                            &layer.down,
                        ]
                        .iter()
                        .map(|matrix| matrix.entries().len())
                        .sum::<usize>()
                })
                .sum();
            let entries =
                weights.embedding.entries().len() + layer_entries + weights.final_norm.len();
            println!(
                "read into a FloatModel: {entries} weights of f32 in {}",
                seconds(started.elapsed())
            );
        }
        let tokenizer = read_tokenizer(directory)?;
        println!("tokenizer");
        println!("  vocabulary         {} tokens", tokenizer.model.vocabulary.len());
        println!("  merges             {}", tokenizer.model.merges.len());
        println!("  added tokens       {}", tokenizer.added_tokens.len());
        println!("  normalizers        {:?}", tokenizer.normalizers);
        println!("  pre-tokenizers     {:?}", tokenizer.pre_tokenizers);
        println!("  post-processors    {:?}", tokenizer.post_processors);
        println!("  decoders           {:?}", tokenizer.decoders);
        let parts =
            tokenizer_parts(&tokenizer).map_err(|error| format!("tokenizer.json: {error}"))?;
        println!("converted for the library, the byte-level alphabet undone");
        println!("  tokens             {}", parts.tokens.len());
        println!(
            "  merges             {}, each pair ranked by its place in the list",
            parts.merges.len()
        );
        println!("  splits             {:?}", parts.split);
        println!("  special tokens     {}", parts.special.len());
        println!("  shortcut           {}", parts.shortcut);
        let built = build(&tokenizer)?;
        let vocabulary = built.vocabulary();
        let agree = tokenizer
            .model
            .merges
            .iter()
            .all(|merge| vocabulary.pair(merge.left, merge.right) == Some(merge.merged));
        println!(
            "built into the library's tokenizer: {} pairs, {}",
            vocabulary.pair_count(),
            if agree && vocabulary.pair_count() == tokenizer.model.merges.len() {
                "each making the token the file names"
            } else {
                "NOT the tokens the file names"
            }
        );
        Ok(())
    }
}

/// Prints the configuration of a Llama.
fn print_config(config: &LlamaConfig) {
    print_shape(&config.shape, config.constants, config.beginning, &config.ends);
    println!("  tied embeddings    {}", config.tied_embeddings);
}
