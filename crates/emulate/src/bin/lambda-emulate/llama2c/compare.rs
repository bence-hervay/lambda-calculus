//! `llama2c compare`: two files of logits held against each other.

use std::path::{Path, PathBuf};

use clap::Args;
use lambda_emulate::TokenId;
use lambda_emulate::validation::{LogitsFile, compare, read_logits};

use super::files::read;
use crate::failure::Failure;

/// Compare two files of logits and say how far they agree
///
/// Both are in the `LGTS` format: the reference's from `dump_logits`
/// (scripts/reference), the candidate's from `llama2c generate --logits`.
#[derive(Args, Debug)]
#[command(
    after_help = "Needs: two files of logits (docs/models.md says how the reference's is made).\n\
                        Example: lambda-emulate llama2c compare reference.lgts ours.lgts"
)]
pub struct Compare {
    /// The reference's logits
    reference: PathBuf,
    /// The logits held against them
    candidate: PathBuf,
}

impl Compare {
    /// Prints how far the files agree, and whether they fed the same
    /// tokens.
    pub fn run(&self) -> Result<(), Failure> {
        let logits = |path: &Path| -> Result<LogitsFile, Failure> {
            Ok(read_logits(&read(path)?).map_err(|error| format!("{}: {error}", path.display()))?)
        };
        let (reference, candidate) = (logits(&self.reference)?, logits(&self.candidate)?);
        let comparison = compare(&reference, &candidate).map_err(|error| error.to_string())?;
        println!("{comparison}");
        let tokens = |file: &LogitsFile| {
            file.records.iter().map(|record| record.token).collect::<Vec<TokenId>>()
        };
        println!("fed tokens identical: {}", tokens(&reference) == tokens(&candidate));
        Ok(())
    }
}
