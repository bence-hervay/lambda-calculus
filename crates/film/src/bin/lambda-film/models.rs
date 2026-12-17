//! Where the files a run names by relative paths are: the directory of
//! models.

use std::path::PathBuf;

use clap::Args;

/// The variable that names the directory of models when `--models` does
/// not.
const VARIABLE: &str = "LAMBDA_MODELS";

/// The directory of models when neither `--models` nor the variable names
/// one: `models` in the current directory, as at the repository's root.
const DEFAULT: &str = "models";

/// The directory of models a command reads runs' files from.
#[derive(Args, Debug)]
pub struct Models {
    /// The directory under which the files a run names by relative paths
    /// are found; `$LAMBDA_MODELS` if not given, and `models` if that is
    /// not set
    #[arg(long = "models", value_name = "DIRECTORY")]
    directory: Option<PathBuf>,
}

impl Models {
    /// The directory: the one given, the variable's, or `models`.
    pub fn directory(&self) -> PathBuf {
        self.directory
            .clone()
            .or_else(|| std::env::var_os(VARIABLE).map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from(DEFAULT))
    }
}
