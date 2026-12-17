//! Where a run's files are found: a file the storyboard names by a
//! relative path is under a directory of models, so that a storyboard
//! names a model the same way on every machine, and a file that is not
//! there is reported with what to download and where it was looked for.

use std::fmt;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use super::RunStage;
use crate::source::SourceError;

/// One of the files a run reads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RunFile {
    /// The checkpoint, in llama2.c's format.
    Model,
    /// The tokenizer, in llama2.c's format.
    Tokenizer,
}

impl fmt::Display for RunFile {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Model => "model",
            Self::Tokenizer => "tokenizer",
        })
    }
}

/// Where a run's file that the storyboard names `written` is looked for:
/// as written if it is absolute, and otherwise under `models`, or under
/// the current directory if no directory of models is given.
#[must_use]
pub fn run_file_path(written: &Path, models: Option<&Path>) -> PathBuf {
    match models {
        Some(directory) if written.is_relative() => directory.join(written),
        Some(_) | None => written.to_owned(),
    }
}

/// The bytes of the file `file` of the run `run`, named `written`, looked
/// for under `models` as [`run_file_path`] says.
pub(super) fn read_run_file(
    (run, file): (&str, RunFile),
    written: &Path,
    models: Option<&Path>,
) -> Result<Vec<u8>, SourceError> {
    let looked_at = run_file_path(written, models);
    std::fs::read(&looked_at).map_err(|error| match error.kind() {
        ErrorKind::NotFound => SourceError::MissingFile {
            run: run.to_owned(),
            file,
            written: written.to_owned(),
            looked_at,
        },
        _ => SourceError::Run {
            stage: RunStage::Read,
            message: format!("{}: {error}", looked_at.display()),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_relative_file_is_under_the_models_directory_and_an_absolute_one_where_it_says() {
        let written = Path::new("stories260K/stories260K.bin");
        let models = Path::new("/srv/models");
        assert_eq!(
            run_file_path(written, Some(models)),
            Path::new("/srv/models/stories260K/stories260K.bin")
        );
        assert_eq!(run_file_path(written, None), written);
        let absolute = Path::new("/elsewhere/stories260K.bin");
        assert_eq!(run_file_path(absolute, Some(models)), absolute);
    }

    #[test]
    fn a_missing_file_says_what_to_download_and_where_it_was_looked_for() {
        let models = std::env::temp_dir().join("lambda-film-no-models-here");
        let written = Path::new("stories260K/tok512.bin");
        let Err(error) = read_run_file(("stories", RunFile::Tokenizer), written, Some(&models))
        else {
            panic!("there is no such file");
        };
        let looked_at = models.join(written);
        assert_eq!(
            error,
            SourceError::MissingFile {
                run: "stories".into(),
                file: RunFile::Tokenizer,
                written: written.to_owned(),
                looked_at: looked_at.clone(),
            }
        );
        let message = error.to_string();
        assert!(message.contains("stories260K/tok512.bin"), "{message}");
        assert!(message.contains(&looked_at.display().to_string()), "{message}");
    }

    #[test]
    fn a_file_that_is_there_is_read() {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let read =
            read_run_file(("stories", RunFile::Model), Path::new("Cargo.toml"), Some(manifest));
        assert_eq!(read.unwrap(), std::fs::read(manifest.join("Cargo.toml")).unwrap());
    }
}
