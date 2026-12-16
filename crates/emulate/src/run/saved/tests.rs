//! Runs saved and found again, and runs saved for something else.

use lambda_library::StandardLibrary;

use super::{RunKey, SavedRun, SavedRunError};
use crate::model::TokenId;
use crate::run::journal::JournalFileError;
use crate::run::journal::tests::{journal_of, rows_compared, weights};

/// A run of two positions of a small Llama, its products descended into.
fn saved_run() -> SavedRun {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let journal = journal_of(&mut library, &weights(), rows_compared, &[3, 1]);
    SavedRun {
        prompt: vec![TokenId::new(1), TokenId::new(3)],
        tokens: vec![TokenId::new(1), TokenId::new(4), TokenId::new(500)],
        steps: 4,
        journal,
    }
}

/// The key of a run of `model` with `prompt`.
fn key_of(model: &[u8], prompt: &str) -> RunKey {
    RunKey::builder().part("model", model).part("prompt", prompt.as_bytes()).finish()
}

/// A directory of its own for the test `name`.
fn directory(name: &str) -> std::path::PathBuf {
    let directory =
        std::env::temp_dir().join(format!("lambda-saved-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    directory
}

/// Whether two runs hold the same tokens, steps and journal.
fn same(read: &SavedRun, written: &SavedRun) -> bool {
    (&read.prompt, &read.tokens, read.steps) == (&written.prompt, &written.tokens, written.steps)
        && read.journal.to_bytes() == written.journal.to_bytes()
}

#[test]
fn a_saved_run_is_found_again_under_its_key() {
    let run = saved_run();
    let key = key_of(b"weights", "Once upon a time,");
    let bytes = run.to_bytes(key).expect("complete");
    assert!(same(&SavedRun::from_bytes(&bytes, key).expect("read"), &run));
    let directory = directory("found");
    assert_eq!(SavedRun::load(&directory, key).map(|run| run.is_some()), Ok(false));
    let path = run.save(&directory, key).expect("saved");
    assert_eq!(path, SavedRun::path_in(&directory, key));
    let loaded = SavedRun::load(&directory, key).expect("read").expect("there");
    assert!(same(&loaded, &run));
    // Saved again over itself, as processes that run at once do.
    run.save(&directory, key).expect("saved again");
    let files: Vec<_> = std::fs::read_dir(&directory).expect("listed").collect();
    assert_eq!(files.len(), 1, "one whole file and no parts left");
    std::fs::remove_dir_all(&directory).expect("removed");
}

#[test]
fn a_run_saved_from_other_inputs_is_refused() {
    let run = saved_run();
    let key = key_of(b"weights", "Once upon a time,");
    // A byte of the model, a byte of the prompt, or a byte moved from one
    // part to the next is another key.
    let others = [
        key_of(b"weightz", "Once upon a time,"),
        key_of(b"weights", "Once upon a time."),
        key_of(b"weights ", "Once upon a time,"),
        RunKey::builder().part("model", b"weightsO").part("prompt", b"nce upon a time,").finish(),
        RunKey::builder().part("model", b"weights").finish(),
    ];
    let bytes = run.to_bytes(key).expect("complete");
    let directory = directory("refused");
    run.save(&directory, key).expect("saved");
    for other in others {
        assert_ne!(other, key);
        assert_eq!(
            SavedRun::from_bytes(&bytes, other).err(),
            Some(SavedRunError::OtherRun { saved: key, asked: other })
        );
        // Under another key it is not where the key looks: the run is made
        // again.
        assert_eq!(SavedRun::load(&directory, other).map(|run| run.is_some()), Ok(false));
    }
    // A file under the right name holding another run's bytes is refused.
    let other = others[0];
    std::fs::copy(SavedRun::path_in(&directory, key), SavedRun::path_in(&directory, other))
        .expect("copied");
    assert_eq!(
        SavedRun::load(&directory, other).err(),
        Some(SavedRunError::OtherRun { saved: key, asked: other })
    );
    std::fs::remove_dir_all(&directory).expect("removed");
}

#[test]
fn the_key_of_this_program_digests_its_executable() {
    let key = RunKey::builder().part("model", b"weights").executable().expect("read").finish();
    let again = RunKey::builder().part("model", b"weights").executable().expect("read").finish();
    assert_eq!(key, again);
    assert_ne!(key, RunKey::builder().part("model", b"weights").finish());
    assert_eq!(key.to_string().len(), 32);
    assert_eq!(RunKey::new(key.get()), key);
}

#[test]
fn bytes_that_are_not_a_saved_run_are_refused_with_what_is_wrong() {
    let run = saved_run();
    let key = key_of(b"weights", "Once upon a time,");
    let bytes = run.to_bytes(key).expect("complete");
    assert_eq!(SavedRun::from_bytes(b"", key).err(), Some(SavedRunError::NotASavedRun));
    assert_eq!(SavedRun::from_bytes(&bytes[1..], key).err(), Some(SavedRunError::NotASavedRun));
    let mut later = bytes.clone();
    later[super::MAGIC.len()] = 2;
    assert_eq!(
        SavedRun::from_bytes(&later, key).err(),
        Some(SavedRunError::Version { found: 2, read: super::VERSION })
    );
    let header = super::MAGIC.len() + 4 + 16;
    for end in super::MAGIC.len()..header + 12 {
        assert!(
            matches!(
                SavedRun::from_bytes(&bytes[..end], key),
                Err(SavedRunError::Truncated { .. })
            ),
            "cut at {end}"
        );
    }
    // A count of tokens past the end.
    let mut counted = bytes.clone();
    counted[header..header + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(matches!(
        SavedRun::from_bytes(&counted, key),
        Err(SavedRunError::Truncated { what: "tokens", .. })
    ));
    // The journal cut short is the journal's error.
    let cut = SavedRun::from_bytes(&bytes[..bytes.len() - 1], key).err();
    assert!(
        matches!(cut, Some(SavedRunError::Journal(JournalFileError::Truncated { .. }))),
        "{cut:?}"
    );
    let errors = [
        SavedRunError::NotASavedRun,
        SavedRunError::OtherRun { saved: RunKey::new(1), asked: RunKey::new(2) },
        SavedRunError::Truncated { offset: 7, what: "the key" },
        SavedRunError::Io { path: "runs/run.saved".to_owned(), message: "denied".to_owned() },
    ];
    let messages: Vec<String> = errors.iter().map(ToString::to_string).collect();
    assert!(messages[1].contains(&RunKey::new(1).to_string()));
    assert!(messages[2].contains("byte 7") && messages[2].contains("the key"));
    assert!(messages[3].contains("runs/run.saved"));
}
