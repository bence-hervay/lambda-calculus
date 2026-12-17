//! The examples of the READMEs, run: under every `$ lambda …` line of a
//! `console` block, a README shows what the command really prints.
//!
//! Every README of the repository is read: the one at the top, the one of
//! the corpus and the one of every crate, so a README written tomorrow is
//! checked from the day it is written. Paths in an example are relative to
//! the root of the repository, where a reader runs it.

use std::path::{Path, PathBuf};

use crate::example::Example;
use crate::support::output;

/// The root of the repository.
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Every README of the repository, by its path from the root.
fn readmes() -> Vec<String> {
    let mut found = vec!["README.md".to_owned(), "corpus/README.md".to_owned()];
    let mut crates: Vec<String> = std::fs::read_dir(root().join("crates"))
        .expect("the crates directory is readable")
        .map(|entry| entry.expect("an entry of the crates directory").file_name())
        .map(|name| format!("crates/{}/README.md", name.to_str().expect("a Unicode name")))
        .filter(|path| root().join(path).exists())
        .collect();
    crates.sort();
    found.extend(crates);
    found
}

/// The examples of `lambda` in the `console` blocks of `markdown`, in
/// order. An example runs from its `$ lambda` line to the next `$` line or
/// the end of the block; the blank lines that separate it from the next
/// are not part of its output. A `$` line of another program ends the
/// example before it and is not run.
fn examples(markdown: &str) -> Vec<Example> {
    let mut found = Vec::new();
    let mut inside = false;
    let mut current: Option<(&str, Vec<&str>)> = None;
    for line in markdown.lines() {
        if !inside {
            inside = line == "```console";
            continue;
        }
        let ends_block = line == "```";
        if ends_block || line.starts_with("$ ") {
            if let Some((command, mut lines)) = current.take() {
                while lines.last() == Some(&"") {
                    lines.pop();
                }
                found.push(Example::new(command, lines));
            }
            inside = !ends_block;
            current = line.strip_prefix("$ lambda ").map(|command| (command, Vec::new()));
        } else if let Some((_, lines)) = &mut current {
            lines.push(line);
        }
    }
    found
}

#[test]
fn the_readmes_show_what_the_command_really_prints() {
    let mut count = 0;
    for readme in readmes() {
        let markdown = std::fs::read_to_string(root().join(&readme)).expect("a readable README");
        for mut example in examples(&markdown) {
            let command = example.words.join(" ");
            // A path is written from the root, where the reader stands.
            for word in &mut example.words {
                if !word.starts_with('-') && word.contains('/') && root().join(&*word).exists() {
                    *word = root().join(&*word).to_str().expect("a Unicode path").to_owned();
                }
            }
            let printed = output(&example.arguments());
            assert_eq!(example.shown(&printed), example.expected, "{readme}: lambda {command}");
            count += 1;
        }
    }
    // The top README and the command's own hold examples at the least.
    assert!(count >= 10, "only {count} examples found");
}

#[test]
fn an_example_ends_at_the_next_command_and_keeps_its_blank_lines() {
    let markdown = "text\n```console\n$ lambda a 'b c'\none\n\ntwo\n\n$ lambda d | head -1\nthree\n```\n\n```console\n$ cargo build\n$ lambda e\nfour\n```\n";
    let found = examples(markdown);
    let shapes: Vec<(Vec<String>, String)> =
        found.into_iter().map(|example| (example.words, example.expected)).collect();
    assert_eq!(
        shapes,
        [
            (vec!["a".to_owned(), "b c".to_owned()], "one\n\ntwo\n".to_owned()),
            (vec!["d".to_owned()], "three\n".to_owned()),
            (vec!["e".to_owned()], "four\n".to_owned()),
        ]
    );
}
