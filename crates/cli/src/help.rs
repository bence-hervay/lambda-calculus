//! Help texts that fit a terminal.
//!
//! Clap prints a help text as it is written unless it is built with a
//! feature that measures the terminal, which this crate does without. The
//! paragraphs of the long descriptions are therefore wrapped here, at a
//! fixed width, so that the help is the same wherever it is printed.

/// The longest line of a help text, in characters.
pub const WIDTH: usize = 80;

/// Wraps the paragraphs of `text` at [`WIDTH`] characters.
///
/// A paragraph is a run of lines that do not start with a space; its
/// words are laid out afresh. Blank lines and indented lines, which are
/// examples and tables, stay as they are. A word longer than the width
/// stays whole on a line of its own.
#[must_use]
pub fn wrap(text: &str) -> String {
    let mut wrapped = String::with_capacity(text.len());
    // The length in characters of the line that is being filled.
    let mut column = 0;
    for line in text.split('\n') {
        if line.is_empty() || line.starts_with(' ') {
            if column > 0 {
                wrapped.push('\n');
                column = 0;
            }
            wrapped.push_str(line);
            wrapped.push('\n');
            continue;
        }
        for word in line.split_whitespace() {
            let length = word.chars().count();
            if column > 0 && column + 1 + length > WIDTH {
                wrapped.push('\n');
                column = 0;
            }
            if column > 0 {
                wrapped.push(' ');
                column += 1;
            }
            wrapped.push_str(word);
            column += length;
        }
    }
    // Every line but one that is still being filled ended with a line feed
    // the text did not have.
    if column == 0 {
        wrapped.pop();
    }
    wrapped
}

/// A help text followed, as a paragraph of its own, by the default of an
/// option that clap cannot be told the default of: clap prints the
/// defaults it knows in the same place and form.
#[must_use]
pub fn with_default(help: &str, default: impl std::fmt::Display) -> String {
    format!("{help}\n\n[default: {default}]")
}

/// A help text followed by the default of an option that clap cannot be
/// told the default of, and by the names the option is chosen from: in
/// the place and form in which clap prints both for the options it knows
/// the default of. The option hides its values from clap's own help, so
/// that they are printed once.
#[must_use]
pub fn with_default_among(
    help: &str,
    default: impl std::fmt::Display,
    names: impl IntoIterator<Item = &'static str>,
) -> String {
    let names: Vec<&str> = names.into_iter().collect();
    format!("{help}\n\n[default: {default}]\n[possible values: {}]", names.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_text_is_left_as_it_is() {
        assert_eq!(wrap(""), "");
        assert_eq!(wrap("One line."), "One line.");
        assert_eq!(wrap("One.\n\nTwo."), "One.\n\nTwo.");
        assert_eq!(
            wrap("Above:\n  an example\n  of two lines"),
            "Above:\n  an example\n  of two lines"
        );
        assert_eq!(wrap("One.\n"), "One.\n");
    }

    #[test]
    fn a_long_paragraph_is_broken_between_words_at_the_width() {
        let word = "abcdefghi";
        let text = [word; 20].join(" ");
        let wrapped = wrap(&text);
        let lines: Vec<&str> = wrapped.split('\n').collect();
        // Eight words of nine letters and seven spaces are 79 characters.
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], [word; 8].join(" "));
        assert_eq!(lines[1], lines[0]);
        assert_eq!(lines[2], [word; 4].join(" "));
        assert!(lines.iter().all(|line| line.chars().count() <= WIDTH));
    }

    #[test]
    fn a_line_of_exactly_the_width_is_kept_and_one_character_more_is_broken() {
        let exact = format!("{} {}", "a".repeat(40), "b".repeat(39));
        assert_eq!(exact.chars().count(), WIDTH);
        assert_eq!(wrap(&exact), exact);
        let over = format!("{} {}", "a".repeat(40), "b".repeat(40));
        assert_eq!(wrap(&over), format!("{}\n{}", "a".repeat(40), "b".repeat(40)));
    }

    #[test]
    fn a_word_longer_than_the_width_stays_whole_on_a_line_of_its_own() {
        let long = "x".repeat(WIDTH + 20);
        assert_eq!(wrap(&long), long);
        assert_eq!(wrap(&format!("a {long} b")), format!("a\n{long}\nb"));
        let exact = "y".repeat(WIDTH);
        assert_eq!(wrap(&format!("{exact} b")), format!("{exact}\nb"));
    }

    #[test]
    fn the_lines_of_a_paragraph_are_joined_before_they_are_broken() {
        assert_eq!(wrap("one\ntwo\nthree"), "one two three");
        assert_eq!(wrap("one\ntwo\n\nthree\nfour"), "one two\n\nthree four");
        assert_eq!(wrap("one\ntwo\n  kept   as it is\nthree"), "one two\n  kept   as it is\nthree");
    }

    #[test]
    fn width_is_counted_in_characters_and_not_in_bytes() {
        let lambdas = ["λλλλλλλλλ"; 8].join(" ");
        assert_eq!(lambdas.chars().count(), 79);
        assert_eq!(wrap(&lambdas), lambdas);
    }

    #[test]
    fn a_default_follows_the_help_as_clap_writes_its_own() {
        assert_eq!(with_default("How many", 7), "How many\n\n[default: 7]");
    }

    #[test]
    fn a_default_among_names_is_followed_by_the_names() {
        assert_eq!(
            with_default_among("Which way", "left", ["left", "right"]),
            "Which way\n\n[default: left]\n[possible values: left, right]"
        );
    }

    #[test]
    fn a_word_longer_than_the_width_stays_whole() {
        let long = "x".repeat(WIDTH + 5);
        assert_eq!(wrap(&format!("before {long} after")), format!("before\n{long}\nafter"));
    }
}
