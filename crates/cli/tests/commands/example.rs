//! Examples of the command as a reader meets them: a line `$ lambda …`
//! and the output it promises under it. The help texts and the READMEs
//! hold them, and the tests run every one and compare.

/// How much of its output an example shows: `| head -N` keeps lines and
/// `| head -c N` characters.
#[derive(Clone, Copy)]
pub enum Head {
    Lines(usize),
    Characters(usize),
}

/// One example: the words after `lambda`, how much of the output it
/// shows, and that output, every line ending in a line break.
pub struct Example {
    pub words: Vec<String>,
    pub head: Option<Head>,
    pub expected: String,
}

impl Example {
    /// The example whose command line is `command`, without its `$ lambda `,
    /// and whose output is `lines`.
    pub fn new<'a>(command: &str, lines: impl IntoIterator<Item = &'a str>) -> Self {
        let (command, head) = match command.split_once(" | head -") {
            Some((command, count)) => {
                let head = match count.strip_prefix("c ") {
                    Some(count) => Head::Characters(count.parse().expect("a number of characters")),
                    None => Head::Lines(count.parse().expect("a number of lines")),
                };
                (command, Some(head))
            }
            None => (command, None),
        };
        // The words of the command: a quoted word may hold spaces.
        let mut words = Vec::new();
        let mut rest = command.trim();
        while !rest.is_empty() {
            let (word, after) = match rest.strip_prefix('\'') {
                Some(quoted) => quoted.split_once('\'').expect("a closing quote"),
                None => rest.split_once(' ').unwrap_or((rest, "")),
            };
            words.push(word.to_owned());
            rest = after.trim_start();
        }
        let expected = lines.into_iter().map(|line| format!("{line}\n")).collect();
        Self { words, head, expected }
    }

    /// The words as arguments.
    pub fn arguments(&self) -> Vec<&str> {
        self.words.iter().map(String::as_str).collect()
    }

    /// What the example shows of `printed`, the whole output of its
    /// command.
    pub fn shown(&self, printed: &str) -> String {
        match self.head {
            None => printed.lines().map(|line| format!("{line}\n")).collect(),
            Some(Head::Lines(count)) => {
                printed.lines().take(count).map(|line| format!("{line}\n")).collect()
            }
            // What `head -c` leaves has no line break at its end; the
            // example ends the line.
            Some(Head::Characters(count)) => {
                format!("{}\n", printed.chars().take(count).collect::<String>())
            }
        }
    }
}
