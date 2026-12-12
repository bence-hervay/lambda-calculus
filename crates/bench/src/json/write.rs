//! Writing JSON: values as text, put together by hand.
//!
//! Every function here returns JSON, so they nest: an [`object`] takes
//! members whose values are JSON already.

use std::time::Duration;

/// The value that stands for a number the system does not provide.
pub(crate) fn null() -> String {
    "null".to_owned()
}

/// A time in seconds, to the nanosecond.
pub(crate) fn seconds(time: Duration) -> String {
    format!("{}.{:09}", time.as_secs(), time.subsec_nanos())
}

/// A number with a fixed count of decimal places. JSON has no infinities
/// and no NaN; they become `null`.
pub(crate) fn decimal(value: f64, places: usize) -> String {
    if value.is_finite() { format!("{value:.places$}") } else { null() }
}

/// A string, with everything escaped that JSON requires.
pub(crate) fn string(text: &str) -> String {
    let mut quoted = String::with_capacity(text.len() + 2);
    quoted.push('"');
    for character in text.chars() {
        match character {
            '"' => quoted.push_str("\\\""),
            '\\' => quoted.push_str("\\\\"),
            '\n' => quoted.push_str("\\n"),
            '\r' => quoted.push_str("\\r"),
            '\t' => quoted.push_str("\\t"),
            control if control < ' ' => quoted.push_str(&format!("\\u{:04x}", control as u32)),
            other => quoted.push(other),
        }
    }
    quoted.push('"');
    quoted
}

/// An array of values that are JSON already.
pub(crate) fn array(values: &[String]) -> String {
    format!("[{}]", values.join(","))
}

/// An object whose values are JSON already.
pub(crate) fn object(members: &[(&str, String)]) -> String {
    let members: Vec<String> =
        members.iter().map(|(key, value)| format!("{}:{value}", string(key))).collect();
    format!("{{{}}}", members.join(","))
}

/// Compact JSON with line breaks and two spaces per level. Arrays of
/// numbers stay on one line.
pub(crate) fn indented(compact: &str) -> String {
    let mut text = String::with_capacity(compact.len() * 2);
    let mut depth = 0_usize;
    let mut in_string = false;
    let mut escaped = false;
    // For each open bracket, whether its contents are broken over lines.
    let mut broken: Vec<bool> = Vec::new();
    let characters: Vec<char> = compact.chars().collect();
    let line = |text: &mut String, depth: usize| {
        text.push('\n');
        text.push_str(&"  ".repeat(depth));
    };
    for (position, &character) in characters.iter().enumerate() {
        if in_string {
            text.push(character);
            match character {
                _ if escaped => escaped = false,
                '\\' => escaped = true,
                '"' => in_string = false,
                _ => {}
            }
            continue;
        }
        match character {
            '"' => {
                in_string = true;
                text.push(character);
            }
            '{' | '[' => {
                // An object is always broken; an array only if it holds
                // objects or strings.
                let next = characters.get(position + 1).copied();
                let closes_at_once = matches!(next, Some('}' | ']'));
                let breaks =
                    !closes_at_once && (character == '{' || matches!(next, Some('{' | '"')));
                broken.push(breaks);
                text.push(character);
                if breaks {
                    depth += 1;
                    line(&mut text, depth);
                }
            }
            '}' | ']' => {
                if broken.pop() == Some(true) {
                    depth -= 1;
                    line(&mut text, depth);
                }
                text.push(character);
            }
            ',' => {
                text.push(character);
                if broken.last() == Some(&true) {
                    line(&mut text, depth);
                } else {
                    text.push(' ');
                }
            }
            ':' => text.push_str(": "),
            other => text.push(other),
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strings_are_escaped() {
        assert_eq!(string("plain λ"), "\"plain λ\"");
        assert_eq!(string("a \"quoted\" \\ word"), "\"a \\\"quoted\\\" \\\\ word\"");
        assert_eq!(string("line\nbreak\ttab\r"), "\"line\\nbreak\\ttab\\r\"");
        assert_eq!(string("\u{1}"), "\"\\u0001\"");
    }

    #[test]
    fn numbers_are_plain_decimals_or_null() {
        assert_eq!(decimal(0.25, 2), "0.25");
        assert_eq!(decimal(0.125, 2), "0.12");
        assert_eq!(decimal(3.0, 1), "3.0");
        assert_eq!(decimal(0.039_999_999_999_999_93, 6), "0.040000");
        assert_eq!(decimal(f64::INFINITY, 1), "null");
        assert_eq!(decimal(f64::NAN, 1), "null");
        assert_eq!(seconds(Duration::from_nanos(1_234_567_890)), "1.234567890");
        assert_eq!(seconds(Duration::from_nanos(42)), "0.000000042");
    }

    #[test]
    fn objects_are_broken_over_lines_and_arrays_of_numbers_are_not() {
        let document = object(&[
            ("name", string("a, {b}: [c]")),
            ("samples", array(&["1.5".to_owned(), "2.5".to_owned()])),
            ("empty", object(&[])),
            ("none", array(&[])),
            ("list", array(&[object(&[("x", "1".to_owned())]), object(&[])])),
        ]);
        let expected = "{\n  \"name\": \"a, {b}: [c]\",\n  \"samples\": [1.5, 2.5],\n  \
                        \"empty\": {},\n  \"none\": [],\n  \"list\": [\n    {\n      \"x\": 1\n    \
                        },\n    {}\n  ]\n}";
        assert_eq!(indented(&document), expected);
    }
}
