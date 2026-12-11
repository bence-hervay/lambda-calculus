//! Showing the line a span is on.

use super::span::Span;

/// The largest offset not after `offset` that lies within `source` and does
/// not split a character.
pub(super) fn boundary_at_or_before(source: &str, offset: usize) -> usize {
    let mut boundary = offset.min(source.len());
    while !source.is_char_boundary(boundary) {
        boundary -= 1;
    }
    boundary
}

/// Renders the source line on which `span` starts with a marker underneath
/// the part of the span on that line. [`Span::excerpt`] documents the
/// details; this is the one place that decides them.
pub(super) fn excerpt(source: &str, span: Span) -> String {
    let start = boundary_at_or_before(source, span.start as usize);
    let line_start = source[..start].rfind('\n').map_or(0, |newline| newline + 1);
    let line_feed = source[start..].find('\n').map_or(source.len(), |newline| start + newline);
    // Carriage returns in front of the line feed belong to the line ending.
    let line = source[line_start..line_feed].trim_end_matches('\r');
    let line_end = line_start + line.len();
    // A span may start among those carriage returns, or reach over them.
    let marked_from = start.min(line_end);
    let marked_to = boundary_at_or_before(source, span.end as usize).clamp(marked_from, line_end);
    let padding = source[line_start..marked_from].chars().count();
    let width = source[marked_from..marked_to].chars().count().max(1);
    format!("{line}\n{}{}", " ".repeat(padding), "^".repeat(width))
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn span_of(source: &str, needle: &str) -> Span {
        let start = u32::try_from(source.find(needle).expect("the needle occurs")).unwrap();
        Span::new(start, start + u32::try_from(needle.len()).unwrap())
    }

    /// The excerpt as it was before carriage returns and spans that do not
    /// fit were thought of. It is what an excerpt must still be whenever
    /// neither occurs.
    fn plain_excerpt(source: &str, span: Span) -> String {
        let start = (span.start as usize).min(source.len());
        let line_start = source[..start].rfind('\n').map_or(0, |newline| newline + 1);
        let line_end = source[start..].find('\n').map_or(source.len(), |newline| start + newline);
        let line = &source[line_start..line_end];
        let end = (span.end as usize).clamp(start, line_end);
        let padding = source[line_start..start].chars().count();
        let width = source[start..end].chars().count().max(1);
        format!("{line}\n{}{}", " ".repeat(padding), "^".repeat(width))
    }

    #[test]
    fn excerpts_point_at_the_span() {
        let source = "first\nλx. x y\nlast";
        assert_eq!(span_of(source, "y").excerpt(source), "λx. x y\n      ^");
        assert_eq!(span_of(source, "first").excerpt(source), "first\n^^^^^");
        assert_eq!(span_of(source, "λx.").excerpt(source), "λx. x y\n^^^");
    }

    #[test]
    fn an_empty_span_at_the_end_still_gets_a_marker() {
        let source = "λx.";
        let end = u32::try_from(source.len()).unwrap();
        assert_eq!(Span::empty(end).excerpt(source), "λx.\n   ^");
        assert_eq!(Span::empty(0).excerpt(""), "\n^");
        // At a line break the marker stands after the line that ends there.
        assert_eq!(Span::empty(2).excerpt("ab\ncd"), "ab\n  ^");
        assert_eq!(Span::empty(3).excerpt("ab\ncd"), "cd\n^");
    }

    #[test]
    fn a_span_over_several_lines_is_marked_on_its_first_line_only() {
        let source = "f (a\n   b)\n";
        assert_eq!(span_of(source, "(a\n   b)").excerpt(source), "f (a\n  ^^");
    }

    #[test]
    fn windows_line_endings_are_not_shown_and_not_marked() {
        let source = "true = λa b. a\r\nnot = λp. p fals true\r\nlast";
        assert_eq!(
            span_of(source, "fals").excerpt(source),
            "not = λp. p fals true\n            ^^^^"
        );
        // A span that runs to the end of its line, line ending included.
        assert_eq!(
            span_of(source, "true\r\n").excerpt(source),
            "not = λp. p fals true\n                 ^^^^"
        );
        // Spans that start at, and between, the two characters of the line
        // ending mark the end of the line.
        let carriage_return = span_of(source, "\r\nnot").start;
        for start in [carriage_return, carriage_return + 1] {
            assert_eq!(
                Span::new(start, start + 1).excerpt(source),
                "true = λa b. a\n              ^",
                "from byte {start}"
            );
        }
        // More than one carriage return is still one line ending, and a
        // carriage return elsewhere is an ordinary character.
        assert_eq!(Span::new(0, 1).excerpt("a\r\r\nb"), "a\n^");
        assert_eq!(Span::new(2, 3).excerpt("a\rb\n"), "a\rb\n  ^");
        // The last line may end with a carriage return and no line feed.
        assert_eq!(Span::new(0, 9).excerpt("ab\r"), "ab\n^^");
    }

    #[test]
    fn a_span_that_does_not_fit_is_cut_to_fit() {
        let source = "ab\nλd";
        assert_eq!(Span::new(4, 99).excerpt(source), "λd\n^^");
        assert_eq!(Span::new(99, 100).excerpt(source), "λd\n  ^");
        // A reversed span is an empty one at its start.
        assert_eq!(Span::new(5, 1).excerpt(source), "λd\n ^");
        // Offsets inside the two bytes of the lambda are read as its start.
        assert_eq!(Span::new(4, 6).excerpt(source), "λd\n^^");
        assert_eq!(Span::new(3, 4).excerpt(source), "λd\n^");
    }

    proptest! {
        #[test]
        fn without_carriage_returns_the_excerpt_is_the_plain_one(
            source in r"[λa-c.() \n]{0,40}",
            start in 0_usize..44,
            length in 0_usize..12,
        ) {
            let fits = |offset: usize| source.is_char_boundary(offset.min(source.len()));
            prop_assume!(fits(start) && fits(start + length));
            let span = Span::new(u32::try_from(start).unwrap(), u32::try_from(start + length).unwrap());
            prop_assert_eq!(excerpt(&source, span), plain_excerpt(&source, span));
        }

        #[test]
        fn any_span_of_any_text_has_an_excerpt_of_two_lines(
            source in r"[λa-b.\r\n ]{0,24}",
            start in 0_u32..40,
            end in 0_u32..40,
        ) {
            let rendered = excerpt(&source, Span::new(start, end));
            let (line, marker) = rendered.split_once('\n').expect("two lines");
            prop_assert!(!marker.contains('\n'));
            prop_assert!(!line.ends_with('\r'), "the line ending is not shown: {:?}", line);
            prop_assert!(source.split('\n').any(|whole| whole.trim_end_matches('\r') == line));
            let padding = marker.chars().take_while(|&character| character == ' ').count();
            let width = marker.chars().skip(padding).take_while(|&character| character == '^').count();
            prop_assert_eq!(padding + width, marker.chars().count());
            prop_assert!(width >= 1);
            // The marker stays under the line, or just after it when it
            // marks the end.
            let visible = line.chars().count();
            prop_assert!(padding <= visible);
            prop_assert!(padding + width <= visible.max(padding + 1));
        }
    }
}
