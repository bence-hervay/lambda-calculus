//! The notation of a card's writing, laid out in units of a character of
//! the font: words with subscripts, matrices and vectors in brackets
//! drawn across their rows, and pictures of a display's pixels.
//!
//! A part of a card's example or its result is written in one of three
//! ways:
//!
//! * words, in which `_{…}` is a subscript: `+_{binary}`;
//! * a matrix, in brackets, its rows parted by `;` and its entries by
//!   spaces or commas: `[1 2; 3 4]`, or the column `[1; 1]`;
//! * a picture of pixels after `#`, its rows parted by `/`, `X` lit and
//!   `.` dark: `#X../.X./..X`.
//!
//! Anything else, a matrix whose rows differ in length among them, is
//! written as words, as it stands.

/// How large a subscript is written, against its base.
const SUBSCRIPT: f64 = 0.6;
/// How far down a subscript starts, from the top of its base.
const SUBSCRIPT_DROP: f64 = 0.5;
/// From one row of a matrix to the next.
const ROW_PITCH: f64 = 1.25;
/// How thick a bracket's strokes are.
const STROKE: f64 = 0.15;
/// How far a bracket's arms reach in, and how far its stroke stands out
/// past the rows above and below.
const ARM: (f64, f64) = (0.45, 0.1);
/// From a bracket's stroke to the entries.
const BRACKET_ROOM: f64 = 0.75;
/// The side of a pixel of a picture: its square tiles meet edge to edge,
/// with no gap and no outline between them.
const PIXEL: f64 = 0.55;
/// How strongly a dark pixel shows, so that the display's extent is seen.
const DARK: f32 = 0.14;

/// A piece of writing at a place, in characters from the top left of
/// what it is part of.
#[derive(Clone, PartialEq, Debug)]
pub(super) enum Mark {
    /// Text, written `scale` times the size of the rest.
    Text {
        /// The characters.
        text: String,
        /// Its top left.
        at: (f64, f64),
        /// Its size against the rest.
        scale: f64,
    },
    /// A filled box: a stroke of a bracket or a pixel.
    Block {
        /// Its left and top.
        from: (f64, f64),
        /// Its right and bottom.
        to: (f64, f64),
        /// How strongly it shows, from 0 to 1.
        opacity: f32,
    },
}

impl Mark {
    fn moved(self, (right, down): (f64, f64)) -> Self {
        match self {
            Self::Text { text, at, scale } => {
                Self::Text { text, at: (at.0 + right, at.1 + down), scale }
            }
            Self::Block { from, to, opacity } => Self::Block {
                from: (from.0 + right, from.1 + down),
                to: (to.0 + right, to.1 + down),
                opacity,
            },
        }
    }
}

/// A piece of writing laid out: its size, in characters across and lines
/// down, and its marks.
#[derive(Clone, PartialEq, Debug, Default)]
pub(super) struct Laid {
    /// How wide it is.
    pub(super) width: f64,
    /// How high it is: one for a line of words.
    pub(super) height: f64,
    /// What is written, from its top left.
    pub(super) marks: Vec<Mark>,
}

impl Laid {
    /// Words, `_{…}` written as a subscript. A subscript reaches below the
    /// line, which stays one high, so that every line of words keeps the
    /// same baseline.
    fn words(text: &str) -> Self {
        let mut laid = Self { width: 0.0, height: 1.0, marks: Vec::new() };
        let mut rest = text;
        while !rest.is_empty() {
            let (base, after) = match rest.find("_{") {
                Some(at) => (&rest[..at], Some(&rest[at + 2..])),
                None => (rest, None),
            };
            laid.push_text(base, 0.0, 1.0);
            let Some(after) = after else { break };
            match after.find('}') {
                Some(end) => {
                    laid.push_text(&after[..end], SUBSCRIPT_DROP, SUBSCRIPT);
                    rest = &after[end + 1..];
                }
                // An open subscript is written as it stands.
                None => {
                    laid.push_text("_{", 0.0, 1.0);
                    laid.push_text(after, 0.0, 1.0);
                    break;
                }
            }
        }
        laid
    }

    fn push_text(&mut self, text: &str, down: f64, scale: f64) {
        if text.is_empty() {
            return;
        }
        self.marks.push(Mark::Text { text: text.to_owned(), at: (self.width, down), scale });
        self.width += scale * text.chars().count() as f64;
    }

    /// The entries of a matrix, rows by columns, if `text` is one: in
    /// brackets, with a `;` between rows, every row as long.
    fn entries(text: &str) -> Option<Vec<Vec<&str>>> {
        let inner = text.strip_prefix('[')?.strip_suffix(']')?;
        if !inner.contains(';') || inner.contains(['[', ']']) {
            return None;
        }
        let rows: Vec<Vec<&str>> = inner
            .split(';')
            .map(|row| {
                row.split(|character: char| character == ',' || character.is_whitespace())
                    .filter(|entry| !entry.is_empty())
                    .collect()
            })
            .collect();
        let columns = rows[0].len();
        (columns > 0 && rows.iter().all(|row| row.len() == columns)).then_some(rows)
    }

    /// A matrix in brackets drawn across its rows, every entry at the
    /// right of its column.
    fn matrix(rows: &[Vec<&str>]) -> Self {
        let columns = rows[0].len();
        let widths: Vec<f64> = (0..columns)
            .map(|column| {
                rows.iter().map(|row| row[column].chars().count()).max().unwrap_or(0) as f64
            })
            .collect();
        let inner = widths.iter().sum::<f64>() + (columns - 1) as f64;
        let height = rows.len() as f64 * ROW_PITCH - (ROW_PITCH - 1.0);
        let width = 2.0 * BRACKET_ROOM + inner;
        let mut marks = Vec::new();
        for (index, row) in rows.iter().enumerate() {
            let mut left = BRACKET_ROOM;
            for (entry, column_width) in row.iter().zip(&widths) {
                let shift = column_width - entry.chars().count() as f64;
                let at = (left + shift, index as f64 * ROW_PITCH);
                marks.push(Mark::Text { text: (*entry).to_owned(), at, scale: 1.0 });
                left += column_width + 1.0;
            }
        }
        let (top, bottom) = (-ARM.1, height + ARM.1);
        let block = |from, to| Mark::Block { from, to, opacity: 1.0 };
        for (stroke, arm) in [(0.0, ARM.0), (width - STROKE, width - ARM.0)] {
            let (inner, outer) = (arm.min(stroke), arm.max(stroke + STROKE));
            marks.push(block((stroke, top), (stroke + STROKE, bottom)));
            marks.push(block((inner, top), (outer, top + STROKE)));
            marks.push(block((inner, bottom - STROKE), (outer, bottom)));
        }
        Self { width, height, marks }
    }

    /// A picture of pixels, if `text` is one: `#`, then rows of `X` and
    /// `.` parted by `/`, every row as long.
    fn picture(text: &str) -> Option<Self> {
        let rows: Vec<&str> = text.strip_prefix('#')?.split('/').collect();
        let columns = rows[0].chars().count();
        let fits = |row: &&str| {
            row.chars().count() == columns && row.chars().all(|pixel| matches!(pixel, 'X' | '.'))
        };
        if columns == 0 || !rows.iter().all(fits) {
            return None;
        }
        let mut marks = Vec::new();
        for (row, pixels) in rows.iter().enumerate() {
            for (column, pixel) in pixels.chars().enumerate() {
                let (left, top) = (column as f64 * PIXEL, row as f64 * PIXEL);
                marks.push(Mark::Block {
                    from: (left, top),
                    to: (left + PIXEL, top + PIXEL),
                    opacity: if pixel == 'X' { 1.0 } else { DARK },
                });
            }
        }
        Some(Self { width: columns as f64 * PIXEL, height: rows.len() as f64 * PIXEL, marks })
    }
}

/// `text` laid out in its notation.
pub(super) fn lay(text: &str) -> Laid {
    if let Some(rows) = Laid::entries(text) {
        return Laid::matrix(&rows);
    }
    Laid::picture(text).unwrap_or_else(|| Laid::words(text))
}

/// `pieces` laid out in a line, a character apart, each centred down on
/// the middle of the line, with where each starts across.
pub(super) fn line(pieces: &[Laid]) -> (Laid, Vec<f64>) {
    let height = pieces.iter().map(|piece| piece.height).fold(1.0, f64::max);
    let mut laid = Laid { width: 0.0, height, marks: Vec::new() };
    let mut starts = Vec::with_capacity(pieces.len());
    for (index, piece) in pieces.iter().enumerate() {
        if index > 0 {
            laid.width += 1.0;
        }
        starts.push(laid.width);
        let offset = (laid.width, (height - piece.height) / 2.0);
        laid.marks.extend(piece.marks.iter().cloned().map(|mark| mark.moved(offset)));
        laid.width += piece.width;
    }
    (laid, starts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(laid: &Laid) -> Vec<(&str, (f64, f64), f64)> {
        laid.marks
            .iter()
            .filter_map(|mark| match mark {
                Mark::Text { text, at, scale } => Some((text.as_str(), *at, *scale)),
                Mark::Block { .. } => None,
            })
            .collect()
    }

    fn blocks(laid: &Laid) -> usize {
        laid.marks.iter().filter(|mark| matches!(mark, Mark::Block { .. })).count()
    }

    #[test]
    fn words_are_a_line_as_wide_as_their_characters() {
        let laid = lay("[0, ln 3]");
        assert_eq!((laid.width, laid.height), (9.0, 1.0));
        assert_eq!(texts(&laid), [("[0, ln 3]", (0.0, 0.0), 1.0)]);
    }

    #[test]
    fn a_subscript_is_written_smaller_and_lower_after_its_base() {
        let laid = lay("+_{binary}");
        assert_eq!(laid.height, 1.0);
        assert!((laid.width - (1.0 + 6.0 * SUBSCRIPT)).abs() < 1e-12);
        assert_eq!(
            texts(&laid),
            [("+", (0.0, 0.0), 1.0), ("binary", (1.0, SUBSCRIPT_DROP), SUBSCRIPT)]
        );
        // Words after it go on at full size; an open one is written whole.
        let after = lay("x_{i}y");
        assert_eq!(texts(&after)[2], ("y", (1.0 + SUBSCRIPT, 0.0), 1.0));
        assert_eq!(lay("a_{b").width, 4.0);
    }

    #[test]
    fn a_matrix_has_its_entries_in_columns_and_brackets_drawn_across_its_rows() {
        let laid = lay("[1 2; 3 -4]");
        assert_eq!(laid.height, 2.0 * ROW_PITCH - (ROW_PITCH - 1.0));
        // Columns one and two wide, a character apart, inside the brackets.
        assert_eq!(laid.width, 2.0 * BRACKET_ROOM + 1.0 + 1.0 + 2.0);
        let entries = texts(&laid);
        assert_eq!(entries[1], ("2", (BRACKET_ROOM + 3.0, 0.0), 1.0));
        assert_eq!(entries[3], ("-4", (BRACKET_ROOM + 2.0, ROW_PITCH), 1.0));
        // Each bracket a stroke and two arms, standing out past the rows.
        assert_eq!(blocks(&laid), 6);
        let reach = laid.marks.iter().filter_map(|mark| match mark {
            Mark::Block { from, to, .. } => Some((from.1, to.1)),
            Mark::Text { .. } => None,
        });
        assert!(reach.clone().all(|(top, bottom)| top >= -ARM.1 && bottom <= laid.height + ARM.1));
        assert!(reach.clone().any(|(top, bottom)| top < 0.0 && bottom > laid.height));
        // A column vector is a matrix of one column.
        let column = lay("[1; 1]");
        assert_eq!((texts(&column).len(), blocks(&column)), (2, 6));
        assert_eq!(column.width, 2.0 * BRACKET_ROOM + 1.0);
    }

    #[test]
    fn a_picture_lights_the_pixels_marked_and_shows_the_rest_dark() {
        let laid = lay("#X../.X./..X");
        assert!((laid.width - 3.0 * PIXEL).abs() < 1e-12 && laid.height == laid.width);
        type Tile = ((f64, f64), (f64, f64), f32);
        let tiles: Vec<Tile> = laid
            .marks
            .iter()
            .filter_map(|mark| match mark {
                Mark::Block { from, to, opacity } => Some((*from, *to, *opacity)),
                Mark::Text { .. } => None,
            })
            .collect();
        // Square tiles edge to edge: each ends where the next starts,
        // across and down, and together they cover the picture.
        for (index, &(from, to, _)) in tiles.iter().enumerate() {
            let (column, row) = (index % 3, index / 3);
            assert_eq!(from, (column as f64 * PIXEL, row as f64 * PIXEL));
            assert_eq!(to, (from.0 + PIXEL, from.1 + PIXEL));
        }
        let shown: Vec<f32> = tiles.iter().map(|&(_, _, opacity)| opacity).collect();
        assert_eq!(shown.len(), 9);
        assert_eq!(shown.iter().filter(|&&opacity| opacity == 1.0).count(), 3);
        assert_eq!(shown[4], 1.0);
        assert_eq!(shown[1], DARK);
    }

    #[test]
    fn what_is_not_a_matrix_or_a_picture_is_written_as_it_stands() {
        for text in ["[1 2; 3]", "[; ]", "[[1, 2], [3, 4]]", "#X./X", "#", "#XY", "[1 2"] {
            let laid = lay(text);
            assert_eq!(texts(&laid), [(text, (0.0, 0.0), 1.0)], "{text}");
            assert_eq!(laid.width, text.chars().count() as f64);
        }
    }

    #[test]
    fn a_line_centres_its_pieces_on_its_middle_a_character_apart() {
        let pieces = [lay("[1 2; 3 4]"), lay("·"), lay("[1; 1]")];
        let (laid, starts) = line(&pieces);
        assert_eq!(laid.height, pieces[0].height);
        assert_eq!(starts, [0.0, pieces[0].width + 1.0, pieces[0].width + 3.0]);
        assert_eq!(laid.width, pieces.iter().map(|piece| piece.width).sum::<f64>() + 2.0);
        // The dot at half the matrix's height.
        let dot = texts(&laid).into_iter().find(|(text, _, _)| *text == "·").unwrap();
        assert_eq!(dot.1, (starts[1], (laid.height - 1.0) / 2.0));
        assert_eq!(line(&[]).0.height, 1.0);
    }
}
