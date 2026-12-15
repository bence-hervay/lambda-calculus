//! What writing text costs on an interleaved display and on a text
//! display, the ribbon, as the documentation of the module tables it.

use std::fmt;
use std::rc::Rc;

use lambda_reduce::Fuel;
use lambda_term::{NodeLimit, TermId};

use super::{Cycles, InterleavedPage, InterleavedPageState, InterleavedText};
use crate::StandardLibrary;
use crate::components::display::grid::Shape;
use crate::components::display::text::{GlyphSet, Page, PageState, TextLayout};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::encoding::Encoding;
use crate::library::{Library, NormalizeError};
use crate::typed::{Byte, List};

/// What one append costs on either display, in beta-steps: the page
/// appended to and forced, as a loop does after every token.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct AppendCost {
    /// What is appended.
    pub bytes: &'static str,
    /// The page it is appended to.
    pub page: &'static str,
    /// On the text display.
    pub ribbon: u64,
    /// On the interleaved display.
    pub interleaved: u64,
}

/// What writing costs on a page of the size the stories model's film
/// shows, 41 × 7 cells of unscii-8's printable characters with a row of
/// leading, 328 × 63 pixels, on a text display and on an interleaved one
/// of one cycle a pixel; and the parts of an append on the interleaved
/// display. The documentation of the module includes them as a table, and
/// a test holds the table to what the library measures.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TextCosts {
    /// The appends.
    pub appends: Vec<AppendCost>,
    /// The lit pixels of `a`.
    pub lit: u64,
}

/// A page of the measured size before an append, and its name.
struct Before {
    name: &'static str,
    bytes: Vec<u8>,
}

/// The cells of the measured pages.
const CELLS: Shape = Shape { columns: 41, rows: 7 };

/// The most nodes the interleaved display's terminal of the measured page
/// may take: its template has a hole for every slot of the display, and
/// its rods grow with the rows of the display and its height in pixels.
const TERMINAL_LIMIT: NodeLimit = NodeLimit::nodes(4_000_000);

impl TextCosts {
    /// Measures every append of the table.
    ///
    /// # Errors
    ///
    /// Fails if an append needs more than [`Fuel::DEFAULT`] beta-steps, or
    /// does not fit the machine.
    ///
    /// # Panics
    ///
    /// Panics if the text display's terminal does not fit
    /// [`DEFAULT_NODE_LIMIT`], or the interleaved one four million nodes.
    pub fn standard() -> Result<Self, NormalizeError> {
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let glyphs = Rc::new(GlyphSet::unscii_8().in_range(' '..='~'));
        let ribbon = Rc::new(
            TextLayout::new(
                Rc::clone(&glyphs),
                CELLS,
                TextLayout::DEFAULT_LEADING,
                TextLayout::DEFAULT_BINARY,
            )
            .expect("the page of the film"),
        );
        let interleaved = Rc::new(
            InterleavedText::new(glyphs, CELLS, TextLayout::DEFAULT_LEADING, Cycles::ONE)
                .expect("the page of the film"),
        );
        let full_rows = |rows: u32| {
            let line = "a".repeat(CELLS.columns as usize);
            vec![line; rows as usize].join("\n").into_bytes()
        };
        let empty = || Before { name: "empty", bytes: Vec::new() };
        let last_row = || Before { name: "on its last row", bytes: vec![b'\n'; 6] };
        let full = || Before { name: "full", bytes: full_rows(CELLS.rows) };
        let rows: [(&'static str, Before); 7] = [
            ("nothing", empty()),
            ("`a`", empty()),
            ("`.`", empty()),
            ("` the`", empty()),
            ("a line feed", empty()),
            ("a line feed", last_row()),
            ("`a`", full()),
        ];
        let ribbon_terminal = ribbon.term(library.store_mut(), DEFAULT_NODE_LIMIT).expect("a font");
        let interleaved_terminal =
            interleaved.term(library.store_mut(), TERMINAL_LIMIT).expect("a terminal");
        let mut appends = Vec::new();
        for (bytes, before) in rows {
            let written = bytes_of(bytes);
            let page = PageState::empty(&ribbon).appended(&ribbon, &before.bytes).expect("a page");
            let page = Page::encode(&page, library.store_mut()).term();
            let ribbon_cost = forced(
                &mut library,
                ["display_text_append", "display_text_force"],
                ribbon_terminal.term().term(),
                page,
                &written,
            )?;
            let page = InterleavedPageState::empty(&interleaved)
                .appended(&interleaved, &before.bytes)
                .expect("a page");
            let page = InterleavedPage::encode(&page, library.store_mut()).term();
            let interleaved_cost = forced(
                &mut library,
                ["display_interleaved_append", "display_interleaved_force"],
                interleaved_terminal.term().term(),
                page,
                &written,
            )?;
            appends.push(AppendCost {
                bytes,
                page: before.name,
                ribbon: ribbon_cost,
                interleaved: interleaved_cost,
            });
        }
        let lit = ribbon.glyphs().drawn('a').lit_count() as u64;
        Ok(Self { appends, lit })
    }
}

/// The bytes a row of the table names.
fn bytes_of(name: &str) -> Vec<u8> {
    match name {
        "nothing" => Vec::new(),
        "a line feed" => b"\n".to_vec(),
        quoted => quoted.trim_matches('`').as_bytes().to_vec(),
    }
}

/// The beta-steps of `force (append terminal page bytes) next`, `next` a
/// variable's abstraction that the force hands back as it is.
fn forced(
    library: &mut Library,
    [append, force]: [&str; 2],
    terminal: TermId,
    page: TermId,
    bytes: &[u8],
) -> Result<u64, NormalizeError> {
    let append = library.lookup(append).expect("the append");
    let force = library.lookup(force).expect("the force");
    let store = library.store_mut();
    let bytes = <List<Byte>>::encode(&bytes.to_vec(), store).term();
    let appended = store.app_many(append, [terminal, page, bytes]);
    let variable = store.var(lambda_term::Index::ZERO);
    let next = store.abs(variable);
    let term = store.app_many(force, [appended, next]);
    library.normalize(term, Fuel::DEFAULT).map(|normalized| normalized.metrics.beta_steps)
}

/// A markdown table of `rows` under `header`, the first `text` columns
/// flush left and the rest flush right.
fn table<const COLUMNS: usize>(
    formatter: &mut fmt::Formatter<'_>,
    header: [&str; COLUMNS],
    text: usize,
    rows: &[[String; COLUMNS]],
) -> fmt::Result {
    let widths: Vec<usize> = (0..COLUMNS)
        .map(|column| {
            rows.iter()
                .map(|row| row[column].chars().count())
                .chain([header[column].chars().count()])
                .max()
                .unwrap_or(0)
        })
        .collect();
    let line = |formatter: &mut fmt::Formatter<'_>, cells: [&str; COLUMNS]| {
        write!(formatter, "|")?;
        for (column, cell) in cells.iter().enumerate() {
            let width = widths[column];
            if column < text {
                write!(formatter, " {cell:<width$} |")?;
            } else {
                write!(formatter, " {cell:>width$} |")?;
            }
        }
        writeln!(formatter)
    };
    line(formatter, header)?;
    let rule: [String; COLUMNS] = std::array::from_fn(|column| {
        let dashes = "-".repeat(widths[column] - 1);
        if column < text { format!(":{dashes}") } else { format!("{dashes}:") }
    });
    line(formatter, rule.each_ref().map(String::as_str))?;
    for row in rows {
        line(formatter, row.each_ref().map(String::as_str))?;
    }
    Ok(())
}

impl TextCosts {
    /// The parts of an append, from the appends: the render, what is left
    /// of an append of nothing; a glyph, `a` beyond nothing, and a lit
    /// pixel of it; and a scroll, a line feed on the last row beyond one
    /// on an empty page. Each on the ribbon, then on the interleaved
    /// display.
    fn parts(&self) -> [(&'static str, [u64; 2]); 4] {
        let find = |bytes: &str, page: &str| {
            let cost = self
                .appends
                .iter()
                .find(|cost| cost.bytes == bytes && cost.page == page)
                .expect("a measured append");
            [cost.ribbon, cost.interleaved]
        };
        let beyond = |more: [u64; 2], less: [u64; 2]| {
            [more[0].saturating_sub(less[0]), more[1].saturating_sub(less[1])]
        };
        let nothing = find("nothing", "empty");
        let glyph = beyond(find("`a`", "empty"), nothing);
        let scroll = beyond(find("a line feed", "on its last row"), find("a line feed", "empty"));
        let pixel = glyph.map(|steps| steps / self.lit.max(1));
        [
            ("the render (nothing appended)", nothing),
            ("a glyph (`a` beyond nothing)", glyph),
            ("a lit pixel of `a`", pixel),
            ("a scroll (a line feed on the last row beyond one on the first)", scroll),
        ]
    }
}

impl fmt::Display for TextCosts {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let rows: Vec<[String; 4]> = self
            .appends
            .iter()
            .map(|cost| {
                [
                    cost.bytes.to_owned(),
                    cost.page.to_owned(),
                    cost.ribbon.to_string(),
                    cost.interleaved.to_string(),
                ]
            })
            .collect();
        table(formatter, ["appended", "to a page", "ribbon β", "interleaved β"], 2, &rows)?;
        writeln!(formatter)?;
        let parts: Vec<[String; 3]> = self
            .parts()
            .iter()
            .map(|(part, [ribbon, interleaved])| {
                [(*part).to_owned(), ribbon.to_string(), interleaved.to_string()]
            })
            .collect();
        table(formatter, ["part of an append", "ribbon β", "interleaved β"], 1, &parts)?;
        writeln!(formatter)?;
        writeln!(
            formatter,
            "`a` lights {} pixels; a pixel is a glyph's share of its cost.",
            self.lit
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_costs_of_writing_are_those_in_the_documentation() {
        assert_eq!(
            TextCosts::standard().unwrap().to_string(),
            include_str!("costs.md"),
            "regenerate with `cargo run -p lambda-library --example cost_table display-text > \
             crates/library/src/components/display/interleaved/costs.md` and say why the \
             numbers moved"
        );
    }
}
