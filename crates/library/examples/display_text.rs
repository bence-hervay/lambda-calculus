//! Text written into a display as terms, in a font read from a `.hex`
//! file, and the display drawn.
//!
//! The font is `--font FILE`, its glyphs `--height` pixels high (8 for
//! unscii-8, 16 for unscii-8-tall and unscii-16), cut down to the glyphs of
//! the text unless `--whole-font`; without `--font` it is unscii-8, the
//! default. The text is `--text TEXT` or `--text-file FILE`, written on a
//! terminal of `--columns` by `--rows` cells, `--leading` blank pixel rows
//! below each row of text (1 by default), in binary pixels of `--size` (4,
//! depth 2, by default), as the terms
//! `display_text_append`, in pieces of `--pieces` bytes (the whole text at
//! once by default). The page the terms reduce to is compared with the
//! native one, and the beta-steps and the time are reported.
//!
//! With `--screen PREFIX` the display is drawn, every pixel's cell cut out
//! of the ribbon of rows its diagram is and put in its place, and written
//! at full resolution to `PREFIX.png`, and averaged in boxes of an eighth,
//! a quarter, a half and the whole of a cell to `PREFIX-box{side}.png`:
//!
//! ```sh
//! cargo run -q --release -p lambda-library --example display_text -- \
//!     --text "Once upon a time" --columns 16 --rows 1 --screen once
//! ```
use std::fs::File;
use std::io::BufWriter;
use std::num::NonZeroU32;
use std::process::ExitCode;
use std::rc::Rc;
use std::time::Instant;

use lambda_diagram::export::GreymapEncoding;
use lambda_diagram::{
    Bitmap, BitmapEncoding, Column, Dimensions, DrawOptions, Grey, Greymap, Height, PictureFormat,
    Pixel, PixelLimit, Row, Width, draw_with,
};
use lambda_library::components::display::grid::Shape;
use lambda_library::components::display::pixel::{Binary, PixelSize};
use lambda_library::components::display::text::{
    GlyphSet, Leading, Page, PageState, TextLayout, read_hex,
};
use lambda_library::reference::Specified;
use lambda_library::typed::{Byte, List};
use lambda_library::{Encoding, StandardLibrary};
use lambda_reduce::Fuel;
use lambda_term::{Index, Node, NodeLimit, TermId, TermStore};

/// What the command line asked for.
struct Request {
    font: String,
    height: u32,
    leading: u32,
    text: Vec<u8>,
    columns: u32,
    rows: u32,
    size: u32,
    pieces: usize,
    whole_font: bool,
    screen: Option<String>,
}

fn parse(mut arguments: impl Iterator<Item = String>) -> Result<Request, String> {
    let mut request = Request {
        font: String::new(),
        height: 8,
        leading: 1,
        text: Vec::new(),
        columns: 16,
        rows: 2,
        size: 4,
        pieces: 0,
        whole_font: false,
        screen: None,
    };
    while let Some(argument) = arguments.next() {
        let mut value =
            |name: &str| arguments.next().ok_or_else(|| format!("{name} needs a value"));
        let number = |text: String, name: &str| {
            text.parse::<u32>().map_err(|_| format!("{name} takes a number"))
        };
        match argument.as_str() {
            "--font" => request.font = value("--font")?,
            "--height" => request.height = number(value("--height")?, "--height")?,
            "--leading" => request.leading = number(value("--leading")?, "--leading")?,
            "--text" => request.text = value("--text")?.into_bytes(),
            "--text-file" => {
                let path = value("--text-file")?;
                request.text = std::fs::read(&path).map_err(|error| format!("{path}: {error}"))?;
            }
            "--columns" => request.columns = number(value("--columns")?, "--columns")?,
            "--rows" => request.rows = number(value("--rows")?, "--rows")?,
            "--size" => request.size = number(value("--size")?, "--size")?,
            "--pieces" => request.pieces = number(value("--pieces")?, "--pieces")? as usize,
            "--whole-font" => request.whole_font = true,
            "--screen" => request.screen = Some(value("--screen")?),
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    Ok(request)
}

/// The display of a page's normal form, its first field.
fn display_of(store: &TermStore, page: TermId) -> Option<TermId> {
    let Node::Abs(mut body) = store.node(page) else { return None };
    let mut fields = Vec::new();
    while let Node::App(function, argument) = store.node(body) {
        fields.push(argument);
        body = function;
    }
    (store.node(body) == Node::Var(Index::ZERO)).then(|| fields.last().copied()).flatten()
}

/// The screen: every pixel's cell, a square of four pitches a side from its
/// selector and from four rows above the lowest line across it, cut out of
/// the ribbon and put in its place.
fn screen(ribbon: &Bitmap, size: PixelSize, shape: Shape) -> Result<Bitmap, String> {
    let pitch = size.pitch().0;
    let cell = 4 * pitch;
    let lit = |column: u32, row: u32| {
        ribbon.get(Column::new(column), Row::new(row)).is_some_and(Pixel::is_lit)
    };
    let first = 8;
    let across = |row: u32| (first..first + size.side()).all(|column| lit(column, row));
    let height = ribbon.dimensions().height.get();
    let mut binder = (0..height).find(|&row| across(row)).ok_or("no line across a pixel")?;
    while across(binder + 2) {
        binder += 2;
    }
    let top = binder - 4;
    let row_slots = 1 + shape.columns * pitch;
    let dimensions =
        Dimensions::new(Width::new(shape.columns * cell), Height::new(shape.rows * cell));
    let mut screen = Bitmap::new(dimensions, PixelLimit::UNLIMITED).map_err(|e| e.to_string())?;
    for row in 0..shape.rows {
        for column in 0..shape.columns {
            let left = 4 * (row * row_slots + 1 + column * pitch);
            for y in 0..cell {
                for x in 0..cell {
                    if lit(left + x, top + y) {
                        screen.set(
                            Column::new(column * cell + x),
                            Row::new(row * cell + y),
                            Pixel::Lit,
                        );
                    }
                }
            }
        }
    }
    Ok(screen)
}

/// The screen averaged in boxes of `side`, as greys.
fn boxes(screen: &Bitmap, side: u32) -> Result<Greymap, String> {
    let dimensions = screen.dimensions();
    let (width, height) = (dimensions.width.get() / side, dimensions.height.get() / side);
    let mut greys = Greymap::new(
        Dimensions::new(Width::new(width), Height::new(height)),
        PixelLimit::UNLIMITED,
    )
    .map_err(|e| e.to_string())?;
    for row in 0..height {
        for column in 0..width {
            let mut count = 0u64;
            for y in 0..side {
                for x in 0..side {
                    let pixel =
                        screen.get(Column::new(column * side + x), Row::new(row * side + y));
                    count += u64::from(pixel.is_some_and(Pixel::is_lit));
                }
            }
            let level = (255 * count + u64::from(side * side) / 2) / u64::from(side * side);
            greys.set(Column::new(column), Row::new(row), Grey::new(level as u8));
        }
    }
    Ok(greys)
}

fn main_with(request: &Request) -> Result<(), String> {
    let whole = if request.font.is_empty() {
        GlyphSet::unscii_8()
    } else {
        let source = std::fs::read_to_string(&request.font).map_err(|error| error.to_string())?;
        let height = NonZeroU32::new(request.height).ok_or("--height is one or more")?;
        let read =
            read_hex(&source, height).map_err(|error| format!("{}: {error}", request.font))?;
        GlyphSet::from_hex(&read).map_err(|error| error.to_string())?
    };
    let glyphs = if request.whole_font {
        whole
    } else {
        whole.for_text(&String::from_utf8_lossy(&request.text))
    };
    let size = PixelSize::new(request.size).map_err(|error| error.to_string())?;
    let cells = Shape { columns: request.columns, rows: request.rows };
    let layout = Rc::new(
        TextLayout::new(Rc::new(glyphs), cells, Leading(request.leading), Binary::new(size))
            .map_err(|e| e.to_string())?,
    );
    let font = if request.font.is_empty() { "unscii-8" } else { request.font.as_str() };
    eprintln!(
        "{} from {font}, {} left out, a term of up to {} nodes; {layout}",
        layout.glyphs(),
        layout.glyphs().left_out(),
        layout.glyphs().term_nodes()
    );
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let text = &components.display.text;
    let terminal = layout
        .term(library.store_mut(), NodeLimit::nodes(10_000_000))
        .map_err(|error| error.to_string())?;
    let mut page = text.empty().apply(&terminal, library.store_mut());
    let piece = if request.pieces == 0 { request.text.len().max(1) } else { request.pieces };
    for bytes in request.text.chunks(piece) {
        let bytes: Specified<List<Byte>> = Specified::value(bytes.to_vec(), library.store_mut());
        let append = text.append().apply(&terminal, library.store_mut());
        page = append.apply(&page, library.store_mut()).apply(&bytes, library.store_mut());
    }
    let began = Instant::now();
    let normal =
        library.normalize(page.term().term(), Fuel::UNLIMITED).map_err(|e| e.to_string())?;
    let seconds = began.elapsed().as_secs_f64();
    let found = Page::decode(library.store(), normal.term).map_err(|e| e.to_string())?;
    let expected =
        PageState::empty(&layout).appended(&layout, &request.text).map_err(|e| e.to_string())?;
    if found != expected {
        return Err("the page the terms reduce to is not the native one".into());
    }
    let characters = String::from_utf8_lossy(&request.text).chars().count();
    println!(
        "{} bytes, {characters} characters in pieces of {piece}: {} beta-steps, {:.0} a byte, in {seconds:.2} s",
        request.text.len(),
        normal.metrics.beta_steps,
        normal.metrics.beta_steps as f64 / request.text.len().max(1) as f64,
    );
    let Some(prefix) = &request.screen else { return Ok(()) };
    let display = display_of(library.store(), normal.term).ok_or("a page has a display")?;
    let options = DrawOptions { limit: PixelLimit::UNLIMITED, ..DrawOptions::default() };
    let ribbon = draw_with(library.store(), display, options).map_err(|e| e.to_string())?;
    let shape = layout.shape();
    let screen = screen(&ribbon, size, shape)?;
    let write_bitmap = |path: String, bitmap: &Bitmap| -> Result<(), String> {
        let file = File::create(&path).map_err(|error| format!("{path}: {error}"))?;
        BitmapEncoding::of(PictureFormat::Png)
            .expect("a PNG holds a bitmap")
            .write(bitmap, BufWriter::new(file))
            .map_err(|error| error.to_string())
    };
    write_bitmap(format!("{prefix}.png"), &screen)?;
    let cell = 4 * size.pitch().0;
    for side in [cell / 8, cell / 4, cell / 2, cell] {
        let greys = boxes(&screen, side)?;
        let path = format!("{prefix}-box{side}.png");
        let file = File::create(&path).map_err(|error| format!("{path}: {error}"))?;
        GreymapEncoding::of(PictureFormat::Png)
            .expect("a PNG holds greys")
            .write(&greys, BufWriter::new(file))
            .map_err(|error| error.to_string())?;
    }
    eprintln!(
        "{prefix}.png: {} × {} pixels, the display {} × {} of cells {cell} a side",
        shape.columns * cell,
        shape.rows * cell,
        shape.columns,
        shape.rows
    );
    Ok(())
}

fn main() -> ExitCode {
    match parse(std::env::args().skip(1)).and_then(|request| main_with(&request)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("display_text: {message}");
            ExitCode::FAILURE
        }
    }
}
