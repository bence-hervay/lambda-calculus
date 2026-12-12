//! What more than one of the integration tests needs.
//!
//! Every test file is a crate of its own and uses a part of this module, so
//! each of them would otherwise warn about the rest.
#![allow(dead_code, reason = "each test file uses a different part")]

use lambda_diagram::{Bitmap, Column, Dimensions, Height, Pixel, Row, Style, Width};
use lambda_term::{Index, TermId, TermStore};

// Terms.

/// The Church numeral `λf x. f (f (… (f x)))` with `count` applications.
pub fn church_numeral(store: &mut TermStore, count: u32) -> TermId {
    let function = store.var(Index::new(1));
    let mut body = store.var(Index::ZERO);
    for _ in 0..count {
        body = store.app(function, body);
    }
    store.abs_many(2, body)
}

/// `count` abstractions around the variable bound by the outermost: a tower
/// three pixels wide.
pub fn tower(store: &mut TermStore, count: u32) -> TermId {
    let variable = store.var(Index::new(count - 1));
    store.abs_many(count, variable)
}

/// `λx. t` where `t` is `x` doubled `doublings` times by `t ↦ t t`: a tree
/// of 2^`doublings` variables in a graph of `doublings + 2` nodes.
pub fn doubled(store: &mut TermStore, doublings: u32) -> TermId {
    let mut term = store.var(Index::ZERO);
    for _ in 0..doublings {
        term = store.app(term, term);
    }
    store.abs(term)
}

/// `x x x … x` under one abstraction: a spine of `applications`
/// applications nested to the left.
pub fn left_nested(store: &mut TermStore, applications: u32) -> TermId {
    let variable = store.var(Index::ZERO);
    let chain = store.app_many(variable, (0..applications).map(|_| variable));
    store.abs(chain)
}

/// `x (x (x … x))` under one abstraction: `applications` applications
/// nested to the right.
pub fn right_nested(store: &mut TermStore, applications: u32) -> TermId {
    let variable = store.var(Index::ZERO);
    let mut chain = variable;
    for _ in 0..applications {
        chain = store.app(variable, chain);
    }
    store.abs(chain)
}

/// Fills `store` with about `nodes` nodes that have nothing to do with one
/// another or with anything built later: variables of ever higher index,
/// applied in pairs.
pub fn unrelated_nodes(store: &mut TermStore, nodes: u32) {
    let mut previous = store.var(Index::new(1_000));
    for index in 0..nodes / 2 {
        let variable = store.var(Index::new(1_001 + index));
        previous = store.app(variable, previous);
    }
}

// Pictures.

pub fn dimensions(width: u32, height: u32) -> Dimensions {
    Dimensions::new(Width::new(width), Height::new(height))
}

pub fn style_of(alternative: bool) -> Style {
    if alternative { Style::Alternative } else { Style::Standard }
}

/// The rows of a picture drawn in a test source: one row per line,
/// indentation and blank lines ignored.
pub fn rows(picture: &str) -> Vec<&str> {
    picture.lines().map(str::trim).filter(|row| !row.is_empty()).collect()
}

/// The pixels of a bitmap as the specification reports its own: rows from
/// the top, `true` for a lit pixel.
pub fn pixels(bitmap: &Bitmap) -> Vec<Vec<bool>> {
    let dimensions = bitmap.dimensions();
    (0..dimensions.height.get())
        .map(|row| {
            (0..dimensions.width.get())
                .map(|column| {
                    bitmap.get(Column::new(column), Row::new(row)).is_some_and(Pixel::is_lit)
                })
                .collect()
        })
        .collect()
}

/// A picture as text, for failure messages.
pub fn shown(pixels: &[Vec<bool>]) -> String {
    let mut text = String::new();
    for row in pixels {
        text.extend(row.iter().map(|&lit| if lit { '#' } else { '.' }));
        text.push('\n');
    }
    text
}

/// A picture with every pixel repeated `factor` times each way.
pub fn enlarged(pixels: &[Vec<bool>], factor: usize) -> Vec<Vec<bool>> {
    pixels
        .iter()
        .flat_map(|row| {
            let wide: Vec<bool> =
                row.iter().flat_map(|&pixel| std::iter::repeat_n(pixel, factor)).collect();
            std::iter::repeat_n(wide, factor)
        })
        .collect()
}

// Files, read back by the rules of their formats. Each reader returns the
// rows from the top, `true` for a white pixel.

/// Reads a raw PBM file (`P4`).
pub fn white_pixels_of_pbm(file: &[u8]) -> Vec<Vec<bool>> {
    let mut parts = file.splitn(3, |&byte| byte == b'\n');
    assert_eq!(parts.next(), Some(&b"P4"[..]));
    let size = std::str::from_utf8(parts.next().expect("a size line")).expect("text");
    let data = parts.next().expect("pixel data");
    let (width, height) = size.split_once(' ').expect("width and height");
    let (width, height): (usize, usize) = (width.parse().unwrap(), height.parse().unwrap());
    let row_bytes = width.div_ceil(8);
    assert_eq!(data.len(), row_bytes * height);
    // In a PBM file a one is black.
    unpack(data, row_bytes, width, height)
        .map(|row| row.iter().map(|&one| !one).collect())
        .collect()
}

/// Reads a one-bit BMP file.
pub fn white_pixels_of_bmp(file: &[u8]) -> Vec<Vec<bool>> {
    let number = |offset: usize| {
        u32::from_le_bytes(file[offset..offset + 4].try_into().expect("four bytes")) as usize
    };
    assert_eq!(&file[..2], b"BM");
    assert_eq!(number(2), file.len());
    let (start, width, height) = (number(10), number(18), number(22));
    let row_bytes = width.div_ceil(32) * 4;
    assert_eq!(file.len(), start + row_bytes * height);
    // A bit is an index into the palette, whose entries are blue, green,
    // red and a zero.
    let is_white = |index: usize| match &file[54 + 4 * index..58 + 4 * index] {
        [0xFF, 0xFF, 0xFF, 0x00] => true,
        [0x00, 0x00, 0x00, 0x00] => false,
        other => panic!("a colour that is neither black nor white: {other:?}"),
    };
    let palette = [is_white(0), is_white(1)];
    let mut rows: Vec<Vec<bool>> = unpack(&file[start..], row_bytes, width, height)
        .map(|row| row.iter().map(|&one| palette[usize::from(one)]).collect())
        .collect();
    // The bottom row comes first.
    rows.reverse();
    rows
}

/// Reads a one-bit greyscale PNG image, with a decoder that is told to
/// verify the check of every chunk and of the zlib stream, and that reads
/// on to the end of the file.
pub fn white_pixels_of_png(file: &[u8]) -> Vec<Vec<bool>> {
    let mut decoder = ::png::Decoder::new(std::io::Cursor::new(file));
    decoder.ignore_checksums(false);
    let mut reader = decoder.read_info().expect("a PNG header");
    let mut scanlines = vec![0; reader.output_buffer_size().expect("a small image")];
    let frame = reader.next_frame(&mut scanlines).expect("image data");
    assert_eq!(frame.color_type, ::png::ColorType::Grayscale);
    assert_eq!(frame.bit_depth, ::png::BitDepth::One);
    assert!(!reader.info().interlaced);
    reader.finish().expect("the end of the file");
    let (width, height) = (frame.width as usize, frame.height as usize);
    // In a greyscale image a one is white.
    unpack(&scanlines, frame.line_size, width, height).collect()
}

/// The bits of `height` packed rows of `row_bytes` bytes, `width` to a row.
fn unpack(
    data: &[u8],
    row_bytes: usize,
    width: usize,
    height: usize,
) -> impl Iterator<Item = Vec<bool>> {
    (0..height).map(move |row| {
        let packed = &data[row * row_bytes..(row + 1) * row_bytes];
        (0..width).map(|column| packed[column / 8] & (0x80 >> (column % 8)) != 0).collect()
    })
}

// Running.

/// Runs `test` on a thread with a deliberately small stack, so that any
/// recursion proportional to the input fails loudly.
pub fn with_small_stack(test: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(test)
        .expect("thread spawns")
        .join()
        .expect("test passes on a small stack");
}

/// A writer that keeps nothing and counts what it is given.
#[derive(Default)]
pub struct CountingWriter {
    /// The number of bytes written.
    pub bytes: u64,
    /// The number of times something was written.
    pub writes: u64,
    /// The most bytes written at once.
    pub largest_write: usize,
}

impl std::io::Write for CountingWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.bytes += bytes.len() as u64;
        self.writes += 1;
        self.largest_write = self.largest_write.max(bytes.len());
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
