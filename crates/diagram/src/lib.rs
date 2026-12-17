//! Tromp diagrams of lambda terms: layout, bitmap and export.
//!
//! A [lambda diagram](https://tromp.github.io/cl/diagrams.html) draws a term
//! with nothing but horizontal and vertical lines. An abstraction is a
//! horizontal line. A variable is a vertical line hanging down from the line
//! of the abstraction that binds it. An application is a horizontal link
//! between the leftmost variables of its function and its argument. Here are
//! `λx. x`, `λx y. x` and `λf x. f (f x)`:
//!
//! ```text
//! ███      ███      ███████████
//!  █        █        █   █
//!  █       ███      ███████████
//!           █        █   █   █
//!           █        █   █████
//!                    █   █
//!                    █████
//!                    █
//!                    █
//! ```
//!
//! The crate turns a term in a [`TermStore`](lambda_term::TermStore) into
//! pixels and files:
//!
//! | step                             | result      | what it is                                   |
//! |----------------------------------|-------------|----------------------------------------------|
//! | [`draw()`]                       | [`Bitmap`]  | one bit per pixel, every line one pixel wide |
//! | [`layout()`]                     | [`Diagram`] | the lines, as a list of typed [`Segment`]s   |
//! | [`Diagram::bitmap`]              | [`Bitmap`]  | the same bitmap, from the list               |
//! | [`frame()`]                      | [`Greymap`] | the picture shrunk into a frame of a chosen size, a grey per pixel |
//! | [`export`]                       | files       | PBM, BMP, PNG, SVG and text                  |
//! | [`render()`]                     | a file      | all of the above in one call, in a [`PictureFormat`] chosen while the program runs |
//!
//! [`draw()`] is the short way to a picture; [`layout()`] is for whoever
//! wants to know which line stands for which node, or wants vector
//! graphics. [`frame()`] is for a term whose picture is too large to look
//! at: every output pixel is how much of the part of the picture it stands
//! for is lit, counted exactly. [`render()`] is for whoever is told the
//! format by a user. A
//! [`Layouter`] does any of them for many terms of one store, such as the
//! frames of a reduction, and remembers what the terms share.
//! [`specification`] holds the definition all of it is tested against.
//!
//! # Example
//!
//! ```
//! use lambda_diagram::export::pbm;
//! use lambda_diagram::{PixelLimit, Role, draw, layout};
//! use lambda_term::{Index, TermStore};
//!
//! // K = λx. λy. x
//! let mut store = TermStore::new();
//! let x = store.var(Index::new(1));
//! let k = store.abs_many(2, x);
//!
//! // The pixels. `Display` shows lit pixels as `#`.
//! let bitmap = draw(&store, k)?;
//! assert_eq!(bitmap.to_string(), "###\n.#.\n###\n.#.\n.#.\n");
//!
//! // The lines: two abstractions and one variable.
//! let diagram = layout(&store, k)?;
//! let roles: Vec<Role> = diagram.segments().iter().map(|segment| segment.role()).collect();
//! assert_eq!(roles, [Role::AbstractionLine, Role::AbstractionLine, Role::VariableStem]);
//! assert_eq!(diagram.bitmap(PixelLimit::DEFAULT)?, bitmap);
//!
//! // A file: white lines on a black background unless asked otherwise.
//! let mut file = Vec::new();
//! pbm::write_plain(&bitmap, &mut file)?;
//! assert_eq!(file, b"P1\n3 5\n000\n101\n000\n101\n101\n");
//! # Ok::<(), lambda_diagram::Error>(())
//! ```
//!
//! # The picture
//!
//! Horizontally, every variable occurrence owns three pixel columns, with
//! its vertical line in the middle one, and neighbouring occurrences are one
//! blank column apart. A term with `v` occurrences is therefore `4v − 1`
//! pixels wide, and whatever stands to its right begins `4v` pixels further
//! on.
//!
//! Vertically, the picture is divided into *bands*. **Band `y` is where the
//! binder of level `y` draws its line, and a subterm at depth `y` starts in
//! band `y`**: an abstraction at depth `y` is the binder of level `y`, so
//! its line is in the band it starts in, and its body starts one band
//! further down. Band `y` owns two pixel rows, an upper one, `2y − 1`, and
//! a lower one, `2y`; band 0 has only its lower row. The *height* of a term
//! is the number of bands below its own that its picture reaches: 0 for a
//! variable, one more than its body for an abstraction, one more than the
//! taller of its two parts for an application.
//!
//! In the [standard style](Style::Standard), a term whose left edge is
//! column `x` and which starts in band `y` is drawn like this:
//!
//! * A variable with de Bruijn index `n` is a [stem](Role::VariableStem) in
//!   column `x + 1`, from the upper row of band `y − n`, which lies
//!   directly below the line of its binder, down to the lower row of band
//!   `y`.
//! * An abstraction is a [line](Role::AbstractionLine) on the lower row of
//!   band `y` across the whole width of its body, which is drawn at the
//!   same `x` in band `y + 1`.
//! * An application draws its function at `x` and its argument to the right
//!   of it, both in band `y`. Each of the two ends in a stem in the column
//!   of its leftmost variable. Let `m` be the lowest band either of them
//!   reaches. The [link](Role::ApplicationLink) joins the two stems on the
//!   lower row of band `m`. The argument's stem is
//!   [lengthened](Role::ArgumentStemExtension) down to the link if it does
//!   not reach it, and the function's stem is
//!   [lengthened](Role::FunctionStemExtension) through the link to the
//!   lower row of band `m + 1`, where it becomes the stem of the
//!   application.
//!
//! The picture of a closed term of height `h` is `2h + 1` pixels high. The
//! identity `λx. x` and `K = λx y. x` come out as
//!
//! ```text
//! ###      ###
//! .#.      .#.
//! .#.      ###
//!          .#.
//!          .#.
//! ```
//!
//! The [alternative style](Style::Alternative) differs in two ways. A
//! variable stops one band higher, on the line of the innermost abstraction
//! around it, and nothing is drawn below a link: both stems of an
//! application are lengthened exactly down to it. And an application links
//! the nearest stems instead of the leftmost: the stem an application offers
//! to a link on its right is the one its own link *ends* in, and the stem it
//! offers to a link on its left is the one its own link *starts* from. (A
//! variable offers its only stem to both, an abstraction the stems of its
//! body.) The picture is two rows shorter, `2h − 1` pixels.
//!
//! ## Open terms
//!
//! A free variable is treated as bound by an abstraction above the picture
//! whose line is not drawn. A term that needs `k` such abstractions to be
//! closed starts in band `k`, so its picture is exactly the picture of its
//! closure `λ … λ. t` without the `k` outer lines: free variables stick out
//! at the top, the further the more distant their invisible binder, and the
//! height is `2(k + h) + 1` pixels (`2(k + h) − 1` in the alternative
//! style). Row 0, where the outermost invisible line would be, stays blank.
//!
//! # Options with names
//!
//! The choices a command line would offer, [`Style`], [`PictureFormat`],
//! [`Polarity`], [`png::Compression`](export::png::Compression) and, for
//! the classes of an SVG file, [`Role`], are
//! [named options](lambda_term::option): each has `ALL`, `NAMES`, `name()`,
//! and prints and parses its names, with
//! [`UnknownName`](lambda_term::option::UnknownName) for a name it does not
//! have. So is [`RasterFormat`], the six picture formats that store
//! pixels, which knows what each of them can hold.
//!
//! ```
//! use lambda_diagram::{PictureFormat, Style};
//!
//! assert_eq!("alternative".parse(), Ok(Style::Alternative));
//! assert_eq!(
//!     PictureFormat::NAMES,
//!     ["pbm", "plain-pbm", "pgm", "plain-pgm", "bmp", "png", "svg", "blocks", "ascii"]
//! );
//! assert_eq!(
//!     "gif".parse::<PictureFormat>().unwrap_err().to_string(),
//!     "unknown picture format \"gif\": \
//!      expected pbm, plain-pbm, pgm, plain-pgm, bmp, png, svg, blocks or ascii"
//! );
//! ```
//!
//! A format with the options and the limit it takes is a [`Rendering`]:
//! what a program builds from the choices of its user and hands to
//! [`render_with`] or to a [`Layouter`].
//!
//! # Size and cost
//!
//! A diagram has up to three segments for every node of the term *as a
//! tree*, and its bitmap is four pixels wide per variable and two pixels
//! high per level of nesting. Terms in a store are graphs that can be
//! exponentially smaller than their trees, so the size of a diagram is
//! worked out on the graph, as an [`Extent`], and checked against a
//! [`SegmentLimit`] or a [`PixelLimit`] before anything is built. A refusal
//! is an error that says how large the diagram would have been and what
//! the limit is.
//!
//! Every stage is linear in what it reads or writes, and none hashes:
//!
//! | stage                | work                                                        |
//! |----------------------|-------------------------------------------------------------|
//! | measuring a term     | one step per distinct subterm not measured before           |
//! | placing its segments | one step per node of the tree; at most one more than there are segments |
//! | drawing them         | at most two byte writes per segment and nine per eight lit pixels |
//! | a new bitmap         | one byte cleared per eight pixels                           |
//! | a frame              | a walk over the graph as far as the frame needs, a few steps per subterm visited, and a pass over the frame |
//! | a raster file        | every byte of the bitmap read once, every byte of the file written once |
//!
//! The counts are [`LayoutMetrics`], which every [`Layouter`] keeps, and
//! the tests of the crate check them against these bounds. No part of the
//! crate recurses on the host stack in proportion to the term, except the
//! [`specification`].

pub mod bitmap;
mod diagram;
mod error;
pub mod export;
pub mod frame;
pub mod geometry;
mod greymap;
mod layout;
mod render;
pub mod specification;
#[cfg(test)]
mod testing;

pub use bitmap::{Bitmap, BitmapError, Pixel, PixelLimit};
pub use diagram::{Diagram, Role, Segment, SegmentConsumer, Style};
pub use error::Error;
pub use export::{
    BitmapEncoding, ExportError, ExportOptions, PictureFormat, Polarity, RasterFormat,
};
pub use frame::{
    Anchor, Aspect, Bands, ComposeOptions, Coverage, Coverages, Frame, FrameError, FrameMemory,
    FrameOptions, Framing, Inset, InvalidAspect, Lead, LocateOptions, MarkedCoverages, Placement,
    Rectangle, Rounding, Skip, frame, frame_with,
};
pub use geometry::{
    Column, Dimensions, Height, InvalidScale, InvalidScaleRatio, Line, Orientation, PictureSize,
    Position, Row, Scale, ScaleRatio, ScaleRatios, Width,
};
pub use greymap::{Grey, Greymap};
pub use layout::{
    DrawOptions, Extent, LayoutError, LayoutMetrics, LayoutOptions, Layouter, PictureTooLarge,
    SegmentLimit, draw, draw_with, layout, layout_with,
};
pub use render::{CanvasSize, Picture, RenderOptions, Rendering, render, render_with};

/// The README's examples, compiled and run as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
