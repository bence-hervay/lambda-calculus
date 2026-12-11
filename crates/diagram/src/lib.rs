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
//! three things, each built from the one before:
//!
//! | step                | result      | what it is                                   |
//! |---------------------|-------------|----------------------------------------------|
//! | [`layout()`]        | [`Diagram`] | the lines, as a list of typed [`Segment`]s   |
//! | [`Diagram::bitmap`] | [`Bitmap`]  | one bit per pixel, every line one pixel wide |
//! | [`export`]          | files       | PBM, PNG, SVG and text                       |
//!
//! The rules of the picture are stated in [`layout`](mod@layout), and
//! [`specification`] holds the definition the layout is tested against.
//!
//! # Example
//!
//! ```
//! use lambda_diagram::export::{Polarity, pbm};
//! use lambda_diagram::{Limits, Options, Role, layout};
//! use lambda_term::{Index, TermStore};
//!
//! // K = λx. λy. x
//! let mut store = TermStore::new();
//! let x = store.var(Index::new(1));
//! let k = store.abs_many(2, x);
//!
//! // The lines: two abstractions and one variable.
//! let diagram = layout(&store, k, &Options::default())?;
//! let roles: Vec<Role> = diagram.segments().iter().map(|segment| segment.role).collect();
//! assert_eq!(roles, [Role::AbstractionLine, Role::AbstractionLine, Role::VariableStem]);
//!
//! // The pixels. `Display` shows lit pixels as `#`.
//! let bitmap = diagram.bitmap(&Limits::default())?;
//! assert_eq!(bitmap.to_string(), "###\n.#.\n###\n.#.\n.#.\n");
//!
//! // A file: white lines on a black background unless asked otherwise.
//! let mut file = Vec::new();
//! pbm::write_plain(&bitmap, Polarity::default(), &mut file)?;
//! assert_eq!(file, b"P1\n3 5\n000\n101\n000\n101\n101\n");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Size
//!
//! A diagram has up to three segments for every node of the term *as a
//! tree*, and its bitmap is four pixels wide per variable and two pixels high
//! per level of nesting. Terms in a store are graphs that can be
//! exponentially smaller than their trees, so both sizes are worked out on
//! the graph and checked against [`Limits`] before anything is built. No
//! part of the crate recurses on the host stack in proportion to the term,
//! except the [`specification`].

pub mod bitmap;
mod diagram;
pub mod export;
pub mod geometry;
pub mod layout;
mod limits;
pub mod specification;

pub use bitmap::{Bitmap, BitmapError, Scale};
pub use diagram::Diagram;
pub use export::Polarity;
pub use geometry::{Column, Dimensions, Height, Line, Role, Row, Segment, Width};
pub use layout::{LayoutError, Options, Style, layout};
pub use limits::Limits;
