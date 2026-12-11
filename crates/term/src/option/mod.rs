//! Options that have names.
//!
//! Many choices in this workspace are small enums: a style of diagram, a
//! reduction strategy, a file format. A command line, a configuration file
//! and a report all need the same four things of such an enum, and need
//! them to agree: the list of its alternatives, a stable name for each, a
//! way to print the name and a way to read it back. [`named_option!`]
//! derives all four from one table, and [`UnknownName`] is the one error
//! every such enum reports for a name it does not have.
//!
//! # Grammar
//!
//! ```text
//! named_option! {
//!     Type: "kind" {
//!         Variant => "name",
//!         Variant => "name",
//!         …
//!     }
//! }
//! ```
//!
//! `Type` is an enum without fields that is `Copy`, declared as usual, with
//! its own attributes and documentation. `"kind"` says in a word or two
//! what its values are, for error messages and documentation: `"style"`,
//! `"raster format"`. Each `Variant` is one of its variants and `"name"`
//! the name of that variant, by convention lower-case words joined by
//! hyphens. At least one variant; a comma after the last is optional.
//!
//! # What is generated
//!
//! ```
//! use lambda_term::option::{UnknownName, named_option};
//!
//! /// How a picture is coloured.
//! #[derive(Clone, Copy, PartialEq, Eq, Debug)]
//! pub enum Polarity {
//!     /// White lines on black.
//!     LightOnDark,
//!     /// Black lines on white.
//!     DarkOnLight,
//! }
//!
//! named_option! {
//!     Polarity: "polarity" {
//!         LightOnDark => "light-on-dark",
//!         DarkOnLight => "dark-on-light",
//!     }
//! }
//!
//! // The alternatives, each once, in the order of the table.
//! assert_eq!(Polarity::ALL, [Polarity::LightOnDark, Polarity::DarkOnLight]);
//! // Their names, in the same order.
//! assert_eq!(Polarity::NAMES, ["light-on-dark", "dark-on-light"]);
//! // The name of one, in a `const fn`.
//! assert_eq!(Polarity::DarkOnLight.name(), "dark-on-light");
//! // `Display` writes the name, and honours width and alignment.
//! assert_eq!(format!("[{:>15}]", Polarity::LightOnDark), "[  light-on-dark]");
//! // `FromStr` reads exactly the names.
//! assert_eq!("dark-on-light".parse(), Ok(Polarity::DarkOnLight));
//! let error: UnknownName = "sepia".parse::<Polarity>().unwrap_err();
//! assert_eq!(
//!     error.to_string(),
//!     "unknown polarity \"sepia\": expected light-on-dark or dark-on-light"
//! );
//! ```
//!
//! The invocation above expands to this, with every path spelled out so
//! that the caller needs nothing in scope:
//!
//! ```
//! # #[derive(Clone, Copy, PartialEq, Eq, Debug)]
//! # pub enum Polarity { LightOnDark, DarkOnLight }
//! impl Polarity {
//!     /// Every polarity, each once, in the order of its table of names.
//!     pub const ALL: [Self; 2] = [Self::LightOnDark, Self::DarkOnLight];
//!
//!     /// The name of every polarity, in the order of `ALL`.
//!     pub const NAMES: [&'static str; 2] = ["light-on-dark", "dark-on-light"];
//!
//!     /// The stable, machine-readable name of the polarity:
//!     /// `light-on-dark`, `dark-on-light`.
//!     #[must_use]
//!     pub const fn name(self) -> &'static str {
//!         match self {
//!             Self::LightOnDark => "light-on-dark",
//!             Self::DarkOnLight => "dark-on-light",
//!         }
//!     }
//! }
//!
//! // Checked when the crate is compiled: no variant twice, no name twice.
//! const _: () = {
//!     let variants = [Polarity::LightOnDark as usize, Polarity::DarkOnLight as usize];
//!     assert!(lambda_term::option::are_distinct(&variants));
//!     assert!(lambda_term::option::names_are_distinct(&Polarity::NAMES));
//! };
//!
//! impl std::fmt::Display for Polarity {
//!     fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
//!         formatter.pad(self.name())
//!     }
//! }
//!
//! impl std::str::FromStr for Polarity {
//!     type Err = lambda_term::option::UnknownName;
//!
//!     fn from_str(name: &str) -> Result<Self, Self::Err> {
//!         match Self::NAMES.iter().position(|known| *known == name) {
//!             Some(position) => Ok(Self::ALL[position]),
//!             None => Err(lambda_term::option::UnknownName {
//!                 kind: "polarity",
//!                 given: name.to_owned(),
//!                 expected: &Self::NAMES,
//!             }),
//!         }
//!     }
//! }
//! ```
//!
//! # What cannot go wrong
//!
//! The table is checked by the compiler, so `ALL` lists every variant
//! exactly once and no two variants share a name. A variant that is left
//! out makes the `match` in `name` incomplete:
//!
//! ```compile_fail,E0004
//! use lambda_term::option::named_option;
//!
//! #[derive(Clone, Copy)]
//! enum Answer { Yes, No, Perhaps }
//!
//! named_option! { Answer: "answer" { Yes => "yes", No => "no" } }
//! ```
//!
//! A variant that is listed twice, or a name that is used twice, fails an
//! assertion while the crate is compiled:
//!
//! ```compile_fail,E0080
//! use lambda_term::option::named_option;
//!
//! #[derive(Clone, Copy)]
//! enum Answer { Yes, No }
//!
//! named_option! { Answer: "answer" { Yes => "yes", No => "no", Yes => "aye" } }
//! ```
//!
//! ```compile_fail,E0080
//! use lambda_term::option::named_option;
//!
//! #[derive(Clone, Copy)]
//! enum Answer { Yes, No }
//!
//! named_option! { Answer: "answer" { Yes => "yes", No => "yes" } }
//! ```

mod named_option;
mod unknown_name;

#[doc(hidden)]
pub use self::named_option::{are_distinct, names_are_distinct};
pub use self::unknown_name::UnknownName;
#[doc(inline)]
pub use crate::__named_option as named_option;
