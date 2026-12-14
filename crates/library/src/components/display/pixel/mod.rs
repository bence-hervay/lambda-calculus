//! Pixels: terms whose diagrams are squares of one size and many shades.
//!
//! A pixel of [size](PixelSize) `k` is a square of `4P − 5` pixels a side,
//! `P = k(k + 2)`, and its [shade](Shade) is how much of it is lit. What a
//! pixel can show follows from how a Tromp diagram is drawn:
//!
//! * an occurrence takes a slot of four columns, its stem in the second;
//! * an abstraction draws its line on the lower row of a band, across its
//!   whole body; so a column under an occurrence `y` binders deep is lined
//!   on every lower row down to `y`, and lines fall on lower rows only;
//! * below the occurrences an application links the stems of its two parts
//!   at the depth of the deeper, and both stems reach down to the link.
//!
//! A lined block `λ^h` lights at most the lower rows of its four columns
//! and the upper rows of their stems: five pixels of eight. **No texture
//! is denser than 5/8.** A stem stays dark only where everything it is
//! linked with is shallow, so the drawing rules put a lit stem after every
//! lined block: the smallest lit mark is a bar and a stem.
//!
//! # The slots of a shade
//!
//! In the rows where every block is drawn, a slot is one of five
//! [`Slot`]s: dark `f`, a stem `e`, lined `c`, lined with a stem `a`, and
//! the bar `b` that ends a block. A pixel's [`pattern`](Shade::pattern) is
//! the slots of one pitch, from the selector the grid puts before it:
//! `marks` units, each two stems, dark slots, lined slots and a bar. The
//! border between two pixels, the last bar, the selector and the pixel's
//! own head, is itself the mark `b e e`, so a field of one shade is one
//! texture, its marks the same distance apart across a border as inside a
//! pixel. The [`ladder`](PixelSize::ladder) is every shade whose texture is
//! even in that way, from [`Shade::empty`] to [`Shade::full`]; a
//! [`Gradient`] is a few of them in equal steps, along one parameter, and
//! [`Gradient::DEFAULT`] is the ladder a display is drawn in. [`Binary`] is
//! the two ends alone, the pixels of most contrast for pictures of two
//! colours.
//!
//! # Laws
//!
//! Every shade of a size has the same footprint, `4P − 5` pixels a side:
//! the keeper, the last bar, reaches deeper than any link of the other
//! units can, by [`margin`](PixelSize::margin) bands. In every band of the
//! texture, a pitch of `4P` columns lights exactly
//!
//! ```text
//! 8·marks + 4·lined + stems     of 8P pixels:
//!   empty  (1 mark)                     8 / 8P        = 1/P → 0
//!   lined  (1 mark, P − 3 lined)        (4P − 4) / 8P → 1/2
//!   full   (1 mark, P − 3 with stems)   (5P − 7) / 8P → 5/8
//! ```
//!
//! [`Shade::texture`] is that count, and the tests check it against the
//! drawn bitmap at every size they draw. Above and below the texture are
//! the pixel's own binder, the links of its dark slots and the links of its
//! blocks, a border of `O(log P)` bands out of `2P`.
//!
//! ```
//! use lambda_library::components::display::pixel::{PixelSize, Shade};
//!
//! let size = PixelSize::new(4)?;
//! assert_eq!(size.pitch().0, 24);
//! assert_eq!(size.side(), 91);
//! assert_eq!(Shade::empty(size).to_string(), "eefffffffffffffffffffffb");
//! assert_eq!(Shade::full(size).to_string(), "eeaaaaaaaaaaaaaaaaaaaaab");
//! assert_eq!(Shade::new(size, 8, 0, 0)?.to_string(), "eebeebeebeebeebeebeebeeb");
//! assert_eq!(size.ladder().len(), 50);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod binary;
mod gradient;
mod shade;
mod size;
pub(crate) mod term;
#[cfg(test)]
mod tests;

use lambda_term::analysis::measure;
use lambda_term::{Importer, Node, TermId, TermStore};

pub use self::binary::Binary;
pub use self::gradient::{Gradient, GradientError};
pub use self::shade::{Density, Shade, ShadeError, Slot};
pub use self::size::{PixelSize, PixelSizeOutOfRange, Slots};
use crate::encoding::{DecodeError, Encoding, Found};
use crate::reference::{Sampled, Specified};
use crate::typed::{Signature, TermType, Typed};

/// One pixel as a closed term: `λd. PIXEL`, its keeper referring to `d`
/// as it refers to the root of a display. Its native value is its
/// [`Shade`], which carries its size.
pub struct Pixel(());

impl TermType for Pixel {
    type Value = Shade;

    fn signature() -> Signature {
        Signature::named("Pixel")
    }
}

/// Written as the pixel term of its shade, under a root of its own. Read
/// back by its form, then built again and compared: only the canonical term
/// of a shade decodes.
impl Encoding for Pixel {
    fn encode(shade: &Shade, store: &mut TermStore) -> Typed<Self> {
        let pixel = term::pixel(store, *shade, 0);
        Typed::assume(store.abs(pixel))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Shade, DecodeError> {
        let error = |found| DecodeError::new(Self::signature(), found, term);
        let Node::Abs(pixel) = store.node(term) else {
            return Err(error(Found::Binders { expected: 1, found: 0 }));
        };
        let shade = shade_of(store, pixel).ok_or_else(|| error(Found::Body))?;
        let mut scratch = TermStore::new();
        let canonical = Self::encode(&shade, &mut scratch).term();
        let copy = Importer::new().import(store, term, &mut scratch);
        if copy == canonical { Ok(shade) } else { Err(error(Found::Body)) }
    }
}

/// The shade a pixel term `λp. …` has the form of: its size from its
/// occurrences, `P − 1`, and its units from its pieces. The form only; the
/// caller compares with the canonical term.
pub(crate) fn shade_of(store: &TermStore, pixel: TermId) -> Option<Shade> {
    let occurrences = measure(store, pixel).variable_occurrences;
    let size = PixelSize::all().find(|size| u64::from(size.slots().0) == occurrences)?;
    let units = term::units_of(store, pixel, size.block_depth())?;
    let marks = u32::try_from(units.len()).ok()?;
    let lined: usize = units.iter().map(|unit| unit.stems.len()).sum();
    let stems = units.iter().flat_map(|unit| &unit.stems).filter(|&&stem| stem).count();
    Shade::new(size, marks, u32::try_from(lined).ok()?, u32::try_from(stems).ok()?).ok()
}

/// The shades of the ladder of the smallest size, the size of the samples
/// of a [`Display`](super::grid::Display), so that every sample can be
/// written into every display.
impl Sampled for Pixel {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        PixelSize::new(PixelSize::MIN)
            .map(PixelSize::ladder)
            .unwrap_or_default()
            .into_iter()
            .map(|shade| Specified::value(shade, store))
            .collect()
    }
}
