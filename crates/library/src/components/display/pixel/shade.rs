//! What a pixel shows: its shade, and the slots it draws.

use std::fmt;

use super::size::PixelSize;

/// One slot of a pixel's texture as it shows in the rows where every lined
/// block is drawn: four columns, the middle one where a stem would be.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Slot {
    /// Nothing: an occurrence whose stem ends above the texture.
    Dark,
    /// A stem alone: an occurrence whose stem runs down to a deep link.
    Stem,
    /// Lines on every band across all four columns, and no stem.
    Lined,
    /// Lines across all four columns and a stem.
    LinedStem,
    /// The last slot of a block: lines across three columns, a stem, and
    /// the gap after it dark.
    Bar,
}

impl Slot {
    /// Every slot.
    pub const ALL: [Self; 5] = [Self::Dark, Self::Stem, Self::Lined, Self::LinedStem, Self::Bar];

    /// The letter a slot is written with: `f`, `e`, `c`, `a`, `b`.
    #[must_use]
    pub const fn letter(self) -> char {
        match self {
            Self::Dark => 'f',
            Self::Stem => 'e',
            Self::Lined => 'c',
            Self::LinedStem => 'a',
            Self::Bar => 'b',
        }
    }

    /// The pixels the slot lights on the upper and the lower row of a band.
    #[must_use]
    pub const fn lit(self) -> (u32, u32) {
        match self {
            Self::Dark => (0, 0),
            Self::Stem => (1, 1),
            Self::Lined => (0, 4),
            Self::LinedStem => (1, 4),
            Self::Bar => (1, 3),
        }
    }
}

/// What a pixel shows, for a [`PixelSize`]: `marks` marks spread evenly over
/// the pitch, `lined` slots lined between them, and `stems` of those lined
/// slots with a stem.
///
/// A mark is a bar and two stems, `b e e`: the drawing rules put a stem
/// after every lined block, and the border between two pixels, the keeper's
/// bar, the selector and the pixel's head, is such a mark. Cyclically from
/// the selector, a pitch is `marks` units, each `e e`, its dark slots `f`,
/// its lined slots `c` or `a` and its bar `b`; the units' lengths, the
/// lined slots among them and the stems among those are each spread as
/// evenly as whole slots allow.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Shade {
    size: PixelSize,
    marks: u32,
    lined: u32,
    stems: u32,
}

/// A shade that cannot be drawn at its size.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ShadeError {
    /// No marks: the border between two pixels is one already.
    NoMarks,
    /// More marks than the pitch holds: three slots each.
    TooManyMarks {
        /// The marks asked for.
        marks: u32,
        /// The most there is room for.
        most: u32,
    },
    /// More lined slots than the units leave between their marks.
    TooManyLined {
        /// The lined slots asked for.
        lined: u32,
        /// The most there is room for.
        most: u32,
    },
    /// More stems than there are lined slots to carry them.
    TooManyStems {
        /// The stems asked for.
        stems: u32,
        /// The lined slots.
        most: u32,
    },
}

impl fmt::Display for ShadeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NoMarks => write!(formatter, "a shade has at least one mark"),
            Self::TooManyMarks { marks, most } => {
                write!(formatter, "{marks} marks were asked for; the pitch holds {most}")
            }
            Self::TooManyLined { lined, most } => {
                write!(formatter, "{lined} lined slots were asked for; the marks leave {most}")
            }
            Self::TooManyStems { stems, most } => {
                write!(formatter, "{stems} stems were asked for; there are {most} lined slots")
            }
        }
    }
}

impl std::error::Error for ShadeError {}

/// The pixels a texture lights in a band of one pitch, against those it has.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Density {
    /// The lit pixels.
    pub lit: u64,
    /// All the pixels.
    pub area: u64,
}

impl Density {
    /// The density as a float, for printing.
    #[must_use]
    pub fn ratio(self) -> f64 {
        #[expect(clippy::cast_precision_loss, reason = "for printing only")]
        let ratio = self.lit as f64 / self.area as f64;
        ratio
    }
}

/// One unit of a pitch: its dark slots and, for each lined slot in order,
/// whether it has a stem. Its two stems before and its bar after are
/// implied.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct Unit {
    pub(super) dark: u32,
    pub(super) stems: Vec<bool>,
}

impl Shade {
    /// The shade with `marks` marks, `lined` lined slots and `stems` stems.
    ///
    /// # Errors
    ///
    /// Fails if there are no marks, more than a third of the pitch, more
    /// lined slots than the marks leave or more stems than lined slots.
    pub const fn new(
        size: PixelSize,
        marks: u32,
        lined: u32,
        stems: u32,
    ) -> Result<Self, ShadeError> {
        let pitch = size.pitch().0;
        if marks == 0 {
            return Err(ShadeError::NoMarks);
        }
        if marks > pitch / 3 {
            return Err(ShadeError::TooManyMarks { marks, most: pitch / 3 });
        }
        if lined > pitch - 3 * marks {
            return Err(ShadeError::TooManyLined { lined, most: pitch - 3 * marks });
        }
        if stems > lined {
            return Err(ShadeError::TooManyStems { stems, most: lined });
        }
        Ok(Self { size, marks, lined, stems })
    }

    /// The darkest shade: one mark, the border.
    #[must_use]
    pub const fn empty(size: PixelSize) -> Self {
        Self { size, marks: 1, lined: 0, stems: 0 }
    }

    /// The lightest shade: one mark, and every other slot lined with a stem.
    #[must_use]
    pub const fn full(size: PixelSize) -> Self {
        let free = size.pitch().0 - 3;
        Self { size, marks: 1, lined: free, stems: free }
    }

    /// The size the shade is drawn at.
    #[must_use]
    pub const fn size(self) -> PixelSize {
        self.size
    }

    /// The marks in a pitch.
    #[must_use]
    pub const fn marks(self) -> u32 {
        self.marks
    }

    /// The lined slots in a pitch.
    #[must_use]
    pub const fn lined(self) -> u32 {
        self.lined
    }

    /// The lined slots that have a stem.
    #[must_use]
    pub const fn stems(self) -> u32 {
        self.stems
    }

    /// The units of a pitch, from the selector.
    pub(super) fn units(self) -> Vec<Unit> {
        let pitch = self.size.pitch().0;
        let marks = self.marks;
        let starts: Vec<u32> = (0..=marks).map(|unit| spread(unit, marks, pitch)).collect();
        let free: Vec<u32> = starts.windows(2).map(|pair| pair[1] - pair[0] - 3).collect();
        // Each unit's lined slots are its share of them, rounded so that the
        // shares up to every unit add up: no unit is off by a whole slot.
        let total_free = u64::from(pitch - 3 * marks);
        let share = |free_before: u64| {
            if total_free == 0 {
                0
            } else {
                (2 * u64::from(self.lined) * free_before + total_free) / (2 * total_free)
            }
        };
        let mut lined_in = Vec::with_capacity(free.len());
        let mut free_before = 0;
        for &free in &free {
            let before = share(free_before);
            free_before += u64::from(free);
            #[expect(clippy::cast_possible_truncation, reason = "at most the unit's free slots")]
            lined_in.push((share(free_before) - before) as u32);
        }
        let mut next_stem = 0;
        let mut index = 0;
        let mut units = Vec::with_capacity(free.len());
        for (free, lined) in free.iter().zip(lined_in) {
            let mut stems = Vec::with_capacity(lined as usize);
            for _ in 0..lined {
                let stem = if self.stems == self.lined {
                    true
                } else if next_stem < self.stems
                    && index == (next_stem + 1) * self.lined / (self.stems + 1)
                {
                    next_stem += 1;
                    true
                } else {
                    false
                };
                stems.push(stem);
                index += 1;
            }
            units.push(Unit { dark: free - lined, stems });
        }
        units
    }

    /// The slots of one pitch, from the selector: what the shade draws in
    /// every band of its texture.
    #[must_use]
    pub fn pattern(self) -> Vec<Slot> {
        let mut slots = Vec::with_capacity(self.size.pitch().0 as usize);
        for unit in self.units() {
            slots.extend([Slot::Stem, Slot::Stem]);
            slots.extend((0..unit.dark).map(|_| Slot::Dark));
            slots.extend(
                unit.stems.iter().map(|&stem| if stem { Slot::LinedStem } else { Slot::Lined }),
            );
            slots.push(Slot::Bar);
        }
        slots
    }

    /// The density of the texture: in a band of one pitch, two rows of
    /// `4P` pixels, `8·marks + 4·lined + stems` are lit.
    #[must_use]
    pub const fn texture(self) -> Density {
        Density {
            lit: 8 * self.marks as u64 + 4 * self.lined as u64 + self.stems as u64,
            area: 8 * self.size.pitch().0 as u64,
        }
    }
}

impl fmt::Display for Shade {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for slot in self.pattern() {
            write!(formatter, "{}", slot.letter())?;
        }
        Ok(())
    }
}

/// The `index`-th of `count` positions spread evenly over `total`, the first
/// at zero: `⌊index · total / count + ½⌋`.
const fn spread(index: u32, count: u32, total: u32) -> u32 {
    let numerator = 2 * index as u64 * total as u64 + count as u64;
    #[expect(clippy::cast_possible_truncation, reason = "at most `total`")]
    let position = (numerator / (2 * count as u64)) as u32;
    position
}

impl PixelSize {
    /// The shades whose textures are even, from [`Shade::empty`] to
    /// [`Shade::full`], by the density of their texture: marks over dark
    /// slots, from one to as many as the pitch holds; then marks with a
    /// quarter, a half and three quarters of the slots between them lined,
    /// where the units are short enough for that to stay even; then fewer
    /// marks with every slot between them lined; then one mark and stems
    /// spread over the lined slots.
    #[must_use]
    pub fn ladder(self) -> Vec<Shade> {
        let pitch = self.pitch().0;
        let most = pitch / 3;
        let shade = |marks, lined, stems| Shade { size: self, marks, lined, stems };
        let mut shades = Vec::new();
        for marks in 1..=most {
            shades.push(shade(marks, 0, 0));
            let free = pitch - 3 * marks;
            if marks < most {
                shades.push(shade(marks, free, 0));
            }
            if pitch.div_ceil(marks) <= 8 {
                for quarter in 1..=3 {
                    let lined = (free * quarter + 2) / 4;
                    if lined > 0 && lined < free {
                        shades.push(shade(marks, lined, 0));
                    }
                }
            }
        }
        let free = pitch - 3;
        shades.extend((1..=free).map(|stems| shade(1, free, stems)));
        shades.sort_by_key(|shade| (shade.texture().lit, shade.marks));
        shades.dedup_by_key(|shade| shade.pattern());
        shades
    }
}
