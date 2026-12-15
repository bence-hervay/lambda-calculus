//! Fonts: a glyph for every character a font draws, and the term that
//! finds the glyph of a character from its bytes.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::num::NonZeroU32;
use std::ops::RangeInclusive;
use std::rc::Rc;

use lambda_term::{NodeLimit, TermStore};

use super::build::{Scope, Terms};
use super::glyph::{GlyphBitmap, GlyphSize, Writes, program};
use super::hex::{HexGlyph, read_hex};
use crate::components::text::token::TooManyNodes;
use crate::encoding::build::{Count, Nodes};
use crate::reference::Specified;
use crate::typed::{Signature, TermType, Typed};

/// The glyphs of a font, all of one size, and the glyph drawn for a
/// character the font has none for.
///
/// The replacement is the font's own glyph of U+FFFD, the replacement
/// character, if it has one, and the outline of a cell if not; it stays
/// when the font is cut down to fewer glyphs.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GlyphSet {
    size: GlyphSize,
    glyphs: BTreeMap<char, GlyphBitmap>,
    replacement: GlyphBitmap,
    left_out: usize,
}

/// Glyphs that make no font.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum FontError {
    /// No glyph at all, so no size.
    NoGlyphs,
    /// A glyph of another size than the font's.
    WrongSize {
        /// The character.
        character: char,
        /// The size of its glyph.
        found: GlyphSize,
        /// The size of the font.
        expected: GlyphSize,
    },
}

impl fmt::Display for FontError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoGlyphs => write!(formatter, "a font has at least one glyph"),
            Self::WrongSize { character, found, expected } => write!(
                formatter,
                "the glyph of U+{:04X} is {found}, the font {expected}",
                u32::from(*character)
            ),
        }
    }
}

impl std::error::Error for FontError {}

/// The character U+FFFD, drawn where a font has no glyph or the bytes are
/// no UTF-8.
pub const REPLACEMENT_CHARACTER: char = '\u{FFFD}';

impl GlyphSet {
    /// The font of `glyphs`, all of `size`.
    ///
    /// # Errors
    ///
    /// Fails if a glyph is of another size.
    pub fn new(
        size: GlyphSize,
        glyphs: impl IntoIterator<Item = (char, GlyphBitmap)>,
    ) -> Result<Self, FontError> {
        let mut map = BTreeMap::new();
        for (character, glyph) in glyphs {
            if glyph.size() != size {
                return Err(FontError::WrongSize {
                    character,
                    found: glyph.size(),
                    expected: size,
                });
            }
            map.insert(character, glyph);
        }
        let replacement =
            map.get(&REPLACEMENT_CHARACTER).cloned().unwrap_or_else(|| GlyphBitmap::outline(size));
        Ok(Self { size, glyphs: map, replacement, left_out: 0 })
    }

    /// unscii-8, the font text is drawn in by default: the 8 × 8 font of
    /// unscii 2.1 by viznut, in the Public Domain, its 3,190 glyphs of 8 ×
    /// 8 (the one of U+0000 is 16 wide and left out), read from
    /// [`lambda_corpus::external::fonts::UNSCII_8`]. It has no glyph of
    /// U+FFFD, so the outline of a cell stands for a character it lacks.
    ///
    /// # Panics
    ///
    /// Never: the file is checked by the tests of both crates.
    #[must_use]
    pub fn unscii_8() -> Self {
        let height = NonZeroU32::new(8).expect("eight");
        let glyphs = read_hex(lambda_corpus::external::fonts::UNSCII_8, height)
            .expect("unscii-8 is a .hex file of glyphs eight high");
        Self::from_hex(&glyphs).expect("unscii-8 has glyphs")
    }

    /// The font of the glyphs of a `.hex` file, as
    /// [`read_hex`](super::read_hex) reads them: its cells are as wide as
    /// its narrowest glyphs, and the wider ones, the double-width glyphs of
    /// a terminal font, are left out ([`left_out`](Self::left_out)).
    ///
    /// # Errors
    ///
    /// Fails if there is no glyph.
    pub fn from_hex(glyphs: &[HexGlyph]) -> Result<Self, FontError> {
        let size = glyphs
            .iter()
            .map(|glyph| glyph.bitmap.size())
            .min_by_key(|size| size.width())
            .ok_or(FontError::NoGlyphs)?;
        let kept = glyphs.iter().filter(|glyph| glyph.bitmap.size() == size);
        let mut font = Self::new(size, kept.map(|glyph| (glyph.character, glyph.bitmap.clone())))?;
        font.left_out = glyphs.len() - font.glyphs.len();
        Ok(font)
    }

    /// The font with only the glyphs of the characters `keep` keeps, and
    /// the same replacement.
    #[must_use]
    pub fn only(&self, keep: impl Fn(char) -> bool) -> Self {
        let glyphs: BTreeMap<char, GlyphBitmap> = self
            .glyphs
            .iter()
            .filter(|&(&character, _)| keep(character))
            .map(|(&character, glyph)| (character, glyph.clone()))
            .collect();
        let left_out = self.left_out + self.glyphs.len() - glyphs.len();
        Self { size: self.size, glyphs, replacement: self.replacement.clone(), left_out }
    }

    /// The font with only the glyphs of the characters of `text`.
    #[must_use]
    pub fn for_text(&self, text: &str) -> Self {
        let characters: HashSet<char> = text.chars().collect();
        self.only(|character| characters.contains(&character))
    }

    /// The font with only the glyphs of the characters in `range`.
    #[must_use]
    pub fn in_range(&self, range: RangeInclusive<char>) -> Self {
        self.only(|character| range.contains(&character))
    }

    /// The size of every glyph, and of a cell.
    #[must_use]
    pub const fn size(&self) -> GlyphSize {
        self.size
    }

    /// The glyph of `character`, if the font has one.
    #[must_use]
    pub fn glyph(&self, character: char) -> Option<&GlyphBitmap> {
        self.glyphs.get(&character)
    }

    /// The glyph drawn for `character`: its own, or the replacement.
    #[must_use]
    pub fn drawn(&self, character: char) -> &GlyphBitmap {
        self.glyphs.get(&character).unwrap_or(&self.replacement)
    }

    /// The glyph drawn where there is none.
    #[must_use]
    pub const fn replacement(&self) -> &GlyphBitmap {
        &self.replacement
    }

    /// The characters with a glyph, in order.
    pub fn characters(&self) -> impl Iterator<Item = char> + '_ {
        self.glyphs.keys().copied()
    }

    /// The number of glyphs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.glyphs.len()
    }

    /// Whether the font has no glyph, and draws only its replacement.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.glyphs.is_empty()
    }

    /// The glyphs that were read but left out: wider than the cells, or
    /// cut away with [`only`](Self::only).
    #[must_use]
    pub const fn left_out(&self) -> usize {
        self.left_out
    }

    /// The glyphs drawn for `bytes`, a character after another: every part
    /// that is no UTF-8 drawn as one replacement, as
    /// [`String::from_utf8_lossy`] replaces it, and every character the
    /// font has no glyph for too. The meaning of `display_text_glyphs`.
    #[must_use]
    pub fn glyphs_of(&self, bytes: &[u8]) -> Vec<GlyphBitmap> {
        String::from_utf8_lossy(bytes)
            .chars()
            .map(|character| self.drawn(character).clone())
            .collect()
    }

    /// An upper bound on the nodes that [`font_term`] adds to a store,
    /// counted without making any.
    #[must_use]
    pub fn term_nodes(&self) -> usize {
        let mut count = Count(0);
        build(self, &mut count);
        count.0
    }
}

impl fmt::Display for GlyphSet {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} glyphs of {}", self.glyphs.len(), self.size)
    }
}

/// A font as a term, `λs. s LOOKUP REPLACEMENT FULL`.
///
/// `LOOKUP byte rest k p` reads a character from a list of bytes whose
/// first is `byte` and the others `rest`, and hands `k` its glyph and the
/// bytes after it; if the bytes end inside a character, it gives `p`. A
/// part that is no UTF-8 is read as the [replacement](GlyphSet::replacement),
/// as [`String::from_utf8_lossy`] reads it: a byte that starts no character
/// on its own, and a start that the next byte does not go on, which is then
/// read again from that byte.
///
/// `LOOKUP` is a trie on the bits of the bytes, one level a byte, made for
/// every byte at the first and for the bytes a character can go on with
/// after; a level is made for a start only if the font has a glyph that
/// starts so, and every other start shares one level of each kind that
/// reads its bytes to the replacement. So the term grows with the glyphs and
/// their starts, not with the characters there are. `REPLACEMENT` is the
/// replacement's glyph and `FULL` a glyph with every pixel lit, which
/// clears a cell when stamped with an empty pixel. Every glyph is held as a
/// program whose normal form is its [`Glyph`](super::Glyph), smaller than
/// that normal form: the programs share how their writes follow each
/// other. The native value is the [`GlyphSet`], shared; the term is finite
/// but not decoded.
pub struct Font(());

impl TermType for Font {
    type Value = Rc<GlyphSet>;

    fn signature() -> Signature {
        Signature::named("Font")
    }
}

/// The term of `glyphs`, as [`Font`] describes, with the glyphs as its
/// meaning.
///
/// # Errors
///
/// Fails with [`TooManyNodes`], having made nothing, if the upper bound on
/// the nodes the term adds ([`GlyphSet::term_nodes`]) is more than `limit`.
pub fn font_term(
    glyphs: &Rc<GlyphSet>,
    store: &mut TermStore,
    limit: NodeLimit,
) -> Result<Specified<Font>, TooManyNodes> {
    let nodes = glyphs.term_nodes();
    if !limit.allows(nodes as u64) {
        return Err(TooManyNodes { nodes, limit });
    }
    let term = build(glyphs, store);
    Ok(Specified::new(Typed::assume(term), Rc::clone(glyphs)))
}

/// A glyph of the font's table.
type GlyphId = usize;
/// A piece of the font's table.
type PieceId = usize;

/// What a level of the lookup does with a byte.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Action {
    /// The character ends: its glyph, and the bytes after it.
    Leaf(GlyphId),
    /// The character goes on at the next level.
    Next(PieceId),
    /// The byte does not go on with the character: the replacement, and
    /// the bytes from this one.
    Mismatch,
}

/// A piece of the lookup, each made once.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Piece {
    /// `λbyte rest k p. …`.
    Action(Action),
    /// `λn. n VALUE ZERO ONE`: a node of a trie on the bits of a byte, the
    /// lowest first, `VALUE` the action of the byte that ends here.
    Node { value: PieceId, zero: PieceId, one: PieceId },
    /// `λr. VALUE`: past the eighth bit.
    Constant(PieceId),
}

/// The bytes a level of the lookup reads.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Level {
    /// The first byte of a character.
    First,
    /// A byte that goes on with a character: one in `allowed`, after which
    /// `remaining` more are needed, the bytes before it `start` if the font
    /// has a glyph that starts with them.
    Continuation { allowed: RangeInclusive<u8>, remaining: u8, start: Option<Vec<u8>> },
}

/// The pieces of a font's lookup, made once each.
struct Table<'a> {
    font: &'a GlyphSet,
    starts: HashSet<Vec<u8>>,
    glyphs: Vec<&'a GlyphBitmap>,
    glyph_ids: HashMap<&'a GlyphBitmap, GlyphId>,
    pieces: Vec<Piece>,
    piece_ids: HashMap<Piece, PieceId>,
    levels: HashMap<Level, PieceId>,
}

/// The bytes that can go on after a first byte, and how many more after,
/// or `None` for a byte that starts no character of more than one byte.
fn continuation(first: u8) -> Option<(RangeInclusive<u8>, u8)> {
    match first {
        0xC2..=0xDF => Some((0x80..=0xBF, 0)),
        0xE0 => Some((0xA0..=0xBF, 1)),
        0xE1..=0xEC | 0xEE..=0xEF => Some((0x80..=0xBF, 1)),
        0xED => Some((0x80..=0x9F, 1)),
        0xF0 => Some((0x90..=0xBF, 2)),
        0xF1..=0xF3 => Some((0x80..=0xBF, 2)),
        0xF4 => Some((0x80..=0x8F, 2)),
        _ => None,
    }
}

impl<'a> Table<'a> {
    fn new(font: &'a GlyphSet) -> Self {
        let mut starts = HashSet::new();
        for character in font.glyphs.keys() {
            let mut bytes = [0; 4];
            let encoded = character.encode_utf8(&mut bytes).as_bytes();
            for length in 1..encoded.len() {
                starts.insert(encoded[..length].to_vec());
            }
        }
        let mut table = Self {
            font,
            starts,
            glyphs: Vec::new(),
            glyph_ids: HashMap::new(),
            pieces: Vec::new(),
            piece_ids: HashMap::new(),
            levels: HashMap::new(),
        };
        table.glyph(&font.replacement);
        table
    }

    fn glyph(&mut self, glyph: &'a GlyphBitmap) -> GlyphId {
        if let Some(&id) = self.glyph_ids.get(glyph) {
            return id;
        }
        self.glyphs.push(glyph);
        self.glyph_ids.insert(glyph, self.glyphs.len() - 1);
        self.glyphs.len() - 1
    }

    fn piece(&mut self, piece: Piece) -> PieceId {
        if let Some(&id) = self.piece_ids.get(&piece) {
            return id;
        }
        self.pieces.push(piece);
        self.piece_ids.insert(piece, self.pieces.len() - 1);
        self.pieces.len() - 1
    }

    /// The glyph of the character `bytes` encode, or the replacement.
    fn character(&mut self, bytes: &[u8]) -> Action {
        let font = self.font;
        let glyph = std::str::from_utf8(bytes)
            .ok()
            .and_then(|text| text.chars().next())
            .and_then(|character| font.glyphs.get(&character))
            .unwrap_or(&font.replacement);
        Action::Leaf(self.glyph(glyph))
    }

    /// The replacement, where a character ends.
    fn replaced(&mut self) -> Action {
        let font = self.font;
        Action::Leaf(self.glyph(&font.replacement))
    }

    /// The level for the bytes after `start`, which a first byte or a
    /// continuation began, with `allowed` and `remaining` as [`Level`]
    /// says.
    fn next(
        &mut self,
        allowed: RangeInclusive<u8>,
        remaining: u8,
        start: Option<Vec<u8>>,
    ) -> Action {
        let start = start.filter(|start| self.starts.contains(start));
        Action::Next(self.level(Level::Continuation { allowed, remaining, start }))
    }

    fn action(&mut self, level: &Level, byte: u8) -> Action {
        match level {
            Level::First => match continuation(byte) {
                _ if byte < 0x80 => self.character(&[byte]),
                Some((allowed, remaining)) => self.next(allowed, remaining, Some(vec![byte])),
                None => self.replaced(),
            },
            Level::Continuation { allowed, .. } if !allowed.contains(&byte) => Action::Mismatch,
            Level::Continuation { remaining, start, .. } => {
                let bytes = start.as_ref().map(|start| [start.as_slice(), &[byte]].concat());
                if *remaining == 0 {
                    match bytes {
                        Some(bytes) => self.character(&bytes),
                        None => self.replaced(),
                    }
                } else {
                    self.next(0x80..=0xBF, remaining - 1, bytes)
                }
            }
        }
    }

    /// The root of the trie of a level: the node of every bit, from the
    /// eighth up to the first, made once each.
    fn level(&mut self, level: Level) -> PieceId {
        if let Some(&id) = self.levels.get(&level) {
            return id;
        }
        let actions: Vec<PieceId> = (0..=u8::MAX)
            .map(|byte| {
                let action = self.action(&level, byte);
                self.piece(Piece::Action(action))
            })
            .collect();
        let mut below: Vec<PieceId> = actions
            .iter()
            .map(|&value| {
                let past = self.piece(Piece::Constant(value));
                self.piece(Piece::Node { value, zero: past, one: past })
            })
            .collect();
        for depth in (0..8).rev() {
            let width = 1 << depth;
            below = (0..width)
                .map(|prefix| {
                    let value = actions[prefix];
                    let (zero, one) = (below[prefix], below[prefix | width]);
                    self.piece(Piece::Node { value, zero, one })
                })
                .collect();
        }
        let root = below[0];
        self.levels.insert(level, root);
        root
    }
}

/// The term of a font, made with `nodes`: the table first, then its pieces
/// in the order they were made, each after the ones it holds.
fn build<N: Nodes>(font: &GlyphSet, nodes: &mut N) -> N::Node {
    let mut writes = None;
    build_with(font, nodes, |terms, glyph| {
        let writes = writes.get_or_insert_with(|| Writes::new(terms));
        program(terms, writes, glyph)
    })
}

/// The term of a font, as [`Font`] describes, with every glyph's program
/// made by `program`: the lookup is the same for every display a font is
/// written on, and the program says how a glyph is stamped into one. The
/// replacement's program is made first, the full glyph's last.
pub(crate) fn build_with<N: Nodes>(
    font: &GlyphSet,
    nodes: &mut N,
    mut program: impl FnMut(&mut Terms<'_, N>, &GlyphBitmap) -> N::Node,
) -> N::Node {
    let mut table = Table::new(font);
    let first = table.level(Level::First);
    let full = GlyphBitmap::full(font.size);
    let mut terms = Terms::new(nodes);
    let glyphs: Vec<N::Node> =
        table.glyphs.iter().map(|glyph| program(&mut terms, glyph)).collect();
    let replacement = glyphs[0];
    let mut made: Vec<N::Node> = Vec::with_capacity(table.pieces.len());
    let outer = Scope::new(4);
    let (byte, rest, k, p) = (0, 1, 2, 3);
    for piece in &table.pieces {
        let term = match *piece {
            Piece::Action(Action::Leaf(glyph)) => {
                // λbyte rest k p. k GLYPH rest
                let function = terms.var(&outer, k);
                let rest = terms.var(&outer, rest);
                let body = terms.apply(function, &[glyphs[glyph], rest]);
                terms.lambdas(4, body)
            }
            Piece::Action(Action::Next(level)) => {
                // λbyte rest k p. rest p (λb r. LEVEL b b r k p)
                let inner = outer.under(2);
                let (b, r) = (4, 5);
                let arguments = [
                    terms.var(&inner, b),
                    terms.var(&inner, b),
                    terms.var(&inner, r),
                    terms.var(&inner, k),
                    terms.var(&inner, p),
                ];
                let deeper = terms.apply(made[level], &arguments);
                let deeper = terms.lambdas(2, deeper);
                let list = terms.var(&outer, rest);
                let ended = terms.var(&outer, p);
                let body = terms.apply(list, &[ended, deeper]);
                terms.lambdas(4, body)
            }
            Piece::Action(Action::Mismatch) => {
                // λbyte rest k p. k REPLACEMENT (λn c. c byte rest)
                let inner = outer.under(2);
                let pair = [terms.var(&inner, byte), terms.var(&inner, rest)];
                let cons = terms.var(&inner, inner.last());
                let cons = terms.apply(cons, &pair);
                let list = terms.lambdas(2, cons);
                let function = terms.var(&outer, k);
                let body = terms.apply(function, &[replacement, list]);
                terms.lambdas(4, body)
            }
            Piece::Node { value, zero, one } => {
                let scope = Scope::new(1);
                let n = terms.var(&scope, 0);
                let body = terms.apply(n, &[made[value], made[zero], made[one]]);
                terms.lambdas(1, body)
            }
            Piece::Constant(value) => terms.lambdas(1, made[value]),
        };
        made.push(term);
    }
    // LOOKUP = λbyte rest k p. FIRST byte byte rest k p
    let arguments = [
        terms.var(&outer, byte),
        terms.var(&outer, byte),
        terms.var(&outer, rest),
        terms.var(&outer, k),
        terms.var(&outer, p),
    ];
    let body = terms.apply(made[first], &arguments);
    let lookup = terms.lambdas(4, body);
    let full = program(&mut terms, &full);
    let scope = Scope::new(1);
    let selector = terms.var(&scope, 0);
    let body = terms.apply(selector, &[lookup, replacement, full]);
    terms.lambdas(1, body)
}
