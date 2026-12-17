//! The lines of a diagram, worked out from the term before anything is
//! painted.
//!
//! Positions are counted in *bands* downwards and in pixel columns to the
//! right. A band is one row of the character grid: an upper and a lower row
//! of pixels. A horizontal line lies on the lower row of its band; a
//! vertical line passes through both rows of every band it reaches.

use std::ops::{Range, RangeInclusive};

use lambda_term::TermTree;

use crate::diagram::Style;

/// Every line of one picture, and the size of the picture.
pub(super) struct Geometry {
    /// How many bands the picture has, from band 0 at the top.
    pub(super) bands: usize,
    /// How many pixel columns the picture has.
    pub(super) columns: usize,
    /// The lines of the abstractions and the links of the applications.
    pub(super) horizontal_lines: Vec<HorizontalLine>,
    /// The line of every variable occurrence, lengthened as far as the
    /// links it takes part in.
    pub(super) vertical_lines: Vec<VerticalLine>,
}

/// A horizontal line, on the lower row of `band`.
pub(super) struct HorizontalLine {
    pub(super) band: usize,
    pub(super) columns: RangeInclusive<usize>,
}

/// A vertical line in `column`, through the bands of `bands`. The range is
/// empty for a variable of the alternative style that stops on the line it
/// starts under and is linked to nothing.
pub(super) struct VerticalLine {
    pub(super) column: usize,
    pub(super) bands: RangeInclusive<usize>,
}

impl Geometry {
    /// The lines of the diagram of `tree` in `style`.
    pub(super) fn of(tree: &TermTree, style: Style) -> Self {
        // An open term is placed under the abstractions that would close it,
        // as if their lines were in the bands above; those lines are never
        // placed, so they are not drawn.
        let first_band = tree.free_depth().get() as usize;
        let mut placer = Placer { style, stems: Vec::new(), horizontal_lines: Vec::new() };
        let whole = placer.place(tree, first_band);
        let last_band = match style {
            // The picture ends in the stem of the whole term, which reaches
            // the term's last band.
            Style::Standard => first_band + whole.height,
            // Nothing hangs below the lowest link or line, one band higher.
            // The sum is at least 1: a term of height 0 is a bare variable,
            // which is open, so `first_band` is at least 1.
            Style::Alternative => first_band + whole.height - 1,
        };
        let vertical_lines = (placer.stems.iter().enumerate())
            .map(|(occurrence, stem)| VerticalLine {
                column: Occurrence(occurrence).stem_column(),
                bands: stem.top..=stem.bottom,
            })
            .collect();
        Self {
            bands: last_band + 1,
            // The columns of every occurrence, up to the last of the last.
            columns: whole.columns().end() + 1,
            horizontal_lines: placer.horizontal_lines,
            vertical_lines,
        }
    }
}

/// A variable occurrence, counted from the left from 0.
///
/// Occurrence `i` owns the three columns from `4i`, and the column after
/// them is blank: it separates it from the next occurrence.
#[derive(Clone, Copy)]
struct Occurrence(usize);

impl Occurrence {
    /// The first of the three columns of the occurrence.
    const fn first_column(self) -> usize {
        4 * self.0
    }

    /// The middle column, where the occurrence draws its vertical line.
    const fn stem_column(self) -> usize {
        4 * self.0 + 1
    }

    /// The last of the three columns of the occurrence.
    const fn last_column(self) -> usize {
        4 * self.0 + 2
    }
}

/// How far the vertical line of one occurrence reaches so far: from the
/// upper row of band `top` to the lower row of band `bottom`. When `bottom`
/// is the band above `top`, the line is empty.
struct Stem {
    top: usize,
    bottom: usize,
}

/// What the application around a placed subterm needs to know of it.
struct Placed {
    /// The occurrences of the subterm, which give its columns.
    occurrences: Range<usize>,
    /// How many bands below its first one the subterm reaches: 0 for a
    /// variable, one more than the body for an abstraction, one more than
    /// the taller part for an application.
    height: usize,
    /// The stem the subterm offers to a link on its left, which ends in it
    /// when the subterm is an argument.
    toward_the_left: Occurrence,
    /// The stem the subterm offers to a link on its right, which starts from
    /// it when the subterm is a function.
    toward_the_right: Occurrence,
}

impl Placed {
    /// The columns of the subterm, from the first column of its first
    /// occurrence to the last column of its last.
    fn columns(&self) -> RangeInclusive<usize> {
        let first = Occurrence(self.occurrences.start);
        let last = Occurrence(self.occurrences.end - 1);
        first.first_column()..=last.last_column()
    }
}

/// Works out the lines of one term, subterm by subterm, from the left.
struct Placer {
    style: Style,
    /// The stem of every occurrence placed so far, from the left.
    stems: Vec<Stem>,
    horizontal_lines: Vec<HorizontalLine>,
}

impl Placer {
    /// Places `tree` under `band` binders: it starts in band `band`, and its
    /// occurrences follow those placed before it.
    fn place(&mut self, tree: &TermTree, band: usize) -> Placed {
        match tree {
            TermTree::Var(index) => self.place_variable(index.get() as usize, band),
            TermTree::Abs(body) => self.place_abstraction(body, band),
            TermTree::App(function, argument) => self.place_application(function, argument, band),
        }
    }

    fn place_variable(&mut self, index: usize, band: usize) -> Placed {
        // The binder of the variable is `index` binders further out than the
        // innermost one around it, whose line is in the band above. The stem
        // starts in the band just below the binder's line.
        let top = band - index;
        let bottom = match self.style {
            // Down to the band the variable occurs in.
            Style::Standard => band,
            // Down to the line of the innermost abstraction around it: no
            // line at all when that abstraction is its binder.
            Style::Alternative => band - 1,
        };
        let occurrence = Occurrence(self.stems.len());
        self.stems.push(Stem { top, bottom });
        Placed {
            occurrences: occurrence.0..occurrence.0 + 1,
            height: 0,
            toward_the_left: occurrence,
            toward_the_right: occurrence,
        }
    }

    fn place_abstraction(&mut self, body: &TermTree, band: usize) -> Placed {
        // The body is under one more binder, so it starts a band lower; the
        // abstraction's line spans exactly the body's columns.
        let body = self.place(body, band + 1);
        self.horizontal_lines.push(HorizontalLine { band, columns: body.columns() });
        Placed { height: body.height + 1, ..body }
    }

    fn place_application(
        &mut self,
        function: &TermTree,
        argument: &TermTree,
        band: usize,
    ) -> Placed {
        // Both parts start in the band of the application, the argument to
        // the right of the function.
        let function = self.place(function, band);
        let argument = self.place(argument, band);
        let height = 1 + function.height.max(argument.height);
        // The link lies in the lowest band that either part reaches.
        let link_band = band + height - 1;
        let start = function.toward_the_right;
        let end = argument.toward_the_left;
        self.horizontal_lines.push(HorizontalLine {
            band: link_band,
            columns: start.stem_column()..=end.stem_column(),
        });
        let occurrences = function.occurrences.start..argument.occurrences.end;
        match self.style {
            Style::Standard => {
                // Both stems are those of the leftmost occurrences. The
                // argument's reaches down to the link; the function's goes on
                // through it to the band below and becomes the stem of the
                // whole application, offered to links on either side.
                self.lengthen(end, link_band);
                self.lengthen(start, link_band + 1);
                Placed { occurrences, height, toward_the_left: start, toward_the_right: start }
            }
            Style::Alternative => {
                // Both stems reach exactly down to the link, and nothing
                // hangs below it. A link to the left of the application
                // continues from the stem its own link starts from, a link to
                // the right from the stem its own link ends in.
                self.lengthen(start, link_band);
                self.lengthen(end, link_band);
                Placed { occurrences, height, toward_the_left: start, toward_the_right: end }
            }
        }
    }

    /// Lengthens the stem of `occurrence` down to the lower row of `band`,
    /// if it does not reach so far already.
    fn lengthen(&mut self, occurrence: Occurrence, band: usize) {
        let stem = &mut self.stems[occurrence.0];
        stem.bottom = stem.bottom.max(band);
    }
}
