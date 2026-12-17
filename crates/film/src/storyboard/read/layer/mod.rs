//! Reading a layer: its directives, one after another, each by a reader
//! of its own, into its parts.

mod card;
mod display;
mod framing;
mod look;
mod parts;
mod source;
mod timing;

use lambda_syntax::Span;
use lambda_syntax::entries::Entry;

use self::parts::LayerParts;
use super::camera::read_at_over;
use super::{directives, error, unknown_directive};
use crate::storyboard::error::{StoryboardError, StoryboardErrorKind};
use crate::storyboard::model::{Layer, ShotIndex, Storyboard, Tempo};
use crate::storyboard::values::{Arguments, bare, name, seconds};
use crate::storyboard::words::Word;
use crate::time::{Easing, Seconds};

/// What every directive of a layer is read against.
struct Reading<'a> {
    /// The storyboard so far.
    storyboard: &'a Storyboard,
    /// The shot the layer is in.
    shot: usize,
    /// The film's tempo: every easing a layer does not name is its.
    tempo: Tempo,
}

impl Reading<'_> {
    /// `time`, written `word`, if it falls within the layer's shot.
    fn within(&self, word: &Word<'_>, time: Seconds) -> Result<Seconds, StoryboardError> {
        if time > self.storyboard.shots[self.shot].length {
            return Err(error(
                StoryboardErrorKind::OutOfRange {
                    what: "a time in a shot",
                    range: "within the shot's length",
                    found: word.text.to_string(),
                },
                word.span,
            ));
        }
        Ok(time)
    }

    /// The time `word` says, within the shot.
    fn time(&self, word: &Word<'_>) -> Result<Seconds, StoryboardError> {
        self.within(word, seconds(word)?)
    }

    /// `at TIME`: a time within the shot, and the word it is written in.
    fn at<'words, 'source>(
        &self,
        arguments: &mut Arguments<'words, 'source>,
    ) -> Result<(Seconds, &'words Word<'source>), StoryboardError> {
        arguments.expect_keyword("at")?;
        let word = arguments.word("a time")?;
        Ok((self.time(word)?, word))
    }

    /// `at TIME over TIME`: when something starts, within the shot, with
    /// where that is written, and how long it takes.
    fn at_over(
        &self,
        arguments: &mut Arguments<'_, '_>,
    ) -> Result<((Seconds, Span), Seconds), StoryboardError> {
        read_at_over(arguments, &|word: &Word<'_>, time| self.within(word, time))
    }

    /// The easing named next, or the film's.
    fn easing(&self, arguments: &mut Arguments<'_, '_>) -> Easing {
        arguments.optional_name().unwrap_or(self.tempo.easing)
    }
}

/// A reader of one directive of a layer: its line, the directive first,
/// and the arguments after it, read into the layer's parts.
type Reader = fn(
    &Reading<'_>,
    &[Word<'_>],
    &mut Arguments<'_, '_>,
    &mut LayerParts,
) -> Result<(), StoryboardError>;

/// Each directive of a layer, and its reader.
const READERS: &[(&str, Reader)] = &[
    ("source", source::source),
    ("engine", source::engine),
    ("steps", timing::steps),
    ("beat", timing::beat),
    ("pace", timing::pace),
    ("fade", timing::fade),
    ("appear", timing::appear),
    ("leave", timing::leave),
    ("tint", look::tint),
    ("border", look::border),
    ("ground", look::ground),
    ("region", look::region),
    ("tone", look::tone),
    ("style", look::style),
    ("mark", look::mark),
    ("whiten", look::whiten),
    ("caption", look::caption),
    ("camera", framing::camera),
    ("follow", framing::follow),
    ("settle", framing::settle),
    ("place", framing::place),
    ("move", framing::move_to),
    ("fly", framing::fly),
    ("title", card::title),
    ("example", card::example),
    ("say", card::say),
    ("result", card::result),
    ("replay", card::replay),
    ("average", display::average),
    ("stretch", display::stretch),
    ("contrast", display::contrast),
    ("turn", display::turn),
    ("new", display::new),
];

/// Fails at `span` if the directive `directive`, which a layer says once
/// at most, is `said` already.
fn once(said: bool, directive: &'static str, span: Span) -> Result<(), StoryboardError> {
    if said {
        return Err(error(StoryboardErrorKind::Repeated(directive), span));
    }
    Ok(())
}

/// The layer whose entry is `entry`, its head `shot/name` read from
/// `arguments`: its directives read in turn, each by its reader in
/// `READERS`, and its parts checked against one another.
pub(super) fn read_layer(
    entry: &Entry<'_>,
    arguments: &mut Arguments<'_, '_>,
    storyboard: &Storyboard,
) -> Result<Layer, StoryboardError> {
    let (full_name, shot) = read_head(arguments, storyboard)?;
    let reading = Reading { storyboard, shot, tempo: storyboard.film.tempo };
    let mut parts = LayerParts::new();
    for (line, end) in directives(entry)? {
        let directive = &line[0];
        let mut arguments = Arguments::new(&line[1..], end);
        let Some((_, reader)) = READERS.iter().find(|(name, _)| *name == &*directive.text) else {
            return Err(unknown_directive("layer", directive));
        };
        reader(&reading, &line, &mut arguments, &mut parts)?;
        arguments.finish()?;
    }
    parts.layer(full_name, ShotIndex(shot), entry.head().span(), reading.tempo.easing)
}

/// The head of a layer's entry, `shot/name`: its whole name, and the
/// shot it is in, which is there, in which no layer has its name yet.
fn read_head<'words>(
    arguments: &mut Arguments<'words, '_>,
    storyboard: &Storyboard,
) -> Result<(&'words str, usize), StoryboardError> {
    let word = arguments.word("the layer's shot and name, as shot/name")?;
    let full_name = bare(word, "shot/name")?;
    let (shot_name, layer_name) = full_name.split_once('/').ok_or_else(|| {
        error(
            StoryboardErrorKind::Expected { expected: "shot/name", found: full_name.to_owned() },
            word.span,
        )
    })?;
    name(&Word { text: shot_name.into(), span: word.span, quoted: false }, "the name of a shot")?;
    name(&Word { text: layer_name.into(), span: word.span, quoted: false }, "the name of a layer")?;
    let shot =
        storyboard.shots.iter().position(|shot| shot.name == shot_name).ok_or_else(|| {
            error(
                StoryboardErrorKind::Undefined { what: "shot", name: shot_name.to_owned() },
                word.span,
            )
        })?;
    if storyboard.layers.iter().any(|layer| layer.name == full_name) {
        return Err(error(
            StoryboardErrorKind::Duplicate { what: "layer", name: full_name.to_owned() },
            word.span,
        ));
    }
    arguments.finish()?;
    Ok((full_name, shot))
}
