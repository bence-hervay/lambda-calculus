//! Going through the cases of a suite.

use std::io::BufReader;
use std::vec;

use flate2::bufread::GzDecoder;

use super::error::{SuiteError, SuiteErrorKind};
use super::{Content, Suite};
use crate::case::Case;
use crate::external::pairs::BlcPairs;
use crate::text;

/// The cases of a [`Suite`], in the order of its file: what
/// [`Suite::cases`] returns.
#[derive(Debug)]
pub struct Cases {
    suite: Suite,
    state: State,
}

/// How far the cases have got.
#[derive(Debug)]
enum State {
    /// A hand-written suite, read whole.
    Read(vec::IntoIter<Case>),
    /// A hand-written suite that does not read, until its error is taken.
    Unreadable(Option<text::ReadError>),
    /// An external suite, read line by line as it is decompressed. The
    /// decompressor keeps its state in place, some kilobytes of it.
    Pairs(Box<BlcPairs<BufReader<GzDecoder<&'static [u8]>>>>),
}

impl Cases {
    pub(super) fn of(suite: Suite) -> Self {
        let state = match suite.content {
            Content::Written(source) => match text::read(source, suite.name) {
                Ok(cases) => State::Read(cases.into_iter()),
                Err(error) => State::Unreadable(Some(error)),
            },
            Content::Pairs(compressed) => {
                State::Pairs(Box::new(BlcPairs::from_gzip(suite.name, compressed)))
            }
        };
        Self { suite, state }
    }

    /// The suite the cases are of.
    #[must_use]
    pub const fn suite(&self) -> &Suite {
        &self.suite
    }
}

impl Iterator for Cases {
    type Item = Result<Case, SuiteError>;

    fn next(&mut self) -> Option<Self::Item> {
        let failed = |kind| SuiteError { suite: self.suite, kind };
        match &mut self.state {
            State::Read(cases) => cases.next().map(Ok),
            State::Unreadable(error) => {
                error.take().map(|error| Err(failed(SuiteErrorKind::Read(error))))
            }
            State::Pairs(pairs) => {
                pairs.next().map(|case| case.map_err(|error| failed(SuiteErrorKind::Pairs(error))))
            }
        }
    }
}
