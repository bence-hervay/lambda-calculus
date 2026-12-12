//! A file of logits: the scores a forward pass gave at every position, as
//! a reference implementation dumps them to be compared with.
//!
//! The four bytes `LGTS`, a little-endian `u32` vocabulary and a `u32`
//! count, then `count` records of an `i32` token (the token fed at the
//! position), an `i32` position and `vocabulary` little-endian `f32`
//! scores.

use std::fmt;
use std::io::{self, Write};

use crate::model::{Position, TokenId};

/// The mark a file of logits starts with.
pub const LOGITS_MARK: [u8; 4] = *b"LGTS";

/// The scores at one position.
#[derive(Clone, PartialEq, Debug)]
pub struct LogitsRecord {
    /// The token fed at the position.
    pub token: TokenId,
    /// The position.
    pub position: Position,
    /// The score of every token for the position after it.
    pub logits: Vec<f32>,
}

/// Records of one vocabulary.
#[derive(Clone, PartialEq, Debug)]
pub struct LogitsFile {
    /// The tokens every record scores.
    pub vocabulary: usize,
    /// The records in the order of the file.
    pub records: Vec<LogitsRecord>,
}

/// A file that is not a file of logits.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LogitsFileError {
    /// Shorter than the twelve bytes of the header.
    ShortHeader {
        /// The bytes the file has.
        length: u64,
    },
    /// The first four bytes are not [`LOGITS_MARK`].
    WrongMark {
        /// What they are.
        found: [u8; 4],
    },
    /// The file is not as long as its header asks.
    WrongLength {
        /// The bytes the header asks for, saturated.
        expected: u64,
        /// The bytes it has.
        found: u64,
    },
    /// A record's token or position is negative.
    Negative {
        /// The record, counted from zero.
        record: u64,
        /// Its offset in bytes.
        offset: u64,
        /// The value.
        value: i32,
    },
    /// A score is not finite.
    NotFinite {
        /// The record, counted from zero.
        record: u64,
        /// The token it scores.
        token: u64,
        /// Its offset in bytes.
        offset: u64,
    },
}

impl fmt::Display for LogitsFileError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::ShortHeader { length } => write!(
                formatter,
                "a file of logits starts with a header of 12 bytes, and the file has {length}"
            ),
            Self::WrongMark { found } => {
                write!(formatter, "a file of logits starts with LGTS, not {found:?}")
            }
            Self::WrongLength { expected, found } => write!(
                formatter,
                "the header asks for a file of {expected} bytes, and the file has {found}"
            ),
            Self::Negative { record, offset, value } => write!(
                formatter,
                "record {record} has the negative number {value} at byte {offset}"
            ),
            Self::NotFinite { record, token, offset } => write!(
                formatter,
                "record {record} scores token {token} with a number that is not finite, at byte \
                 {offset}"
            ),
        }
    }
}

impl std::error::Error for LogitsFileError {}

/// Reads a file of logits.
///
/// # Errors
///
/// Fails if the header is short or has the wrong mark, if the file is not
/// as long as the header asks, if a token or position is negative, or if
/// a score is not finite.
pub fn read_logits(bytes: &[u8]) -> Result<LogitsFile, LogitsFileError> {
    let length = bytes.len() as u64;
    let word = |offset: usize| -> [u8; 4] {
        bytes[offset..offset + 4].try_into().unwrap_or_else(|_| unreachable!("four bytes"))
    };
    if bytes.len() < 12 {
        return Err(LogitsFileError::ShortHeader { length });
    }
    if word(0) != LOGITS_MARK {
        return Err(LogitsFileError::WrongMark { found: word(0) });
    }
    let vocabulary = u64::from(u32::from_le_bytes(word(4)));
    let count = u64::from(u32::from_le_bytes(word(8)));
    let record_bytes = vocabulary.saturating_mul(4).saturating_add(8);
    let expected = record_bytes.saturating_mul(count).saturating_add(12);
    if expected != length {
        return Err(LogitsFileError::WrongLength { expected, found: length });
    }
    let mut records = Vec::with_capacity(count as usize);
    for record in 0..count {
        let start = 12 + (record * record_bytes) as usize;
        let natural = |offset: usize| {
            let value = i32::from_le_bytes(word(offset));
            u32::try_from(value).map_err(|_| LogitsFileError::Negative {
                record,
                offset: offset as u64,
                value,
            })
        };
        let token = TokenId::new(natural(start)?);
        let position = Position(natural(start + 4)?);
        let mut logits = Vec::with_capacity(vocabulary as usize);
        for scored in 0..vocabulary {
            let offset = start + 8 + 4 * scored as usize;
            let value = f32::from_le_bytes(word(offset));
            if !value.is_finite() {
                return Err(LogitsFileError::NotFinite {
                    record,
                    token: scored,
                    offset: offset as u64,
                });
            }
            logits.push(value);
        }
        records.push(LogitsRecord { token, position, logits });
    }
    Ok(LogitsFile { vocabulary: vocabulary as usize, records })
}

/// Writes `file` in the format [`read_logits`] reads.
///
/// # Errors
///
/// Fails if a record does not score the whole vocabulary, if a count does
/// not fit its field ([`io::ErrorKind::InvalidInput`]), or if writing
/// fails.
pub fn write_logits(file: &LogitsFile, writer: &mut impl Write) -> io::Result<()> {
    let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidInput, message.to_owned());
    let vocabulary =
        u32::try_from(file.vocabulary).map_err(|_| invalid("the vocabulary does not fit a u32"))?;
    let count =
        u32::try_from(file.records.len()).map_err(|_| invalid("the records do not fit a u32"))?;
    writer.write_all(&LOGITS_MARK)?;
    writer.write_all(&vocabulary.to_le_bytes())?;
    writer.write_all(&count.to_le_bytes())?;
    for record in &file.records {
        if record.logits.len() != file.vocabulary {
            return Err(invalid("a record does not score the whole vocabulary"));
        }
        let signed = |value: u32| {
            i32::try_from(value).map_err(|_| invalid("a token or position does not fit an i32"))
        };
        writer.write_all(&signed(record.token.get())?.to_le_bytes())?;
        writer.write_all(&signed(record.position.0)?.to_le_bytes())?;
        for logit in &record.logits {
            writer.write_all(&logit.to_le_bytes())?;
        }
    }
    Ok(())
}
