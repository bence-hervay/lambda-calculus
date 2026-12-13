//! The formats a pass runs in.

/// A format the pass runs in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    Binary64,
    Binary32,
}

impl Format {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "binary64" => Ok(Self::Binary64),
            "binary32" => Ok(Self::Binary32),
            _ => Err(format!("`{name}` is no format; the formats are binary64 and binary32")),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Binary64 => "binary64",
            Self::Binary32 => "binary32",
        }
    }
}
