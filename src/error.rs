use std::fmt;
use std::io;

/// Result type used across the crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Everything that can go wrong while reading or writing FLAC.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The underlying reader or writer failed.
    Io(io::Error),
    /// The input holds no FLAC stream.
    NotFlac,
    /// The input ended in the middle of the stream.
    UnexpectedEnd,
    /// The stream is damaged or breaks the format. The text says how.
    Invalid(&'static str),
    /// The caller passed something that FLAC cannot express.
    Unsupported(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::NotFlac => f.write_str("not a FLAC stream"),
            Error::UnexpectedEnd => f.write_str("the FLAC stream ends too early"),
            Error::Invalid(what) => write!(f, "invalid FLAC data: {what}"),
            Error::Unsupported(what) => write!(f, "unsupported: {what}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}
