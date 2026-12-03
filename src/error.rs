use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    InvalidInput(&'static str),
    CorruptData(&'static str),
    OutOfMemory,
    InvalidBlock,
    InvalidState(&'static str),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(message) => write!(formatter, "invalid input: {message}"),
            Self::CorruptData(message) => write!(formatter, "corrupt data: {message}"),
            Self::OutOfMemory => formatter.write_str("out of memory"),
            Self::InvalidBlock => formatter.write_str("invalid block"),
            Self::InvalidState(message) => write!(formatter, "invalid state: {message}"),
        }
    }
}

impl std::error::Error for Error {}
