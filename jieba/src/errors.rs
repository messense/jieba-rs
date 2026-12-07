use std::{error, fmt, io};

/// The Error type
#[derive(Debug)]
pub enum Error {
    /// I/O errors
    Io(io::Error),
    /// Invalid entry in dictionary
    InvalidDictEntry(String),
    /// Invalid HMM model
    InvalidHmmModel(String),
}

impl From<io::Error> for Error {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(err) => err.fmt(f),
            Error::InvalidDictEntry(err) => write!(f, "invalid dictionary entry: {err}"),
            Error::InvalidHmmModel(err) => write!(f, "invalid HMM model: {err}"),
        }
    }
}

impl error::Error for Error {
    fn source(&self) -> Option<&(dyn error::Error + 'static)> {
        match self {
            Error::Io(err) => Some(err),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;
    use std::io;

    use super::Error;

    #[test]
    fn test_error_display_and_source() {
        let io_err = Error::from(io::Error::other("boom"));
        assert_eq!(io_err.to_string(), "boom");
        assert!(io_err.source().is_some());

        let dict_err = Error::InvalidDictEntry("bad freq".into());
        assert_eq!(dict_err.to_string(), "invalid dictionary entry: bad freq");
        assert!(dict_err.source().is_none());

        let hmm_err = Error::InvalidHmmModel("bad model".into());
        assert_eq!(hmm_err.to_string(), "invalid HMM model: bad model");
        assert!(hmm_err.source().is_none());
    }
}
