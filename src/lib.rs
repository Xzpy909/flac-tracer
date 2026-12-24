//! FLAC decoder and encoder without dependencies and without unsafe code,
//! written from RFC 9639.
//!
//! [`FlacReader`] decodes, [`FlacWriter`] and [`encode`] encode. Samples are
//! signed integers in the lowest bits of an `i32`.

mod bits;
mod crc;
mod error;
mod frame;
mod lpc;
mod md5;
mod metadata;
mod reader;
mod rice;
mod subframe;
mod writer;

pub use error::{Error, Result};
pub use frame::Frame;
pub use metadata::{CueSheet, CueTrack, Metadata, Picture, SeekPoint, StreamInfo, VorbisComment};
pub use reader::FlacReader;
pub use writer::{encode, AudioFormat, EncoderOptions, FlacWriter};
