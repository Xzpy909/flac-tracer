//! FLAC decoder and encoder without dependencies and without unsafe code,
//! written from RFC 9639.
//!
//! [`FlacReader`] decodes files, [`FrameDecoder`] single frames that come from
//! somewhere else. [`FlacWriter`] and [`encode`] encode. Samples are signed
//! integers in the lowest bits of an `i32`. [`edit_metadata`] changes tags and
//! pictures of a file without encoding it again.

mod bits;
mod container;
mod crc;
mod decoder;
mod edit;
mod error;
mod frame;
mod lpc;
mod matroska;
mod md5;
mod metadata;
mod mp4;
mod ogg;
mod reader;
mod rice;
mod speakers;
mod subframe;
mod tags;
mod writer;

pub use container::Track;
pub use decoder::FrameDecoder;
pub use edit::{copy_with_metadata, edit_metadata, replace_metadata};
pub use error::{Error, Result};
pub use frame::Frame;
pub use metadata::{CueSheet, CueTrack, Metadata, Picture, SeekPoint, StreamInfo, VorbisComment};
pub use reader::FlacReader;
pub use speakers::Speaker;
pub use writer::{encode, AudioFormat, EncoderOptions, FlacWriter};
