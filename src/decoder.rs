//! Decoding of frames that something else has taken out of a container.

use crate::error::{Error, Result};
use crate::frame::{decode_frame, Frame, FrameHeader};
use crate::metadata::{read_blocks, Metadata, StreamInfo};

/// Decodes single frames, for programs that read a container by themselves.
/// For FLAC and Ogg files, use [`FlacReader`](crate::FlacReader).
///
/// ```
/// # fn main() -> flac_tracer::Result<()> {
/// # let options = flac_tracer::EncoderOptions::default();
/// # let format = flac_tracer::AudioFormat { sample_rate: 44100, channels: 2, bits_per_sample: 16 };
/// # let file = flac_tracer::encode(format, options, &[1, -1, 2, -2])?;
/// # let (header, packet) = file.split_at(42);
/// // In Matroska, `header` is the `CodecPrivate` of the track.
/// let mut decoder = flac_tracer::FrameDecoder::from_header(header)?;
/// let frame = decoder.decode(packet)?;
/// assert_eq!(frame.channels(), [[1, 2], [-1, -2]]);
/// # Ok(())
/// # }
/// ```
pub struct FrameDecoder {
    info: StreamInfo,
    metadata: Vec<Metadata>,
    frame: Frame,
    wide: Vec<i64>,
}

impl FrameDecoder {
    /// Creates a decoder for a stream with these properties.
    pub fn new(info: StreamInfo) -> Self {
        FrameDecoder { info, metadata: Vec::new(), frame: Frame::default(), wide: Vec::new() }
    }

    /// Creates a decoder from everything that comes before the first frame in
    /// a FLAC file. The marker `fLaC` at the start may be missing, as it is in
    /// the `dfLa` box of MP4 after the version and flags.
    pub fn from_header(header: &[u8]) -> Result<Self> {
        let blocks = read_blocks(&mut header.strip_prefix(b"fLaC").unwrap_or(header))?;
        let info = blocks.info.ok_or(Error::Invalid("missing STREAMINFO"))?;
        Ok(FrameDecoder { metadata: blocks.others, ..Self::new(info) })
    }

    /// Properties of the stream.
    pub fn stream_info(&self) -> &StreamInfo {
        &self.info
    }

    /// All metadata blocks except for STREAMINFO, in their original order.
    pub fn metadata(&self) -> &[Metadata] {
        &self.metadata
    }

    /// Decodes the frame at the start of `data`, which has to be complete.
    /// Anything after it is ignored. Each call stands on its own, so frames
    /// can be left out or come in any order.
    ///
    /// [`Frame::first_sample`] relies on the largest block size in STREAMINFO.
    /// The container's own time stamps are the better choice if they differ.
    pub fn decode(&mut self, data: &[u8]) -> Result<&Frame> {
        let header = FrameHeader::parse(data, Some(&self.info))?;
        decode_frame(data, &header, &mut self.frame, &mut self.wide)?;
        self.frame.first_sample = if header.variable {
            header.coded_number
        } else {
            header.coded_number * u64::from(self.info.max_block_size)
        };
        Ok(&self.frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::writer::{encode, AudioFormat, EncoderOptions};

    #[test]
    fn frames_in_any_order() {
        // This bit depth is only found in STREAMINFO.
        let format = AudioFormat { sample_rate: 48000, channels: 1, bits_per_sample: 14 };
        let samples: Vec<i32> = (0..3 * 4096).map(|i| i * 7919 % 8000).collect();
        let file = encode(format, EncoderOptions::FAST, &samples).unwrap();
        // As in Matroska, and as in MP4.
        for header in [&file[..42], &file[4..42]] {
            let mut decoder = FrameDecoder::from_header(header).unwrap();
            let mut frames = Vec::new();
            let mut rest = &file[42..];
            while !rest.is_empty() {
                let header = FrameHeader::parse(rest, Some(decoder.stream_info())).unwrap();
                let (frame, wide) = (&mut Frame::default(), &mut Vec::new());
                let (frame, after) =
                    rest.split_at(decode_frame(rest, &header, frame, wide).unwrap());
                frames.push(frame);
                rest = after;
            }
            assert_eq!(frames.len(), 3);
            for i in [2, 0, 1] {
                let frame = decoder.decode(frames[i]).unwrap();
                assert_eq!(frame.first_sample(), i as u64 * 4096);
                assert!(frame.channels()[0] == samples[i * 4096..][..4096]);
            }
            assert!(decoder.decode(&frames[0][..frames[0].len() - 1]).is_err());
        }
        assert!(FrameDecoder::from_header(b"fLaC").is_err());
    }
}
