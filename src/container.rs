//! What the readers of the different containers have in common.

use std::io::{self, Read, Seek};

use crate::error::Result;
use crate::matroska::Matroska;
use crate::metadata::{Blocks, StreamInfo};
use crate::mp4::Mp4;
use crate::ogg::Ogg;

/// How much is read from the input at once.
const CHUNK: usize = 1 << 16;

/// A FLAC track in a Matroska or MP4 file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Track {
    /// Name of the track, empty if unknown.
    pub name: String,
    /// Language as a code such as `eng` or `en-US`, empty if unknown.
    pub language: String,
    /// Whether players should prefer this track if nothing else was chosen.
    pub is_default: bool,
    /// Properties of the audio, `None` if they are damaged.
    pub stream_info: Option<StreamInfo>,
}

/// The FLAC tracks of a file, and which of them to read.
#[derive(Default)]
pub(crate) struct Tracks {
    pub(crate) list: Vec<Track>,
    pub(crate) current: usize,
    /// The one that was asked for.
    pub(crate) wanted: Option<usize>,
}

impl Tracks {
    /// Opens the wanted track, or the first one that works. Returns `None` if
    /// there are no tracks.
    pub(crate) fn open(
        &mut self,
        mut open: impl FnMut(usize) -> Result<Blocks>,
    ) -> Result<Option<Blocks>> {
        if let Some(wanted) = self.wanted.filter(|&w| w < self.list.len()) {
            self.current = wanted;
            return open(wanted).map(Some);
        }
        let mut error = None;
        for index in 0..self.list.len() {
            self.current = index;
            match open(index) {
                Ok(blocks) => return Ok(Some(blocks)),
                Err(e) => error = error.or(Some(e)),
            }
        }
        error.map_or(Ok(None), Err)
    }
}

/// Takes a FLAC stream out of a container. All positions are distances from
/// the start of the input.
pub(crate) enum Container {
    Ogg(Ogg),
    Matroska(Matroska),
    Mp4(Mp4),
}

/// Calls a method of whichever container it is.
macro_rules! forward {
    ($self:ident, $container:ident => $call:expr) => {
        match $self {
            Container::Ogg($container) => $call,
            Container::Matroska($container) => $call,
            Container::Mp4($container) => $call,
        }
    };
}

impl Container {
    /// Recognizes a container by its first bytes. `raw` was read from the input
    /// already and starts at `position`.
    pub(crate) fn detect(raw: &[u8], position: u64) -> Option<Self> {
        let input = || RawInput::new(raw.to_vec(), position);
        match raw.first_chunk::<4>()? {
            b"OggS" => Some(Container::Ogg(Ogg::new(input()))),
            b"\x1A\x45\xDF\xA3" => Some(Container::Matroska(Matroska::new(input()))),
            _ if Mp4::detect(raw) => Some(Container::Mp4(Mp4::new(input()))),
            _ => None,
        }
    }

    /// The FLAC tracks to choose from.
    pub(crate) fn tracks(&self) -> Option<&Tracks> {
        match self {
            Container::Ogg(_) => None,
            Container::Matroska(matroska) => Some(&matroska.tracks),
            Container::Mp4(mp4) => Some(&mp4.tracks),
        }
    }

    /// Chooses a track before the container is opened.
    pub(crate) fn want_track(&mut self, index: usize) {
        match self {
            Container::Ogg(_) => {}
            Container::Matroska(matroska) => matroska.tracks.wanted = Some(index),
            Container::Mp4(mp4) => mp4.tracks.wanted = Some(index),
        }
    }

    /// Goes to the audio of the first FLAC stream.
    pub(crate) fn open(&mut self, input: &mut impl Read) -> Result<Blocks> {
        forward!(self, c => c.open(input))
    }

    /// The same for an input that can seek. `origin` is where positions start
    /// to count in it.
    pub(crate) fn open_seekable(
        &mut self,
        input: &mut (impl Read + Seek),
        origin: u64,
    ) -> Result<Blocks> {
        match self {
            Container::Ogg(ogg) => ogg.open(input),
            Container::Matroska(matroska) => matroska.open_seekable(input, origin),
            Container::Mp4(mp4) => mp4.open_seekable(input, origin),
        }
    }

    /// Goes to the next FLAC stream that starts after the current one.
    pub(crate) fn open_next(&mut self, input: &mut impl Read) -> Result<Option<Blocks>> {
        match self {
            Container::Ogg(ogg) => ogg.open_next(input),
            Container::Matroska(matroska) => matroska.open_next(input),
            // There is nothing like that.
            Container::Mp4(_) => Ok(None),
        }
    }

    /// Reads frames, one right after the other. Where something is missing,
    /// there is a zero byte instead, which can't be the start of a frame and so
    /// shows up as damage.
    pub(crate) fn read(&mut self, input: &mut impl Read, out: &mut [u8]) -> io::Result<usize> {
        forward!(self, c => c.read(input, out))
    }

    /// Where the input should be moved to before `sync` is called with these
    /// positions. Returns `None` if that would find nothing.
    pub(crate) fn locate(&self, position: u64, end: u64) -> Option<u64> {
        match self {
            Container::Mp4(mp4) => mp4.locate(position, end),
            _ => Some(position),
        }
    }

    /// Goes on at the first place where reading can start, after the input was
    /// moved to `position`. Returns false if there is none before `end`.
    pub(crate) fn sync(
        &mut self,
        input: &mut impl Read,
        position: u64,
        end: u64,
    ) -> io::Result<bool> {
        forward!(self, c => c.sync(input, position, end))
    }

    /// Where `sync` has found a place to start.
    pub(crate) fn sync_point(&self) -> u64 {
        forward!(self, c => c.sync_point())
    }

    /// A place to start from that comes before all audio.
    pub(crate) fn audio_start(&self) -> u64 {
        forward!(self, c => c.audio_start())
    }

    /// Where the stream ends, if that is known.
    pub(crate) fn end(&self) -> Option<u64> {
        match self {
            Container::Ogg(_) | Container::Mp4(_) => None,
            Container::Matroska(m) => m.end(),
        }
    }

    /// How far the input was read.
    pub(crate) fn input_position(&self) -> u64 {
        forward!(self, c => c.raw().input_position())
    }
}

/// The bytes of the container, with a buffer that can grow.
pub(crate) struct RawInput {
    buffer: Vec<u8>,
    /// Start of the unused part of the buffer.
    start: usize,
    /// Position of that part.
    position: u64,
    /// How much of the input is still to be passed over. The buffer is empty
    /// if there is any.
    to_skip: u64,
}

impl RawInput {
    fn new(buffer: Vec<u8>, position: u64) -> Self {
        RawInput { buffer, start: 0, position, to_skip: 0 }
    }

    /// Forgets everything, because the input was moved to `position`.
    pub(crate) fn reset(&mut self, position: u64) {
        *self = Self::new(std::mem::take(&mut self.buffer), position);
        self.buffer.clear();
    }

    /// Position of the next unused byte.
    pub(crate) fn position(&self) -> u64 {
        self.position
    }

    fn input_position(&self) -> u64 {
        self.position + self.available().len() as u64 - self.to_skip
    }

    /// The bytes that can be used without another `fill`.
    pub(crate) fn available(&self) -> &[u8] {
        &self.buffer[self.start..]
    }

    /// Uses up bytes, which may lie beyond those available.
    pub(crate) fn skip(&mut self, len: u64) {
        let now = (self.available().len() as u64).min(len);
        self.start += now as usize;
        self.to_skip += len - now;
        self.position += len;
    }

    /// Makes sure that `len` bytes are available. Returns false if the input
    /// ends before that.
    pub(crate) fn fill(&mut self, input: &mut impl Read, len: usize) -> io::Result<bool> {
        if self.available().len() < len {
            self.buffer.drain(..self.start);
            self.start = 0;
        }
        while self.available().len() < len {
            let old = self.buffer.len();
            self.buffer.resize(old + CHUNK, 0);
            let result = input.read(&mut self.buffer[old..]);
            self.buffer.truncate(old + *result.as_ref().unwrap_or(&0));
            match result {
                Ok(0) => return Ok(false),
                Ok(new) => {
                    let skipped = self.to_skip.min(new as u64);
                    self.start += skipped as usize;
                    self.to_skip -= skipped;
                    if self.to_skip > 0 {
                        self.buffer.clear();
                        self.start = 0;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(true)
    }
}

/// Things the tests of all containers need.
#[cfg(test)]
pub(crate) mod testing {
    use crate::frame::{decode_frame, Frame, FrameHeader};
    use crate::metadata::{Metadata, StreamInfo, VorbisComment};
    use crate::reader::FlacReader;
    use crate::writer::{AudioFormat, EncoderOptions, FlacWriter};
    use std::io::{Cursor, Read};

    pub(crate) const STEREO: AudioFormat =
        AudioFormat { sample_rate: 44100, channels: 2, bits_per_sample: 16 };
    /// A depth that frames can only take from STREAMINFO.
    pub(crate) const MONO: AudioFormat =
        AudioFormat { sample_rate: 48000, channels: 1, bits_per_sample: 14 };

    pub(crate) fn noise(len: usize, bits: u32) -> Vec<i32> {
        let mut state = 1u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state as i32 >> (32 - bits)
        };
        (0..len).map(|_| next()).collect()
    }

    /// The packets of a stream as in Ogg: a header, blocks of metadata, and frames.
    pub(crate) fn packets(format: AudioFormat, samples: &[i32], title: &str) -> Vec<Vec<u8>> {
        let comments = vec![format!("TITLE={title}")];
        let tags = Metadata::VorbisComment(VorbisComment { vendor: String::new(), comments });
        let options = EncoderOptions { block_size: 1024, ..EncoderOptions::FAST };
        let metadata = [tags, Metadata::Padding(70_000)];
        let output = Cursor::new(Vec::new());
        let mut writer = FlacWriter::new(output, format, options, &metadata).unwrap();
        writer.write_interleaved(samples).unwrap();
        let file = writer.finish().unwrap().into_inner();

        let mut packets = vec![[b"\x7FFLAC\x01\x00\x00\x02", &file[..42]].concat()];
        let info = StreamInfo::parse(&file[8..]).unwrap();
        let mut rest = &file[42..];
        while !rest.is_empty() {
            let len = if rest[0] == 0xFF {
                let header = FrameHeader::parse(rest, Some(&info)).unwrap();
                decode_frame(rest, &header, &mut Frame::default(), &mut Vec::new()).unwrap()
            } else {
                4 + u32::from_be_bytes([0, rest[1], rest[2], rest[3]]) as usize
            };
            packets.push(rest[..len].to_vec());
            rest = &rest[len..];
        }
        packets
    }

    pub(crate) fn tags<R: Read>(reader: &FlacReader<R>) -> Vec<&str> {
        let tags = reader.metadata().iter().filter_map(|m| match m {
            Metadata::VorbisComment(tags) => Some(&tags.comments),
            _ => None,
        });
        tags.flatten().map(|t| &t[..]).collect()
    }

    pub(crate) fn pictures<R: Read>(reader: &FlacReader<R>) -> Vec<(u32, &str, &[u8])> {
        let pictures = reader.metadata().iter().filter_map(|m| match m {
            Metadata::Picture(p) => Some((p.picture_type, &p.mime_type[..], &p.data[..])),
            _ => None,
        });
        pictures.collect()
    }

    pub(crate) fn title<R: Read>(reader: &FlacReader<R>) -> String {
        let Metadata::VorbisComment(tags) = &reader.metadata()[0] else { panic!() };
        tags.get("title").unwrap().into()
    }

    /// Decodes the current stream. Every frame has to be right. Returns the
    /// numbers of samples and errors.
    pub(crate) fn check<R: Read>(reader: &mut FlacReader<R>, samples: &[i32]) -> (usize, usize) {
        let (mut len, mut errors, mut end) = (0, 0, 0);
        loop {
            match reader.next_frame() {
                Ok(Some(frame)) => {
                    assert!(frame.first_sample() >= end);
                    end = frame.first_sample() + frame.len() as u64;
                    let mut out = Vec::new();
                    frame.append_interleaved(&mut out);
                    let start = frame.first_sample() as usize * frame.channels().len();
                    assert!(out == samples[start..start + out.len()]);
                    len += out.len();
                }
                Ok(None) => return (len, errors),
                Err(_) => errors += 1,
            }
        }
    }
}
