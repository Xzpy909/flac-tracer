//! Decoding of a whole FLAC stream.

use std::io::{ErrorKind, Read, Seek, SeekFrom};

use crate::container::{Container, Track, Tracks};
use crate::error::{Error, Result};
use crate::frame::{decode_frame, Frame, FrameHeader, MAX_HEADER_LEN};
use crate::md5::Md5;
use crate::metadata::{read_blocks, Blocks, Metadata, Range, StreamInfo};
use crate::speakers::Speaker;

/// How much is read from the input at once, at least.
const CHUNK: usize = 1 << 16;

/// No sensible frame comes close to this size: eight channels of 65535 samples
/// with 32 bits take 2 MiB without any compression.
const MAX_FRAME_LEN: usize = 1 << 24;

/// How far to look for a first frame in input that does not start like FLAC.
const MAX_JUNK: u64 = 1 << 22;

/// How every FLAC file starts: the marker, and the type and size of STREAMINFO.
/// The highest bit of the type is set if no other metadata follows.
const FILE_START: [u8; 8] = *b"fLaC\0\0\0\x22";

/// Decodes a FLAC stream frame by frame.
///
/// ```
/// # fn main() -> flac_tracer::Result<()> {
/// # let options = flac_tracer::EncoderOptions::default();
/// # let format = flac_tracer::AudioFormat { sample_rate: 44100, channels: 2, bits_per_sample: 16 };
/// # let file = flac_tracer::encode(format, options, &[1, -1, 2, -2])?;
/// let mut reader = flac_tracer::FlacReader::new(&file[..])?;
/// println!("{} Hz", reader.stream_info().sample_rate);
/// let mut samples = Vec::new();
/// while let Some(frame) = reader.next_frame()? {
///     frame.append_interleaved(&mut samples);
/// }
/// assert_eq!(samples, [1, -1, 2, -2]);
/// # Ok(())
/// # }
/// ```
///
/// Reads are large, so the input needs no `BufReader`.
pub struct FlacReader<R> {
    input: Input<R>,
    info: StreamInfo,
    metadata: Vec<Metadata>,
    numbering: Numbering,
    /// Distance from the start of the input to the first frame.
    audio_start: u64,
    /// Where the next of several joined FLAC files starts, once that was
    /// needed. The largest number if there is none.
    next_start: Option<u64>,
    frame: Frame,
    wide: Vec<i64>,
    /// Number of the sample after the last decoded frame.
    next_sample: u64,
    state: State,
    /// Whether `frame` is still to be handed out, which it is after seeking.
    pending: bool,
    /// Checksum of the audio so far, while it is complete.
    md5: Option<Md5>,
    /// The part to be played, if that is not everything.
    window: Option<Window>,
}

/// A part of the stream. What is outside of it is decoded, but not handed out.
/// Its first sample is number 0 for the user. Everywhere else in this file,
/// samples have the numbers from the frame headers.
#[derive(Clone, Copy, Debug)]
struct Window {
    start: u64,
    end: Option<u64>,
    /// About where the audio ends, if known.
    available_end: Option<u64>,
}

impl Window {
    /// Combines what the container says with the start of the first frame.
    /// Returns `None` if that is simply everything.
    fn new(range: Range, first: u64, info: &StreamInfo) -> Option<Self> {
        let start = first.checked_add(range.start)?;
        let total = info.total_samples;
        let mut available_end = range.available.and_then(|a| first.checked_add(a));
        // Cutting without encoding again leaves the old length in STREAMINFO.
        let is_part = first > 0
            || available_end
                .zip(total)
                .is_some_and(|(end, total)| end.saturating_add(info.max_block_size.into()) < total);
        // The container may count the last frame as longer than it is.
        if let Some(total) = total.filter(|&t| t > start) {
            available_end = available_end.map(|end| end.min(total));
        }
        // The end is only rough. It counts if it clearly cuts something off.
        let end = range
            .end
            .and_then(|e| first.checked_add(e))
            .filter(|end| available_end.is_some_and(|a| end.saturating_add(range.tolerance) < a));
        let window = Window { start, end, available_end };
        (range.start > 0 || end.is_some() || is_part).then_some(window)
    }

    /// Number of samples in it.
    fn len(&self, info: &StreamInfo) -> Option<u64> {
        let end = self.end.or(self.available_end).or(info.total_samples);
        end.map(|end| end.saturating_sub(self.start))
    }
}

/// What the numbers in frame headers count.
#[derive(Clone, Copy, Debug)]
enum Numbering {
    Samples,
    /// Frames, which all have this many samples except for the last one.
    Frames(u32),
    /// Not known yet, because the first frame is damaged and the blocks may
    /// have different sizes. Two intact frames in a row will tell. The number
    /// is the largest block size.
    Unknown(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// The input is at the start of a frame.
    Synced,
    /// The input is somewhere in the stream and has to find a frame.
    Lost,
    /// Everything has been said, including errors at the end.
    Finished,
}

impl<R: Read> FlacReader<R> {
    /// Reads the metadata and gets ready to decode the first frame.
    ///
    /// Skips an ID3v2 tag at the start. Also accepts streams that have no
    /// metadata, such as recordings of a broadcast; the properties of the
    /// first frame are then reported as those of the stream.
    ///
    /// This reads the first FLAC stream. Go on with
    /// [`next_stream`](Self::next_stream) if there may be more. Many MP4 files
    /// only work with [`new_seekable`](Self::new_seekable).
    pub fn new(input: R) -> Result<Self> {
        let mut input = Input::new(input);
        skip_id3v2(&mut input)?;
        let blocks = match input.detect_container()? {
            Some(mut container) => {
                let blocks = container.open(&mut input.inner)?;
                input.container = Some(container);
                Some(blocks)
            }
            None => None,
        };
        Self::start(input, blocks)
    }

    /// Reads the metadata, unless it was found in a container already, and
    /// decodes the first frame.
    fn start(mut input: Input<R>, blocks: Option<Blocks>) -> Result<Self> {
        let mut info = None;
        let mut metadata = Vec::new();
        let mut range = None;
        if let Some(blocks) = blocks {
            info = blocks.info;
            metadata = blocks.others;
            range = blocks.range;
        } else if input.fill(4)?.starts_with(b"fLaC") {
            input.skip(4);
            let blocks = read_blocks(&mut input)?;
            input.put_back(&blocks.rest);
            info = blocks.info;
            metadata = blocks.others;
        }

        let audio_start = input.position();
        let mut frame = Frame::default();
        let mut wide = Vec::new();
        let (info, numbering, first) = begin(&mut input, info, &mut frame, &mut wide)?;
        let mut reader = FlacReader {
            audio_start,
            next_start: None,
            input,
            info,
            metadata,
            numbering,
            frame,
            wide,
            next_sample: 0,
            state: State::Synced,
            pending: false,
            md5: Some(Md5::new()),
            window: None,
        };
        reader.set_window(range, first);
        Ok(reader)
    }

    /// Goes to the start of a stream whose metadata was read from a container
    /// or another FLAC file.
    fn restart(&mut self, blocks: Blocks) -> Result<()> {
        self.next_start = None;
        self.audio_start = self.input.position();
        let first;
        (self.info, self.numbering, first) =
            begin(&mut self.input, blocks.info, &mut self.frame, &mut self.wide)?;
        self.metadata = blocks.others;
        self.next_sample = 0;
        self.state = State::Synced;
        self.md5 = Some(Md5::new());
        self.set_window(blocks.range, first);
        Ok(())
    }

    /// Restricts the stream to what the container wants to be played, given
    /// the number of its first sample.
    fn set_window(&mut self, range: Option<Range>, first: Option<u64>) {
        self.window =
            range.zip(first).and_then(|(range, first)| Window::new(range, first, &self.info));
        if let Some(window) = &self.window {
            self.info.total_samples = window.len(&self.info);
            // It belongs to all of the audio.
            self.info.md5 = None;
        }
    }

    /// Cuts off what does not belong to the window. Returns false if nothing is
    /// left of the frame.
    fn cut_frame(&mut self) -> bool {
        let Some(Window { start, end, .. }) = self.window else { return true };
        let (first, len) = (self.frame.first_sample, self.frame.len() as u64);
        let skip = start.saturating_sub(first).min(len);
        let keep = end.map_or(len, |end| end.saturating_sub(first).min(len));
        if end.is_some_and(|end| first + len >= end) {
            self.state = State::Finished;
        }
        if skip >= keep {
            return false;
        }
        for channel in &mut self.frame.channels {
            channel.truncate(keep as usize);
            channel.drain(..skip as usize);
        }
        self.frame.first_sample = first + skip - start;
        true
    }

    /// The FLAC tracks of a Matroska or MP4 file. It is empty for all other
    /// files, which have only one. See [`select_track`](Self::select_track).
    pub fn tracks(&self) -> &[Track] {
        self.input.tracks().map_or(&[], |t| &t.list)
    }

    /// Which of the [`tracks`](Self::tracks) is being read, counted from 0. At
    /// first, this is the first one that can be decoded.
    pub fn current_track(&self) -> usize {
        self.input.tracks().map_or(0, |t| t.current)
    }

    /// Goes to the next FLAC stream that comes after the current one, wherever
    /// decoding is right now. There are several in FLAC, Ogg and Matroska files
    /// that were joined end to end, and internet radio starts a new one with
    /// each song, for example. The properties, the metadata and the checksum
    /// are then those of the new stream, and its first sample is number 0 again.
    ///
    /// Returns `false` if there is none. Nothing is left to decode then. In MP4
    /// files, further streams are not found so far.
    pub fn next_stream(&mut self) -> Result<bool> {
        self.state = State::Finished;
        self.pending = false;
        self.md5 = None;
        let Some(blocks) = self.input.next_stream()? else { return Ok(false) };
        self.restart(blocks)?;
        Ok(true)
    }

    /// Properties of the stream. Frames may differ from it in rare files.
    ///
    /// An MP4 file may say that only a part of the audio is to be played. The
    /// rest is left out then, and there is no checksum. The length is that of
    /// the part, which some programs store with an error of up to one frame.
    pub fn stream_info(&self) -> &StreamInfo {
        &self.info
    }

    /// All metadata blocks except for STREAMINFO, in their original order.
    ///
    /// Matroska and MP4 often keep the tags outside of the FLAC stream. If it
    /// has none itself, those are here as a [`Metadata::VorbisComment`], with
    /// names as they are usual in FLAC.
    pub fn metadata(&self) -> &[Metadata] {
        &self.metadata
    }

    /// Which speaker each channel is for, `None` for channels without one. In
    /// stereo, these are front left and front right.
    pub fn speakers(&self) -> Vec<Option<Speaker>> {
        Speaker::of_channels(self.info.channels, &self.metadata)
    }

    /// Decodes the next frame. Returns `None` at the end of the stream.
    /// Another one may follow, which only [`next_stream`](Self::next_stream) tells.
    ///
    /// Damage is reported once as an error. Decoding can go on after it: the
    /// next call looks for the next intact frame, and
    /// [`Frame::first_sample`] tells how much audio is missing. After
    /// [`Error::Io`], a new call tries the same again.
    pub fn next_frame(&mut self) -> Result<Option<&Frame>> {
        while self.advance()? {
            if self.cut_frame() {
                return Ok(Some(&self.frame));
            }
        }
        Ok(None)
    }

    /// Turns the checksum over the decoded audio off or on again. Without it,
    /// decoding is faster and [`md5_matches`](Self::md5_matches) has no
    /// answer. Turning it on only helps before the first frame.
    pub fn set_md5_check(&mut self, enabled: bool) {
        let at_start = self.input.position() == self.audio_start;
        self.md5 = if enabled { self.md5.take().or(at_start.then(Md5::new)) } else { None };
    }

    /// Whether the decoded audio agrees with the checksum in the file. This is
    /// known only once the whole stream was decoded without errors and without
    /// seeking, and only if the file has a checksum.
    pub fn md5_matches(&self) -> Option<bool> {
        if self.state != State::Finished {
            return None;
        }
        Some(self.md5.clone()?.finish() == self.info.md5?)
    }

    /// Gives the input back. Its position is undefined.
    pub fn into_inner(self) -> R {
        self.input.inner
    }

    fn advance(&mut self) -> Result<bool> {
        if std::mem::take(&mut self.pending) {
            return Ok(true);
        }
        if self.state == State::Finished {
            return Ok(false);
        }
        let info = Some(&self.info);
        let decoded = if self.state == State::Lost {
            find_frame(&mut self.input, info, &mut self.frame, &mut self.wide, u64::MAX)?
        } else {
            match self.input.decode(info, &mut self.frame, &mut self.wide) {
                Ok(found) => Some(found),
                Err(Error::Io(e)) => return Err(Error::Io(e)),
                Err(e) => return self.handle_damage(e),
            }
        };
        let Some((header, len)) = decoded else {
            self.state = State::Finished;
            return Ok(false);
        };
        self.numbering.settle(&mut self.input, &self.info, &header, len)?;
        self.input.skip(len);
        self.state = State::Synced;
        self.frame.first_sample = self.numbering.first_sample(&header);
        self.next_sample = self.frame.first_sample + self.frame.len() as u64;
        if let Some(md5) = &mut self.md5 {
            md5.update_samples(&self.frame.channels, self.frame.bits_per_sample);
        }
        Ok(true)
    }

    /// Decides what an error where a frame should start means.
    fn handle_damage(&mut self, error: Error) -> Result<bool> {
        let complete = match &self.window {
            // The container only knows the length roughly.
            Some(window) => window.available_end.is_none_or(|end| {
                self.next_sample.saturating_add(self.info.max_block_size.into()) >= end
            }),
            None => self.info.total_samples.is_none_or(|n| self.next_sample >= n),
        };
        let rest = self.input.fill(129)?;
        // An ID3v1 tag takes up exactly the last 128 bytes.
        let at_end = rest.is_empty() || rest.len() == 128 && rest.starts_with(b"TAG");
        let is_frame = FrameHeader::parse(rest, Some(&self.info)).is_ok();
        // Tags of a kind that does not belong into FLAC. If the length is known,
        // they need not be recognized.
        let is_tag = [&b"APETAGEX"[..], b"ID3\x02", b"ID3\x03", b"ID3\x04"]
            .iter()
            .any(|start| rest.starts_with(start));
        let at_end =
            at_end || is_tag && self.info.total_samples.is_none() || self.input.at_next_file();
        if at_end || complete && self.info.total_samples.is_some() && !is_frame {
            self.state = State::Finished;
            if complete {
                return Ok(false);
            }
            self.md5 = None;
            return Err(Error::UnexpectedEnd);
        }
        self.md5 = None;
        self.state = State::Lost;
        self.input.skip(1);
        Err(error)
    }
}

impl<R: Read + Seek> FlacReader<R> {
    /// Does the same as [`new`](Self::new), but can also read MP4 files that
    /// have their index at the end, as most have, and finds the tags of Matroska
    /// files that have them at the end. That is not done for further streams
    /// that [`next_stream`](Self::next_stream) finds. Use this for files.
    pub fn new_seekable(input: R) -> Result<Self> {
        let mut input = Input::new(input);
        let origin = input.origin()?;
        let blocks = input.open_seekable(origin, None)?;
        Self::start(input, blocks)
    }

    /// Goes to the start of another one of the [`tracks`](Self::tracks), counted
    /// from 0. The properties and the metadata are then those of that track.
    ///
    /// This starts again at the beginning of the file, in case
    /// [`next_stream`](Self::next_stream) has moved on. After an error, nothing is
    /// left to decode, but other tracks may still work.
    pub fn select_track(&mut self, index: usize) -> Result<()> {
        if index >= self.tracks().len() {
            return Err(Error::Unsupported("number of the track"));
        }
        self.state = State::Finished;
        self.pending = false;
        self.md5 = None;
        let origin = self.input.origin()?;
        self.input.inner.seek(SeekFrom::Start(origin))?;
        self.input.clear_buffer();
        self.input.position = 0;
        let old = self.input.container.take();
        match self.input.open_seekable(origin, Some(index)) {
            Ok(Some(blocks)) => self.restart(blocks),
            Ok(None) => Err(Error::NotFlac),
            Err(e) => {
                // Keeps the list of tracks.
                self.input.container = old;
                Err(e)
            }
        }
    }

    /// Moves to a sample, counted per channel. The next frame starts exactly
    /// there, so it is usually shorter than others.
    ///
    /// Returns the new position. It is later than asked for if the wanted part
    /// is damaged, and the end of the stream if `sample` lies behind that.
    pub fn seek(&mut self, sample: u64) -> Result<u64> {
        let Some(Window { start, end, .. }) = self.window else { return self.seek_to(sample) };
        let target = start.saturating_add(sample);
        let position = match end {
            Some(end) if target >= end => {
                self.seek_to(end)?;
                end
            }
            _ => self.seek_to(target)?,
        };
        if end.is_some_and(|end| position >= end) {
            self.pending = false;
            self.state = State::Finished;
        }
        Ok(end.map_or(position, |end| position.min(end)).saturating_sub(start))
    }

    /// Does the same with the numbers from the frame headers.
    fn seek_to(&mut self, sample: u64) -> Result<u64> {
        self.md5 = None;
        self.pending = false;
        // The target is in or after the frame at `low`, and before `high`.
        // In a container, these are positions in the whole file.
        let mut low =
            self.input.container.as_ref().map_or(self.audio_start, Container::audio_start);
        let mut high = self.end()?.max(low);
        for offset in self.seek_table_hints(sample).into_iter().flatten() {
            // Only a hint: what is really there decides.
            let position = self.audio_start.saturating_add(offset);
            if low < position && position < high {
                self.narrow(position, sample, &mut low, &mut high)?;
            }
        }
        while high - low > CHUNK as u64 {
            self.narrow(low + (high - low) / 2, sample, &mut low, &mut high)?;
        }

        // Decode from here up to the target.
        self.input.seek_to(low, high)?;
        self.state = State::Synced;
        self.next_sample = 0;
        loop {
            match self.advance() {
                Ok(true) if self.next_sample > sample => break,
                Ok(false) => return Ok(self.next_sample),
                Err(Error::Io(e)) => return Err(Error::Io(e)),
                Ok(true) | Err(_) => {}
            }
        }
        // Drop what comes before the target and hand out the rest next.
        let skip = sample.saturating_sub(self.frame.first_sample);
        for channel in &mut self.frame.channels {
            channel.drain(..skip as usize);
        }
        self.frame.first_sample += skip;
        self.pending = true;
        Ok(self.frame.first_sample)
    }

    /// Distance of the stream's end from the start of the input. With several
    /// FLAC files in one, that is not the end of the input, and a search would
    /// get lost among frames that are numbered from 0 again.
    fn end(&mut self) -> Result<u64> {
        let end = self.input.end()?;
        if self.input.container.is_some() {
            return Ok(end);
        }
        if self.next_start.is_none() {
            // Reading everything takes time in a large file.
            self.next_start = if self.is_alone(end)? {
                Some(u64::MAX)
            } else {
                self.input.seek_to(self.audio_start, end)?;
                Some(if self.input.find_next_file()? { self.input.position() } else { u64::MAX })
            };
        }
        Ok(end.min(self.next_start.unwrap_or(u64::MAX)))
    }

    /// Whether everything up to `end` clearly belongs to this stream, judging
    /// by a few places. If not, that need not mean anything.
    fn is_alone(&mut self, end: u64) -> Result<bool> {
        let len = end.saturating_sub(self.audio_start);
        let Some(total) = self.info.total_samples.filter(|_| len > 1 << 20) else {
            return Ok(false);
        };
        // The last frame has to be the last one of this stream. If another
        // stream has the same length, the numbers go down somewhere.
        let mut last = 0;
        for part in 1..8 {
            match self.frame_after(self.audio_start + len / 8 * part, end)? {
                Some((_, sample)) if sample > last => last = sample,
                _ => return Ok(false),
            }
        }
        let tail = CHUNK.max(2 * self.info.max_frame_size as usize) as u64;
        self.input.seek_to(end - tail.min(len), end)?;
        self.state = State::Lost;
        self.next_sample = 0;
        loop {
            match self.advance() {
                Ok(true) => {}
                Ok(false) => break,
                Err(Error::Io(e)) => return Err(Error::Io(e)),
                Err(_) => return Ok(false),
            }
        }
        Ok(self.next_sample == total && !self.input.find_next_file()?)
    }

    /// Offsets of the seek points around a sample.
    fn seek_table_hints(&self, sample: u64) -> [Option<u64>; 2] {
        // The offsets do not count what a container adds.
        if self.input.container.is_some() {
            return [None; 2];
        }
        for block in &self.metadata {
            if let Metadata::SeekTable(points) = block {
                let after = points.partition_point(|p| p.sample <= sample);
                return [after.checked_sub(1), Some(after)].map(|i| Some(points.get(i?)?.offset));
            }
        }
        [None; 2]
    }

    /// Looks at the first frame after `middle`, which lies between `low` and
    /// `high`, and moves one of these there.
    fn narrow(&mut self, middle: u64, sample: u64, low: &mut u64, high: &mut u64) -> Result<()> {
        match self.frame_after(middle, *high)? {
            Some((start, first)) if first <= sample => *low = start,
            _ => *high = middle,
        }
        Ok(())
    }

    /// Finds the first intact frame after `position` and before `end`. Returns
    /// where to start reading for it, and the number of its first sample.
    fn frame_after(&mut self, position: u64, end: u64) -> Result<Option<(u64, u64)>> {
        if !self.input.seek_to(position, end)? {
            return Ok(None);
        }
        let start = self.input.container.as_ref().map(Container::sync_point);
        let info = Some(&self.info);
        let limit = end - position;
        let found = find_frame(&mut self.input, info, &mut self.frame, &mut self.wide, limit)?;
        let Some((header, len)) = found else { return Ok(None) };
        self.numbering.settle(&mut self.input, &self.info, &header, len)?;
        let start = start.unwrap_or(self.input.position());
        Ok(Some((start, self.numbering.first_sample(&header))))
    }
}

impl Numbering {
    fn first_sample(self, header: &FrameHeader) -> u64 {
        match self {
            // The header itself says so.
            _ if header.variable => header.coded_number,
            Numbering::Samples => header.coded_number,
            Numbering::Frames(len) | Numbering::Unknown(len) => {
                header.coded_number * u64::from(len)
            }
        }
    }

    /// Finds out what the numbers mean if that is still unknown, given an
    /// intact frame at the start of the input and its size.
    fn settle<R: Read>(
        &mut self,
        input: &mut Input<R>,
        info: &StreamInfo,
        header: &FrameHeader,
        len: usize,
    ) -> Result<()> {
        if !matches!(self, Numbering::Unknown(_)) || header.variable {
            return Ok(());
        }
        let data = input.fill(len + MAX_HEADER_LEN)?;
        if let Some(Ok(next)) = data.get(len..).map(|d| FrameHeader::parse(d, Some(info))) {
            if next.coded_number == header.coded_number + 1 {
                *self = Numbering::Frames(header.block_size);
            } else if next.coded_number == header.coded_number + u64::from(header.block_size) {
                *self = Numbering::Samples;
            }
        }
        Ok(())
    }
}

/// Decodes the first frame, to find out what is not known yet. The input stays
/// in front of it. Also returns the number of its first sample.
fn begin<R: Read>(
    input: &mut Input<R>,
    info: Option<StreamInfo>,
    frame: &mut Frame,
    wide: &mut Vec<i64>,
) -> Result<(StreamInfo, Numbering, Option<u64>)> {
    // The first frame tells what numbers mean. In a normal file it has to
    // be right here; if it is damaged, `next_frame` will report that.
    let first = if info.is_some() {
        match input.decode(info.as_ref(), frame, wide) {
            Ok(first) => Some(first),
            Err(Error::Io(e)) => return Err(Error::Io(e)),
            Err(_) => None,
        }
    } else {
        find_frame(input, None, frame, wide, MAX_JUNK)?
    };
    Ok(match (first, info) {
        (None, None) => return Err(Error::NotFlac),
        (None, Some(info)) => {
            let block_size = info.max_block_size.into();
            let numbering = if info.min_block_size == info.max_block_size {
                Numbering::Frames(block_size)
            } else {
                Numbering::Unknown(block_size)
            };
            (info, numbering, None)
        }
        (Some((header, len)), info) => {
            let numbering = detect_numbering(input, info.as_ref(), &header, len)?;
            let info = info.unwrap_or_else(|| StreamInfo {
                min_block_size: header.block_size as u16,
                max_block_size: header.block_size as u16,
                sample_rate: header.sample_rate,
                channels: header.channels,
                bits_per_sample: header.bits_per_sample,
                ..Default::default()
            });
            (info, numbering, Some(numbering.first_sample(&header)))
        }
    })
}

/// Finds out what frame numbers mean, given the first frame and its size.
fn detect_numbering<R: Read>(
    input: &mut Input<R>,
    info: Option<&StreamInfo>,
    first: &FrameHeader,
    len: usize,
) -> Result<Numbering> {
    if first.variable {
        return Ok(Numbering::Samples);
    }
    // Encoders before 2007 did not mark streams with blocks of different
    // sizes. There, the second frame is not number 1.
    if info.is_some_and(|i| i.min_block_size != i.max_block_size) {
        let data = input.fill(len + MAX_HEADER_LEN)?;
        let second = data.get(len..).map(|d| FrameHeader::parse(d, info));
        if let Some(Ok(second)) = second {
            if second.coded_number != 1 && second.coded_number == u64::from(first.block_size) {
                return Ok(Numbering::Samples);
            }
        }
    }
    Ok(Numbering::Frames(first.block_size))
}

/// Moves the input to the next intact frame and decodes it, without going past
/// it. Gives up when the frame would start `limit` bytes away or later, or in
/// front of another FLAC file if this one is known.
fn find_frame<R: Read>(
    input: &mut Input<R>,
    info: Option<&StreamInfo>,
    frame: &mut Frame,
    wide: &mut Vec<i64>,
    limit: u64,
) -> Result<Option<(FrameHeader, usize)>> {
    let end = input.position().saturating_add(limit);
    loop {
        let data = input.fill(MAX_HEADER_LEN)?;
        if data.len() < 2 || input.position() >= end {
            return Ok(None);
        }
        let data = input.available();
        let candidate =
            data.windows(2).position(|w| w[0] == 0xFF && w[1] & 0xFE == 0xF8 || w == b"fL");
        let Some(skip) = candidate else {
            // The last byte may be the first half of a sync code.
            let skip = data.len() - 1;
            input.skip(skip);
            continue;
        };
        input.skip(skip);
        if input.position() >= end {
            return Ok(None);
        }
        if input.available()[0] == b'f' {
            input.fill(FILE_START.len())?;
            if info.is_some() && input.at_next_file() {
                return Ok(None);
            }
            input.skip(1);
            continue;
        }
        match input.decode(info, frame, wide) {
            Ok(found) => return Ok(Some(found)),
            Err(Error::Io(e)) => return Err(Error::Io(e)),
            Err(_) => input.skip(1),
        }
    }
}

/// Skips tags that some programs put in front of the FLAC marker.
fn skip_id3v2<R: Read>(input: &mut Input<R>) -> Result<()> {
    loop {
        let &[b'I', b'D', b'3', _, _, flags, a, b, c, d, ..] = input.fill(10)? else {
            return Ok(());
        };
        let size = [a, b, c, d].iter().fold(0, |n, &b| n << 7 | u64::from(b & 0x7F));
        let footer = if flags & 0x10 != 0 { 10 } else { 0 };
        std::io::copy(&mut input.by_ref().take(10 + size + footer), &mut std::io::sink())?;
    }
}

/// The input with a buffer that can grow to hold a whole frame.
struct Input<R> {
    inner: R,
    buffer: Vec<u8>,
    /// Start of the unused part of the buffer.
    start: usize,
    /// Distance of that part from where the input was at the beginning.
    position: u64,
    /// Where the input was at the beginning, once that was needed.
    origin: Option<u64>,
    /// Takes the stream out of its container, if it has one. The buffer then
    /// holds only FLAC, and `position` counts what went through the buffer.
    container: Option<Container>,
}

impl<R: Read> Input<R> {
    fn new(inner: R) -> Self {
        Input { inner, buffer: Vec::new(), start: 0, position: 0, origin: None, container: None }
    }

    fn position(&self) -> u64 {
        self.position
    }

    fn available(&self) -> &[u8] {
        &self.buffer[self.start..]
    }

    /// Returns the next bytes without using them up: at least `len`, or all
    /// that are left.
    fn fill(&mut self, len: usize) -> Result<&[u8]> {
        if self.available().len() < len {
            self.buffer.drain(..self.start);
            self.start = 0;
        }
        while self.available().len() < len {
            let old = self.buffer.len();
            self.buffer.resize(old + CHUNK, 0);
            let result = match &mut self.container {
                Some(container) => container.read(&mut self.inner, &mut self.buffer[old..]),
                None => self.inner.read(&mut self.buffer[old..]),
            };
            self.buffer.truncate(old + *result.as_ref().unwrap_or(&0));
            match result {
                Ok(0) => break,
                Ok(_) => {}
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(e.into()),
            }
        }
        Ok(self.available())
    }

    /// If the input is a container, hands over what was read of it.
    fn detect_container(&mut self) -> Result<Option<Container>> {
        self.fill(8)?;
        let container = Container::detect(self.available(), self.position);
        if container.is_some() {
            self.clear_buffer();
        }
        Ok(container)
    }

    fn next_stream(&mut self) -> Result<Option<Blocks>> {
        let Some(container) = &mut self.container else {
            if !self.find_next_file()? {
                return Ok(None);
            }
            self.skip(4);
            let mut blocks = read_blocks(self)?;
            self.put_back(&std::mem::take(&mut blocks.rest));
            return Ok(Some(blocks));
        };
        let blocks = container.open_next(&mut self.inner)?;
        self.clear_buffer();
        Ok(blocks)
    }

    /// Whether another FLAC file starts here, given that the buffer holds
    /// enough. In a container, only that can tell where streams start.
    fn at_next_file(&self) -> bool {
        let Some(start) = self.available().first_chunk::<8>() else { return false };
        let mut start = *start;
        start[4] &= 0x7F;
        self.container.is_none() && start == FILE_START
    }

    /// Moves to the next FLAC file that was joined to this one, or to the end.
    fn find_next_file(&mut self) -> Result<bool> {
        while self.fill(FILE_START.len())?.len() >= FILE_START.len() {
            if self.at_next_file() {
                return Ok(true);
            }
            let data = self.available();
            let skip = data[1..].iter().position(|&b| b == b'f').map_or(data.len(), |i| i + 1);
            self.skip(skip);
        }
        self.skip(self.available().len());
        Ok(false)
    }

    fn tracks(&self) -> Option<&Tracks> {
        self.container.as_ref()?.tracks()
    }

    fn clear_buffer(&mut self) {
        self.buffer.clear();
        self.start = 0;
    }

    /// Uses up bytes that `fill` has returned.
    fn skip(&mut self, len: usize) {
        debug_assert!(len <= self.available().len());
        self.start += len;
        self.position += len as u64;
    }

    fn put_back(&mut self, bytes: &[u8]) {
        self.buffer.splice(..self.start, bytes.iter().copied());
        self.start = 0;
        self.position -= bytes.len() as u64;
    }

    /// Decodes the frame that starts here, without using up its bytes.
    fn decode(
        &mut self,
        info: Option<&StreamInfo>,
        frame: &mut Frame,
        wide: &mut Vec<i64>,
    ) -> Result<(FrameHeader, usize)> {
        let mut wanted = MAX_HEADER_LEN;
        loop {
            let data = self.fill(wanted)?;
            let result = FrameHeader::parse(data, info)
                .and_then(|header| Ok((decode_frame(data, &header, frame, wide)?, header)));
            match result {
                Ok((len, header)) => return Ok((header, len)),
                // The buffer may just hold too little of the input.
                Err(Error::UnexpectedEnd) if (wanted..MAX_FRAME_LEN).contains(&data.len()) => {
                    // Not much more, because a live stream may take long to
                    // deliver it. The frame could be complete already then.
                    wanted = data.len() + data.len() / 8 + 1;
                }
                Err(e) => return Err(e),
            }
        }
    }
}

impl<R: Read + Seek> Input<R> {
    /// Opens a container that starts here, behind any tags. Returns `None` if
    /// there is none. `origin` is where positions start to count in the input.
    fn open_seekable(&mut self, origin: u64, track: Option<usize>) -> Result<Option<Blocks>> {
        skip_id3v2(self)?;
        let Some(mut container) = self.detect_container()? else { return Ok(None) };
        if let Some(index) = track {
            container.want_track(index);
        }
        let blocks = container.open_seekable(&mut self.inner, origin)?;
        self.container = Some(container);
        Ok(Some(blocks))
    }

    /// Distance of the stream's end from where it was at the beginning.
    fn end(&mut self) -> Result<u64> {
        let origin = self.origin()?;
        let end = self.inner.seek(SeekFrom::End(0))?;
        // The buffer no longer continues where the input is.
        self.clear_buffer();
        let end = end.saturating_sub(origin);
        Ok(self.container.as_ref().and_then(Container::end).map_or(end, |e| e.min(end)))
    }

    /// Moves to a position in the file. In a container, moves on to the next
    /// place where reading can start, and returns false if none starts before `end`.
    fn seek_to(&mut self, position: u64, end: u64) -> Result<bool> {
        let origin = self.origin()?;
        let located = self.container.as_ref().map(|c| c.locate(position, end));
        let Some(position) = located.unwrap_or(Some(position)) else { return Ok(false) };
        self.inner.seek(SeekFrom::Start(origin + position))?;
        self.clear_buffer();
        self.position = position;
        match &mut self.container {
            Some(container) => Ok(container.sync(&mut self.inner, position, end)?),
            None => Ok(true),
        }
    }

    fn origin(&mut self) -> Result<u64> {
        if let Some(origin) = self.origin {
            return Ok(origin);
        }
        let used = match &self.container {
            Some(container) => container.input_position(),
            None => self.position + self.available().len() as u64,
        };
        let origin = self.inner.stream_position()?.saturating_sub(used);
        self.origin = Some(origin);
        Ok(origin)
    }
}

impl<R: Read> Read for Input<R> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let len = if self.available().is_empty() {
            self.inner.read(out)?
        } else {
            let len = out.len().min(self.available().len());
            out[..len].copy_from_slice(&self.available()[..len]);
            self.start += len;
            len
        };
        self.position += len as u64;
        Ok(len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitWriter;
    use crate::crc::{crc16, crc8};
    use crate::writer::{encode, write_coded_number, AudioFormat, EncoderOptions};
    use std::io::Cursor;

    /// Joins blocks of these sizes to one stream. The headers are marked as
    /// having different sizes if `flag` is set, and count samples or frames.
    fn stream(sizes: &[u32], flag: bool, count_samples: bool) -> (Vec<i32>, Vec<u8>) {
        let format = AudioFormat { sample_rate: 44100, channels: 1, bits_per_sample: 16 };
        let (mut samples, mut file) = (Vec::new(), Vec::new());
        for (i, &size) in sizes.iter().enumerate() {
            let start = samples.len();
            let end = start as i32 + size as i32;
            samples.extend((start as i32..end).map(|n| n.wrapping_mul(7919) % 1000));
            let options = EncoderOptions { block_size: size, ..EncoderOptions::FAST };
            let single = encode(format, options, &samples[start..]).unwrap();
            if i == 0 {
                file.extend(&single[..42]);
                // No checksum, and the true range of block sizes and length.
                file[8..10].copy_from_slice(&(*sizes.iter().min().unwrap() as u16).to_be_bytes());
                file[10..12].copy_from_slice(&(*sizes.iter().max().unwrap() as u16).to_be_bytes());
                file[22..26].copy_from_slice(&sizes.iter().sum::<u32>().to_be_bytes());
                file[26..42].fill(0);
            }
            // The sizes in use have a code of their own, so the header is four
            // bytes, the number (here 0) and a checksum.
            let number = if count_samples { start } else { i };
            let mut coded = BitWriter::default();
            write_coded_number(&mut coded, number as u64);
            let mut frame = single[42..46].to_vec();
            frame[1] |= u8::from(flag);
            frame.extend(coded.bytes());
            frame.push(crc8(&frame));
            frame.extend(&single[48..single.len() - 2]);
            frame.extend(crc16(&frame).to_be_bytes());
            file.extend(frame);
        }
        (samples, file)
    }

    #[test]
    fn positions_are_right_after_a_damaged_first_frame() {
        let varied: Vec<u32> = [1152, 4096, 576, 2304].repeat(20);
        // The last block is smaller, and wrongly counts as the smallest one.
        let mut same = vec![4096; 40];
        same.push(576);
        for (sizes, flag, count_samples) in
            [(&varied, true, true), (&varied, false, true), (&same, false, false)]
        {
            let (samples, mut file) = stream(sizes, flag, count_samples);
            file[60] ^= 1;
            let mut reader = FlacReader::new(Cursor::new(&file)).unwrap();
            assert!(reader.next_frame().is_err());
            let mut position = u64::from(sizes[0]);
            while let Some(frame) = reader.next_frame().unwrap() {
                assert_eq!(frame.first_sample(), position);
                let start = position as usize;
                position += frame.len() as u64;
                assert!(frame.channels()[0] == samples[start..position as usize]);
            }
            assert_eq!(position, samples.len() as u64);

            // Also without having decoded anything before.
            for target in (5000..samples.len()).step_by(3001) {
                let mut reader = FlacReader::new(Cursor::new(&file)).unwrap();
                assert_eq!(reader.seek(target as u64).unwrap(), target as u64);
                let frame = reader.next_frame().unwrap().unwrap();
                assert!(frame.channels()[0] == samples[target..target + frame.len()]);
            }
        }
    }
}
