//! Taking a FLAC stream out of a Matroska file (RFC 9559, RFC 9639 section
//! 10.2).
//!
//! Matroska consists of nested elements. The audio is in blocks, which hold one
//! or several frames each, and these are in clusters. [`Matroska`] does not
//! build a tree: it enters clusters and walks over everything else, which also
//! suits recordings whose elements have no known size.

use std::io::{self, Read};

use crate::container::RawInput;
use crate::error::{Error, Result};
use crate::metadata::{parse_header, Blocks};

/// Longest header of an element: an identifier and a size.
const MAX_HEADER_LEN: usize = 12;
/// No sensible block or list of tracks is larger.
const MAX_LEN: u64 = 1 << 28;

const EBML: u32 = 0x1A45_DFA3;
const SEGMENT: u32 = 0x1853_8067;
const CLUSTER: u32 = 0x1F43_B675;
const TRACKS: u32 = 0x1654_AE6B;
const TRACK_ENTRY: u32 = 0xAE;
const TRACK_NUMBER: u32 = 0xD7;
const CODEC_ID: u32 = 0x86;
const CODEC_PRIVATE: u32 = 0x63A2;
const CONTENT_ENCODINGS: u32 = 0x6D80;
const CONTENT_ENCODING: u32 = 0x6240;
const ENCODING_SCOPE: u32 = 0x5032;
const ENCODING_TYPE: u32 = 0x5033;
const COMPRESSION: u32 = 0x5034;
const COMPRESSION_METHOD: u32 = 0x4254;
const COMPRESSION_SETTINGS: u32 = 0x4255;
const SIMPLE_BLOCK: u32 = 0xA3;
const BLOCK_GROUP: u32 = 0xA0;
const BLOCK: u32 = 0xA1;
const TIMESTAMP: u32 = 0xE7;
const VOID: u32 = 0xEC;
const CRC32: u32 = 0xBF;
const POSITION: u32 = 0xA7;
const PREVIOUS_SIZE: u32 = 0xAB;

/// Other elements to walk over: SeekHead, Info, Cues, Chapters, Tags and
/// Attachments in the segment, SilentTracks and EncryptedBlock in clusters,
/// and what a BlockGroup holds next to its block.
const OTHERS: [u32; 18] = [
    0x114D_9B74,
    0x1549_A966,
    0x1C53_BB6B,
    0x1043_A770,
    0x1254_C367,
    0x1941_A469,
    0x5854,
    0xAF,
    0x75A1,
    0x9B,
    0xFA,
    0xFB,
    0xFD,
    0xA4,
    0x75A2,
    0x8E,
    0xC8,
    0xCB,
];

/// Header of an element.
#[derive(Clone, Copy)]
struct Element {
    id: u32,
    header_len: usize,
    /// Size of the contents, `None` if unknown.
    size: Option<u64>,
}

impl Element {
    /// Reads a header. Returns `None` if it is malformed or cut off.
    fn parse(data: &[u8]) -> Option<Self> {
        let id_len = data.first()?.leading_zeros() as usize + 1;
        if id_len > 4 {
            return None;
        }
        let id = data.get(..id_len)?.iter().fold(0, |id, &b| id << 8 | u32::from(b));
        let (size, size_len) = read_number(&data[id_len..])?;
        let unknown = size == (1 << (7 * size_len)) - 1;
        Some(Element { id, header_len: id_len + size_len, size: (!unknown).then_some(size) })
    }
}

/// Reads a number of one to eight bytes, whose first byte tells its length.
/// Returns that too.
fn read_number(data: &[u8]) -> Option<(u64, usize)> {
    let len = data.first()?.leading_zeros() as usize + 1;
    let bytes = data.get(..len).filter(|_| len <= 8)?;
    let number = bytes.iter().fold(0, |n, &b| n << 8 | u64::from(b));
    Some((number & ((1 << (7 * len)) - 1), len))
}

/// Goes through the elements in `data`, each with its contents. Stops at
/// anything malformed.
fn children(mut data: &[u8]) -> impl Iterator<Item = (u32, &[u8])> {
    std::iter::from_fn(move || {
        let element = Element::parse(data)?;
        let size = usize::try_from(element.size?).ok()?;
        let (body, rest) = data[element.header_len..].split_at_checked(size)?;
        data = rest;
        Some((element.id, body))
    })
}

fn child(data: &[u8], id: u32) -> Option<&[u8]> {
    children(data).find(|c| c.0 == id).map(|c| c.1)
}

fn is_flac(track: &[u8]) -> bool {
    let codec = child(track, CODEC_ID).unwrap_or_default();
    // Text may be filled up with zero bytes.
    codec.split(|&b| b == 0).next() == Some(b"A_FLAC")
}

fn unsigned(data: &[u8]) -> u64 {
    data.iter().fold(0, |n, &b| n << 8 | u64::from(b))
}

/// Reads one of the tracks in a Matroska file.
pub(crate) struct Matroska {
    raw: RawInput,
    /// Number of the track to read.
    track: u64,
    /// What every frame starts with, if that was removed from them.
    prefix: Vec<u8>,
    /// Where the segment ends, if known.
    segment_end: Option<u64>,
    /// Where the current cluster ends, if known.
    cluster_end: Option<u64>,
    first_cluster: Option<u64>,
    sync_point: u64,
    /// Whether the input is at the start of another segment.
    ended: bool,
    /// Whether something was damaged since the last block.
    gap: bool,
    /// Frames of the current block.
    body: Vec<u8>,
    /// Start of the unused part of `body`.
    body_start: usize,
}

impl Matroska {
    pub(crate) fn new(raw: RawInput) -> Self {
        Matroska {
            raw,
            track: 0,
            prefix: Vec::new(),
            segment_end: None,
            cluster_end: None,
            first_cluster: None,
            sync_point: 0,
            ended: false,
            gap: false,
            body: Vec::new(),
            body_start: 0,
        }
    }

    pub(crate) fn raw(&self) -> &RawInput {
        &self.raw
    }

    pub(crate) fn sync_point(&self) -> u64 {
        self.sync_point
    }

    pub(crate) fn audio_start(&self) -> u64 {
        self.first_cluster.unwrap_or(self.raw.position())
    }

    pub(crate) fn end(&self) -> Option<u64> {
        self.segment_end
    }

    pub(crate) fn open(&mut self, input: &mut impl Read) -> Result<Blocks> {
        self.open_segment(input)?.ok_or(Error::NotFlac)
    }

    pub(crate) fn open_next(&mut self, input: &mut impl Read) -> Result<Option<Blocks>> {
        loop {
            match self.segment_end {
                Some(end) => self.raw.skip(end.saturating_sub(self.raw.position())),
                None => while self.load_block(input)? {},
            }
            if !self.raw.fill(input, MAX_HEADER_LEN)? {
                return Ok(None);
            }
            let next = Element::parse(self.raw.available());
            if !next.is_some_and(|e| e.id == EBML || e.id == SEGMENT) {
                return Ok(None);
            }
            if let Some(blocks) = self.open_segment(input)? {
                return Ok(Some(blocks));
            }
        }
    }

    /// Reads the start of a segment. Returns `None` if there is no FLAC in it.
    fn open_segment(&mut self, input: &mut impl Read) -> Result<Option<Blocks>> {
        self.segment_end = None;
        self.cluster_end = None;
        self.first_cluster = None;
        self.ended = false;
        self.gap = false;
        self.clear_body();
        let bad = Error::Invalid("damaged start of a Matroska file");
        loop {
            self.raw.fill(input, MAX_HEADER_LEN)?;
            let Some(element) = Element::parse(self.raw.available()) else { return Err(bad) };
            let Element { id, header_len, size } = element;
            match (id, size) {
                (SEGMENT, _) => {
                    self.raw.skip(header_len as u64);
                    self.segment_end = size.map(|s| self.raw.position().saturating_add(s));
                }
                (CLUSTER, _) => return Ok(None),
                (TRACKS, Some(size)) if size <= MAX_LEN => {
                    let len = header_len + size as usize;
                    if !self.raw.fill(input, len)? {
                        return Err(Error::UnexpectedEnd);
                    }
                    let tracks = self.raw.available()[header_len..len].to_vec();
                    self.raw.skip(len as u64);
                    return self.choose_track(&tracks);
                }
                (_, Some(size)) => self.raw.skip((header_len as u64).saturating_add(size)),
                _ => return Err(bad),
            }
        }
    }

    fn choose_track(&mut self, tracks: &[u8]) -> Result<Option<Blocks>> {
        let entry = children(tracks).filter(|c| c.0 == TRACK_ENTRY).find(|c| is_flac(c.1));
        let Some((_, entry)) = entry else { return Ok(None) };
        let bad = Error::Invalid("incomplete FLAC track in Matroska");
        let (Some(number), Some(header)) =
            (child(entry, TRACK_NUMBER), child(entry, CODEC_PRIVATE))
        else {
            return Err(bad);
        };
        self.track = unsigned(number);
        self.prefix.clear();
        let encodings = child(entry, CONTENT_ENCODINGS).unwrap_or_default();
        for (_, encoding) in children(encodings).filter(|c| c.0 == CONTENT_ENCODING) {
            // By default, an encoding applies to the blocks and is zlib.
            let scope = child(encoding, ENCODING_SCOPE).map_or(1, unsigned);
            let encrypted = child(encoding, ENCODING_TYPE).map_or(0, unsigned) != 0;
            let compression = child(encoding, COMPRESSION).unwrap_or_default();
            let method = child(compression, COMPRESSION_METHOD).map_or(0, unsigned);
            if encrypted {
                return Err(Error::Unsupported("encrypted track in Matroska"));
            }
            if method != 3 || scope != 1 {
                return Err(Error::Unsupported("compressed track in Matroska"));
            }
            self.prefix.extend(child(compression, COMPRESSION_SETTINGS).unwrap_or_default());
        }
        parse_header(header).map(Some)
    }

    pub(crate) fn read(&mut self, input: &mut impl Read, out: &mut [u8]) -> io::Result<usize> {
        while self.body_start == self.body.len() {
            if !self.load_block(input)? {
                return Ok(0);
            }
        }
        let len = out.len().min(self.body.len() - self.body_start);
        out[..len].copy_from_slice(&self.body[self.body_start..][..len]);
        self.body_start += len;
        Ok(len)
    }

    /// Reading can start at every cluster.
    pub(crate) fn sync(
        &mut self,
        input: &mut impl Read,
        position: u64,
        end: u64,
    ) -> io::Result<bool> {
        self.raw.reset(position);
        self.cluster_end = None;
        self.ended = false;
        self.gap = false;
        self.clear_body();
        if !self.find_cluster(input, end)? {
            return Ok(false);
        }
        self.sync_point = self.raw.position();
        Ok(true)
    }

    fn clear_body(&mut self) {
        self.body.clear();
        self.body_start = 0;
    }

    /// Loads the next block of the track. Returns false at the end.
    fn load_block(&mut self, input: &mut impl Read) -> io::Result<bool> {
        while !self.ended {
            let complete = self.raw.fill(input, MAX_HEADER_LEN)?;
            let data = self.raw.available();
            let position = self.raw.position();
            if data.is_empty() || self.segment_end.is_some_and(|end| position >= end) {
                break;
            }
            if self.cluster_end.is_some_and(|end| position >= end) {
                self.cluster_end = None;
            }
            let Some(element) = Element::parse(data) else {
                if !complete {
                    break;
                }
                self.recover(input)?;
                continue;
            };
            let Element { id, header_len, size } = element;
            // Only clusters and what is around them may have no known size.
            let len = size.and_then(|size| size.checked_add(header_len as u64));
            let end = len.and_then(|len| position.checked_add(len));
            let fits = end.is_some_and(|e| self.cluster_end.is_none_or(|end| e <= end));
            match id {
                EBML | SEGMENT => {
                    self.ended = true;
                    self.segment_end.get_or_insert(position);
                }
                CLUSTER => {
                    self.first_cluster.get_or_insert(position);
                    self.cluster_end = end;
                    self.raw.skip(header_len as u64);
                }
                _ if !fits => self.recover(input)?,
                BLOCK_GROUP => self.raw.skip(header_len as u64),
                SIMPLE_BLOCK | BLOCK => {
                    let len = len.unwrap_or(0);
                    if len > MAX_LEN {
                        self.recover(input)?;
                        continue;
                    }
                    self.raw.fill(input, (len as usize).min(header_len + 8))?;
                    let track = read_number(&self.raw.available()[header_len..]);
                    if track.is_none_or(|t| t.0 != self.track) {
                        self.raw.skip(len);
                    } else if !self.raw.fill(input, len as usize)? {
                        break;
                    } else {
                        self.take_block(header_len, len as usize);
                        return Ok(true);
                    }
                }
                TRACKS | TIMESTAMP | VOID | CRC32 | POSITION | PREVIOUS_SIZE => {
                    self.raw.skip(len.unwrap_or(0));
                }
                _ if OTHERS.contains(&id) || self.cluster_end.is_some() => {
                    self.raw.skip(len.unwrap_or(0));
                }
                _ => self.recover(input)?,
            }
        }
        // Something is missing at the end.
        self.clear_body();
        if std::mem::take(&mut self.gap) {
            self.body.push(0);
            return Ok(true);
        }
        Ok(false)
    }

    /// Makes the block at the start of `raw` the current one.
    fn take_block(&mut self, header_len: usize, len: usize) {
        self.body.clear();
        self.body_start = 0;
        if std::mem::take(&mut self.gap) {
            self.body.push(0);
        }
        let block = &self.raw.available()[header_len..len];
        match split_block(block) {
            Some(frames) => {
                for frame in frames {
                    self.body.extend(&self.prefix);
                    self.body.extend(frame);
                }
            }
            None => self.body.push(0),
        }
        self.raw.skip(len as u64);
    }

    /// Goes to the next cluster after something that makes no sense.
    fn recover(&mut self, input: &mut impl Read) -> io::Result<()> {
        self.gap = true;
        self.cluster_end = None;
        self.raw.skip(1);
        let end = self.segment_end.unwrap_or(u64::MAX);
        if !self.find_cluster(input, end)? && !self.ended {
            let rest = self.raw.available().len() as u64;
            self.raw.skip(rest);
        }
        Ok(())
    }

    /// Goes to the next cluster that starts before `end`. Stops if another
    /// segment comes first.
    fn find_cluster(&mut self, input: &mut impl Read, end: u64) -> io::Result<bool> {
        let (cluster, ebml) = (CLUSTER.to_be_bytes(), EBML.to_be_bytes());
        loop {
            // One more byte, to see how the contents start.
            self.raw.fill(input, MAX_HEADER_LEN + 1)?;
            let data = self.raw.available();
            if data.len() < 4 || self.raw.position() >= end {
                return Ok(false);
            }
            let contents = Element::parse(data).and_then(|e| data.get(e.header_len));
            let first = contents.map(|&b| u32::from(b));
            // Its elements have two bytes as identifiers, and this is the first.
            if data.starts_with(&ebml) && first == Some(0x42) {
                self.ended = true;
                return Ok(false);
            }
            if data.starts_with(&cluster) {
                const FIRST: [u32; 7] =
                    [TIMESTAMP, CRC32, VOID, POSITION, PREVIOUS_SIZE, SIMPLE_BLOCK, BLOCK_GROUP];
                if first.is_some_and(|id| FIRST.contains(&id)) {
                    return Ok(true);
                }
            }
            let next = data[1..].windows(4).position(|w| w == cluster || w == ebml);
            self.raw.skip(next.map_or(data.len() - 3, |n| n + 1) as u64);
        }
    }
}

/// Returns the frames in a block, or `None` if their sizes make no sense.
fn split_block(block: &[u8]) -> Option<Vec<&[u8]>> {
    let (_, number_len) = read_number(block)?;
    // Behind the track number are a time stamp and the flags.
    let flags = *block.get(number_len + 2)?;
    let mut rest = &block[number_len + 3..];
    let lacing = flags >> 1 & 3;
    if lacing == 0 {
        return Some(vec![rest]);
    }
    let count = usize::from(*rest.first()?) + 1;
    rest = &rest[1..];
    // All sizes but the last one.
    let mut sizes = Vec::with_capacity(count);
    match lacing {
        // As in Ogg: a byte of less than 255 ends a size.
        1 => {
            for _ in 1..count {
                let end = rest.iter().position(|&b| b < 255)?;
                sizes.push(end * 255 + usize::from(rest[end]));
                rest = &rest[end + 1..];
            }
        }
        2 => {
            if rest.len() % count != 0 {
                return None;
            }
            sizes.resize(count - 1, rest.len() / count);
        }
        // The first size, then differences, which are stored with an offset.
        _ => {
            let mut size = 0;
            for i in 1..count {
                let (number, len) = read_number(rest)?;
                let offset = if i == 1 { 0 } else { (1 << (7 * len - 1)) - 1 };
                size = i64::checked_add(size, number as i64 - offset)?;
                sizes.push(usize::try_from(size).ok()?);
                rest = &rest[len..];
            }
        }
    }
    let mut frames = Vec::with_capacity(count);
    for size in sizes {
        let (frame, after) = rest.split_at_checked(size)?;
        frames.push(frame);
        rest = after;
    }
    frames.push(rest);
    Some(frames)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container::testing::{check, noise, packets, title, MONO, STEREO};
    use crate::reader::FlacReader;
    use crate::writer::AudioFormat;
    use std::io::Cursor;

    /// How to write a file.
    #[derive(Clone, Copy)]
    struct Layout {
        /// Kind of lacing, as in the flags of a block.
        lacing: u8,
        /// Write clusters and the segment without their sizes.
        live: bool,
        /// Put blocks into groups.
        groups: bool,
        /// Remove the first two bytes of every frame.
        strip: bool,
    }

    const PLAIN: Layout = Layout { lacing: 0, live: false, groups: false, strip: false };

    fn id(id: u32) -> Vec<u8> {
        id.to_be_bytes().into_iter().skip_while(|&b| b == 0).collect()
    }

    fn element(name: u32, body: &[u8]) -> Vec<u8> {
        let size = (1 << 56 | body.len() as u64).to_be_bytes();
        [&id(name), &size[..], body].concat()
    }

    fn unknown_size(name: u32, body: &[u8]) -> Vec<u8> {
        [&id(name), &[0xFF][..], body].concat()
    }

    fn block(track: u8, frames: &[Vec<u8>], layout: Layout) -> Vec<u8> {
        let mut block = vec![0x80 | track, 0, 0, layout.lacing << 1];
        let sizes: Vec<_> = frames.iter().map(Vec::len).collect();
        if layout.lacing != 0 {
            block.push(frames.len() as u8 - 1);
        }
        for (i, &size) in sizes[..sizes.len() - 1].iter().enumerate() {
            if layout.lacing == 1 {
                block.extend(vec![255; size / 255]);
                block.push((size % 255) as u8);
            } else if layout.lacing == 3 {
                // Three bytes each: a one bit at the front, then the number.
                let number = if i == 0 {
                    size as i32
                } else {
                    size as i32 - sizes[i - 1] as i32 + (1 << 20) - 1
                };
                block.extend(&(1 << 21 | number).to_be_bytes()[1..]);
            }
        }
        block.extend(frames.concat());
        if layout.groups {
            let block = [element(BLOCK, &block), element(0x9B, &[1])].concat();
            element(BLOCK_GROUP, &block)
        } else {
            element(SIMPLE_BLOCK, &block)
        }
    }

    fn track(number: u8, codec: &[u8], header: &[u8], layout: Layout) -> Vec<u8> {
        let mut track = [
            element(TRACK_NUMBER, &[number]),
            element(CODEC_ID, codec),
            element(CODEC_PRIVATE, header),
        ]
        .concat();
        if layout.strip {
            let settings = element(COMPRESSION_SETTINGS, &[0xFF, 0xF8]);
            let compression = [element(COMPRESSION_METHOD, &[3]), settings].concat();
            let encoding = element(CONTENT_ENCODING, &element(COMPRESSION, &compression));
            track.extend(element(CONTENT_ENCODINGS, &encoding));
        }
        element(TRACK_ENTRY, &track)
    }

    fn file(format: AudioFormat, samples: &[i32], name: &str, layout: Layout) -> Vec<u8> {
        let mut packets = packets(format, samples, name);
        let mut frames = packets.split_off(3);
        if layout.strip {
            frames.iter_mut().for_each(|f| drop(f.drain(..2)));
        }
        let header = [&packets[0][9..], &packets[1], &packets[2]].concat();
        let tracks = [
            track(1, b"V_UNCOMPRESSED", &[], PLAIN),
            track(2, b"A_FLAC\0", &header, layout),
            track(3, b"A_FLAC", &header, PLAIN),
        ];
        let mut segment = vec![
            element(0x1549_A966, &[]),
            // More than there is room for in a buffer.
            element(0x1941_A469, &vec![0xFF; 200_000]),
            element(TRACKS, &tracks.concat()),
        ];
        let master = if layout.live { unknown_size } else { element };
        for frames in frames.chunks(12) {
            let mut cluster = element(TIMESTAMP, &[0]);
            for frames in frames.chunks(if layout.lacing == 0 { 1 } else { 5 }) {
                cluster.extend(block(1, &[vec![0xFF; 3000]], PLAIN));
                // Only frames of the same size can go together there.
                let same = frames.iter().all(|f| f.len() == frames[0].len());
                if layout.lacing == 2 && !same {
                    for frame in frames {
                        cluster.extend(block(
                            2,
                            std::slice::from_ref(frame),
                            Layout { lacing: 0, ..layout },
                        ));
                    }
                } else {
                    cluster.extend(block(2, frames, layout));
                }
                cluster.extend(block(3, &frames[..1], PLAIN));
            }
            segment.push(master(CLUSTER, &cluster));
        }
        segment.push(element(0x1C53_BB6B, &[0; 100]));
        let ebml = element(EBML, &element(0x4282, b"matroska"));
        [ebml, master(SEGMENT, &segment.concat())].concat()
    }

    fn layouts() -> impl Iterator<Item = Layout> + Clone {
        (0..32).map(|i| Layout {
            lacing: i & 3,
            live: i & 4 != 0,
            groups: i & 8 != 0,
            strip: i & 16 != 0,
        })
    }

    #[test]
    fn every_layout() {
        // Plain noise makes frames of the same size.
        let samples = noise(2 * 40_500, 16);
        for layout in layouts() {
            let file = file(STEREO, &samples, "Whiplash", layout);
            let mut reader = FlacReader::new(&file[..]).unwrap();
            assert_eq!(title(&reader), "Whiplash");
            assert_eq!(reader.stream_info().total_samples, Some(40_500));
            assert_eq!(check(&mut reader, &samples), (samples.len(), 0));
            assert_eq!(reader.md5_matches(), Some(true));
            assert!(!reader.next_stream().unwrap());
        }
    }

    #[test]
    fn seeking_and_joined_files() {
        let samples = [noise(2 * 60_000, 16), noise(40_000, 14)];
        for live in [false, true] {
            let layout = Layout { live, lacing: 1, ..PLAIN };
            let first = file(STEREO, &samples[0], "Whiplash", layout);
            let second = file(MONO, &samples[1], "Moonforge", layout);
            let mut input = Cursor::new([b"junk".to_vec(), first, second].concat());
            input.set_position(4);
            let mut reader = FlacReader::new(input).unwrap();
            for (samples, channels) in samples.iter().zip([2, 1]) {
                let len = samples.len() / channels;
                assert_eq!(check(&mut reader, samples), (samples.len(), 0));
                for target in (0..len).step_by(3083).chain([0, len - 1, 1023, 1024]) {
                    assert_eq!(reader.seek(target as u64).unwrap(), target as u64);
                    let mut out = Vec::new();
                    reader.next_frame().unwrap().unwrap().append_interleaved(&mut out);
                    assert!(out == samples[target * channels..][..out.len()]);
                }
                assert_eq!(reader.seek(u64::MAX).unwrap(), len as u64);
                assert_eq!(reader.next_stream().unwrap(), channels == 2);
                if channels == 2 {
                    assert_eq!(title(&reader), "Moonforge");
                }
            }
        }
    }

    #[test]
    fn a_damaged_structure_costs_one_cluster() {
        let samples = noise(2 * 60_000, 16);
        for live in [false, true] {
            let file = file(STEREO, &samples, "Whiplash", Layout { live, ..PLAIN });
            let clusters: Vec<_> =
                (0..file.len() - 4).filter(|&i| file[i..].starts_with(&id(CLUSTER))).collect();
            assert_eq!(clusters.len(), 5);
            for &start in &clusters {
                // The identifier of the first block.
                let mut damaged = file.clone();
                damaged[start + if live { 15 } else { 22 }] = 0;
                let mut reader = FlacReader::new(&damaged[..]).unwrap();
                let (len, errors) = check(&mut reader, &samples);
                assert_eq!(errors, 1);
                assert!(len < samples.len() && len >= samples.len() - 2 * 12 * 1024);
            }
        }
    }

    #[test]
    fn any_damage_and_any_truncation() {
        let samples = noise(2 * 20_000, 16);
        for (i, layout) in layouts().cycle().take(600).enumerate() {
            let mut file = file(STEREO, &samples, "Whiplash", layout);
            let audio = file.len() / 2;
            // Everything, or the headers of the first blocks.
            let position = if i % 3 == 0 { i * 99_991 % file.len() } else { audio + i };
            file[position] ^= 1 << (i % 8);
            file.truncate(if i % 5 == 0 { audio + i * 7919 % audio } else { file.len() });
            if let Ok(mut reader) = FlacReader::new(Cursor::new(&file)) {
                while !matches!(reader.next_frame(), Ok(None)) {}
                reader.seek(i as u64 * 30).unwrap();
                while !matches!(reader.next_frame(), Ok(None)) {}
            }
        }
    }

    #[test]
    fn sizes_that_make_no_sense() {
        // Lacing in all forms, with sizes that are cut off or far too large.
        for flags in [2, 4, 6] {
            for data in [&[][..], &[3], &[3, 255, 255], &[2, 0x01, 255, 255, 255], &[1; 9]] {
                let _ = split_block(&[&[0x81, 0, 0, flags], data].concat());
            }
        }
        let huge = [vec![0x81, 0, 0, 6, 255], vec![1; 3000]].concat();
        assert!(split_block(&huge).is_none());
        assert!(split_block(&[]).is_none());
    }

    #[test]
    fn unsupported_tracks() {
        let header = &packets(MONO, &noise(10, 14), "Calypso")[0][9..];
        let with = |encoding: &[u8]| {
            let encodings = element(CONTENT_ENCODINGS, &element(CONTENT_ENCODING, encoding));
            let body = [track(1, b"A_FLAC", header, PLAIN)[9..].to_vec(), encodings].concat();
            let tracks = element(TRACKS, &element(TRACK_ENTRY, &body));
            let file = [element(EBML, &[]), element(SEGMENT, &tracks)].concat();
            FlacReader::new(&file[..]).err()
        };
        let zlib = element(COMPRESSION, &[]);
        assert!(matches!(with(&zlib), Some(Error::Unsupported(_))));
        assert!(matches!(with(&element(ENCODING_TYPE, &[1])), Some(Error::Unsupported(_))));

        let tracks = element(TRACKS, &track(1, b"A_OPUS", &[], PLAIN));
        let file = [element(EBML, &[]), element(SEGMENT, &tracks)].concat();
        assert!(matches!(FlacReader::new(&file[..]).err(), Some(Error::NotFlac)));
    }
}
