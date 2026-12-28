//! Metadata blocks, which sit between the `fLaC` marker and the audio.

use std::io::{Read, Write};

use crate::error::{Error, Result};

pub(crate) const STREAM_INFO: u8 = 0;
pub(crate) const PADDING: u8 = 1;
const APPLICATION: u8 = 2;
const SEEK_TABLE: u8 = 3;
const VORBIS_COMMENT: u8 = 4;
const CUE_SHEET: u8 = 5;
const PICTURE: u8 = 6;
/// Not allowed as a block type, because it would look like a frame.
const FORBIDDEN: u8 = 127;

/// The largest body a block can have: its length is a 24-bit number.
pub(crate) const MAX_BLOCK_LEN: usize = (1 << 24) - 1;

/// Properties of the whole stream.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamInfo {
    /// Smallest number of samples per channel in a frame, the last one aside.
    pub min_block_size: u16,
    /// Largest number of samples per channel in a frame.
    pub max_block_size: u16,
    /// Size of the smallest frame in bytes, 0 if unknown.
    pub min_frame_size: u32,
    /// Size of the largest frame in bytes, 0 if unknown.
    pub max_frame_size: u32,
    /// Samples per second.
    pub sample_rate: u32,
    /// Number of channels, 1 to 8.
    pub channels: u32,
    /// Bit depth, 4 to 32.
    pub bits_per_sample: u32,
    /// Number of samples per channel, `None` if unknown.
    pub total_samples: Option<u64>,
    /// MD5 checksum of the unencoded audio, `None` if unknown.
    pub md5: Option<[u8; 16]>,
}

impl StreamInfo {
    /// Size of the block's body in bytes.
    const LEN: usize = 34;

    pub(crate) fn parse(data: &[u8]) -> Result<Self> {
        let mut f = Fields(data);
        let min_block_size = f.u16()?;
        let max_block_size = f.u16()?;
        let min_frame_size = f.u24()?;
        let max_frame_size = f.u24()?;
        let packed = f.u64()?;
        let total_samples = packed & 0xF_FFFF_FFFF;
        let md5: [u8; 16] = f.array()?;
        let info = StreamInfo {
            min_block_size,
            max_block_size,
            min_frame_size,
            max_frame_size,
            sample_rate: (packed >> 44) as u32,
            channels: (packed >> 41 & 7) as u32 + 1,
            bits_per_sample: (packed >> 36 & 31) as u32 + 1,
            total_samples: (total_samples != 0).then_some(total_samples),
            md5: (md5 != [0; 16]).then_some(md5),
        };
        if info.bits_per_sample < 4 {
            return Err(Error::Invalid("bit depth below 4"));
        }
        Ok(info)
    }

    pub(crate) fn body(&self) -> Vec<u8> {
        let packed = u64::from(self.sample_rate) << 44
            | u64::from(self.channels - 1) << 41
            | u64::from(self.bits_per_sample - 1) << 36
            // A count that does not fit in 36 bits is written as unknown.
            | self.total_samples.filter(|&n| n < 1 << 36).unwrap_or(0);
        let mut out = Vec::with_capacity(Self::LEN);
        out.extend(self.min_block_size.to_be_bytes());
        out.extend(self.max_block_size.to_be_bytes());
        out.extend(&self.min_frame_size.to_be_bytes()[1..]);
        out.extend(&self.max_frame_size.to_be_bytes()[1..]);
        out.extend(packed.to_be_bytes());
        out.extend(self.md5.unwrap_or_default());
        out
    }
}

/// A metadata block other than STREAMINFO.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Metadata {
    /// Unused space of the given number of bytes.
    Padding(u32),
    /// Data of a third-party application.
    Application {
        /// Registered identifier of the application.
        id: [u8; 4],
        /// Whatever the application stored.
        data: Vec<u8>,
    },
    /// Positions of some frames, without placeholders.
    SeekTable(Vec<SeekPoint>),
    /// Tags.
    VorbisComment(VorbisComment),
    /// Tracks and index points of a CD.
    CueSheet(CueSheet),
    /// A picture, such as the front cover.
    Picture(Picture),
    /// A block of an unknown type, or one whose content makes no sense.
    Other {
        /// Type number of the block, 0 to 126.
        block_type: u8,
        /// Body of the block.
        data: Vec<u8>,
    },
}

/// One entry of a seek table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeekPoint {
    /// Number of the first sample in the frame.
    pub sample: u64,
    /// Distance in bytes from the first frame's start to this frame's start.
    pub offset: u64,
    /// Number of samples in the frame.
    pub samples: u16,
}

/// Tags in the form of Vorbis comments.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VorbisComment {
    /// Name of the program that wrote the file.
    pub vendor: String,
    /// The tags, each as `NAME=value`.
    pub comments: Vec<String>,
}

impl VorbisComment {
    /// All tags as pairs of name and value. Entries without `=` are left out.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.comments.iter().filter_map(|c| c.split_once('='))
    }

    /// Finds the tags among all metadata, and adds a block for them if there is
    /// none.
    pub fn find_or_add(metadata: &mut Vec<Metadata>) -> &mut VorbisComment {
        let is_tags = |m: &Metadata| matches!(m, Metadata::VorbisComment(_));
        let index = metadata.iter().position(is_tags).unwrap_or_else(|| {
            let vendor = concat!("flac-tracer ", env!("CARGO_PKG_VERSION")).into();
            metadata
                .insert(0, Metadata::VorbisComment(VorbisComment { vendor, ..Self::default() }));
            0
        });
        match &mut metadata[index] {
            Metadata::VorbisComment(tags) => tags,
            _ => unreachable!("found by its type"),
        }
    }

    /// Gives a tag this value instead of all it had. The name may consist of
    /// ASCII characters other than `=`.
    pub fn set(&mut self, name: &str, value: &str) {
        let index = self.comments.iter().position(|c| has_name(c, name));
        self.remove(name);
        let index = index.unwrap_or(self.comments.len());
        self.comments.insert(index, format!("{name}={value}"));
    }

    /// Adds another value to a tag, for a second artist, for example.
    pub fn add(&mut self, name: &str, value: &str) {
        self.comments.push(format!("{name}={value}"));
    }

    /// Removes all values of a tag.
    pub fn remove(&mut self, name: &str) {
        self.comments.retain(|c| !has_name(c, name));
    }

    /// The first value of a tag. Upper and lower case count as the same.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, value)| value)
    }

    /// All values of a tag, for files with several artists, for example.
    pub fn get_all<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> {
        self.iter().filter(move |(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, value)| value)
    }
}

fn has_name(comment: &str, name: &str) -> bool {
    comment.split_once('=').is_some_and(|(n, _)| n.eq_ignore_ascii_case(name))
}

/// A picture with its description.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Picture {
    /// What the picture shows, numbered as in ID3v2: 3 is the front cover.
    pub picture_type: u32,
    /// Media type such as `image/png`, or `-->` if `data` is a link.
    pub mime_type: String,
    /// Free text.
    pub description: String,
    /// Width in pixels, 0 if unknown.
    pub width: u32,
    /// Height in pixels, 0 if unknown.
    pub height: u32,
    /// Bits per pixel, 0 if unknown.
    pub color_depth: u32,
    /// Number of colors in the palette, 0 without a palette.
    pub colors: u32,
    /// The picture file itself.
    pub data: Vec<u8>,
}

/// Layout of a CD.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CueSheet {
    /// Media catalog number, empty if unknown.
    pub catalog_number: String,
    /// Number of lead-in samples.
    pub lead_in: u64,
    /// Whether this describes a CD-DA disc.
    pub is_cd: bool,
    /// The tracks. The last one is the lead-out.
    pub tracks: Vec<CueTrack>,
}

/// A track of a [`CueSheet`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CueTrack {
    /// First sample of the track, counted from the start of the stream.
    pub offset: u64,
    /// Track number.
    pub number: u8,
    /// International Standard Recording Code, empty if unknown.
    pub isrc: String,
    /// Whether the track holds audio.
    pub is_audio: bool,
    /// Whether the track was recorded with pre-emphasis.
    pub pre_emphasis: bool,
    /// Index points as pairs of offset in the track and index number.
    pub indexes: Vec<(u64, u8)>,
}

impl Metadata {
    pub(crate) fn parse(block_type: u8, data: Vec<u8>) -> Self {
        let parsed = match block_type {
            PADDING => Ok(Metadata::Padding(data.len() as u32)),
            APPLICATION => parse_application(&data),
            SEEK_TABLE => parse_seek_table(&data),
            VORBIS_COMMENT => parse_vorbis_comment(&data),
            CUE_SHEET => parse_cue_sheet(&data),
            PICTURE => parse_picture(&data),
            _ => return Metadata::Other { block_type, data },
        };
        // Broken tags or pictures are no reason to refuse the audio.
        parsed.unwrap_or(Metadata::Other { block_type, data })
    }

    pub(crate) fn to_block(&self) -> Result<(u8, Vec<u8>)> {
        let mut out = Vec::new();
        let block_type = match self {
            Metadata::Padding(len) => {
                if *len as usize > MAX_BLOCK_LEN {
                    return Err(TOO_LARGE);
                }
                out.resize(*len as usize, 0);
                PADDING
            }
            Metadata::Application { id, data } => {
                out.extend(id);
                out.extend(data);
                APPLICATION
            }
            Metadata::SeekTable(points) => {
                for p in points {
                    out.extend(p.sample.to_be_bytes());
                    out.extend(p.offset.to_be_bytes());
                    out.extend(p.samples.to_be_bytes());
                }
                SEEK_TABLE
            }
            Metadata::VorbisComment(c) => {
                push_with_len(&mut out, c.vendor.as_bytes(), u32::to_le_bytes)?;
                out.extend((c.comments.len() as u32).to_le_bytes());
                for comment in &c.comments {
                    push_with_len(&mut out, comment.as_bytes(), u32::to_le_bytes)?;
                }
                VORBIS_COMMENT
            }
            Metadata::CueSheet(sheet) => {
                write_cue_sheet(sheet, &mut out)?;
                CUE_SHEET
            }
            Metadata::Picture(p) => {
                out.extend(p.picture_type.to_be_bytes());
                push_with_len(&mut out, p.mime_type.as_bytes(), u32::to_be_bytes)?;
                push_with_len(&mut out, p.description.as_bytes(), u32::to_be_bytes)?;
                for n in [p.width, p.height, p.color_depth, p.colors] {
                    out.extend(n.to_be_bytes());
                }
                push_with_len(&mut out, &p.data, u32::to_be_bytes)?;
                PICTURE
            }
            Metadata::Other { block_type, data } => {
                if *block_type == STREAM_INFO || *block_type >= FORBIDDEN {
                    return Err(Error::Unsupported("metadata block type"));
                }
                out.extend(data);
                *block_type
            }
        };
        if out.len() > MAX_BLOCK_LEN {
            return Err(TOO_LARGE);
        }
        Ok((block_type, out))
    }
}

const TOO_LARGE: Error = Error::Unsupported("metadata block of 16 MiB or more");

fn push_with_len(out: &mut Vec<u8>, bytes: &[u8], encode: fn(u32) -> [u8; 4]) -> Result<()> {
    if bytes.len() > MAX_BLOCK_LEN {
        return Err(TOO_LARGE);
    }
    out.extend(encode(bytes.len() as u32));
    out.extend(bytes);
    Ok(())
}

/// Takes numbers and byte strings off the front of a block.
struct Fields<'a>(&'a [u8]);

impl<'a> Fields<'a> {
    fn bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(len).ok_or(Error::UnexpectedEnd)?;
        self.0 = tail;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut out = [0; N];
        out.copy_from_slice(self.bytes(N)?);
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8> {
        self.array().map(u8::from_be_bytes)
    }

    fn u16(&mut self) -> Result<u16> {
        self.array().map(u16::from_be_bytes)
    }

    fn u24(&mut self) -> Result<u32> {
        let [a, b, c] = self.array()?;
        Ok(u32::from_be_bytes([0, a, b, c]))
    }

    fn u32(&mut self) -> Result<u32> {
        self.array().map(u32::from_be_bytes)
    }

    fn u64(&mut self) -> Result<u64> {
        self.array().map(u64::from_be_bytes)
    }

    fn u32_le(&mut self) -> Result<u32> {
        self.array().map(u32::from_le_bytes)
    }

    fn text(&mut self, len: u32) -> Result<String> {
        Ok(String::from_utf8_lossy(self.bytes(len as usize)?).into_owned())
    }

    /// Text in a field of fixed size, filled up with zero bytes.
    fn padded_text(&mut self, len: usize) -> Result<String> {
        let bytes = self.bytes(len)?;
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(len);
        Ok(String::from_utf8_lossy(&bytes[..end]).into_owned())
    }
}

fn parse_application(data: &[u8]) -> Result<Metadata> {
    let mut f = Fields(data);
    Ok(Metadata::Application { id: f.array()?, data: f.0.to_vec() })
}

fn parse_seek_table(data: &[u8]) -> Result<Metadata> {
    let mut points = Vec::with_capacity(data.len() / 18);
    for entry in data.chunks_exact(18) {
        let mut f = Fields(entry);
        let point = SeekPoint { sample: f.u64()?, offset: f.u64()?, samples: f.u16()? };
        // This sample number marks a placeholder.
        if point.sample != u64::MAX {
            points.push(point);
        }
    }
    Ok(Metadata::SeekTable(points))
}

fn parse_vorbis_comment(data: &[u8]) -> Result<Metadata> {
    let mut f = Fields(data);
    let len = f.u32_le()?;
    let vendor = f.text(len)?;
    let count = f.u32_le()?;
    let mut comments = Vec::new();
    for _ in 0..count {
        let len = f.u32_le()?;
        comments.push(f.text(len)?);
    }
    Ok(Metadata::VorbisComment(VorbisComment { vendor, comments }))
}

fn parse_picture(data: &[u8]) -> Result<Metadata> {
    let mut f = Fields(data);
    let picture_type = f.u32()?;
    let len = f.u32()?;
    let mime_type = f.text(len)?;
    let len = f.u32()?;
    let description = f.text(len)?;
    let [width, height, color_depth, colors] = [f.u32()?, f.u32()?, f.u32()?, f.u32()?];
    let len = f.u32()?;
    let data = f.bytes(len as usize)?.to_vec();
    Ok(Metadata::Picture(Picture {
        picture_type,
        mime_type,
        description,
        width,
        height,
        color_depth,
        colors,
        data,
    }))
}

fn parse_cue_sheet(data: &[u8]) -> Result<Metadata> {
    let mut f = Fields(data);
    let catalog_number = f.padded_text(128)?;
    let lead_in = f.u64()?;
    let is_cd = f.u8()? & 0x80 != 0;
    f.bytes(258)?;
    let count = f.u8()?;
    let mut tracks = Vec::with_capacity(count.into());
    for _ in 0..count {
        let offset = f.u64()?;
        let number = f.u8()?;
        let isrc = f.padded_text(12)?;
        let flags = f.u8()?;
        f.bytes(13)?;
        let mut indexes = Vec::new();
        for _ in 0..f.u8()? {
            indexes.push((f.u64()?, f.u8()?));
            f.bytes(3)?;
        }
        tracks.push(CueTrack {
            offset,
            number,
            isrc,
            is_audio: flags & 0x80 == 0,
            pre_emphasis: flags & 0x40 != 0,
            indexes,
        });
    }
    Ok(Metadata::CueSheet(CueSheet { catalog_number, lead_in, is_cd, tracks }))
}

fn write_cue_sheet(sheet: &CueSheet, out: &mut Vec<u8>) -> Result<()> {
    let count = |n: usize| u8::try_from(n).map_err(|_| Error::Unsupported("size of the cue sheet"));
    push_padded(out, &sheet.catalog_number, 128)?;
    out.extend(sheet.lead_in.to_be_bytes());
    out.push(u8::from(sheet.is_cd) << 7);
    out.extend([0; 258]);
    out.push(count(sheet.tracks.len())?);
    for track in &sheet.tracks {
        out.extend(track.offset.to_be_bytes());
        out.push(track.number);
        push_padded(out, &track.isrc, 12)?;
        out.push(u8::from(!track.is_audio) << 7 | u8::from(track.pre_emphasis) << 6);
        out.extend([0; 13]);
        out.push(count(track.indexes.len())?);
        for (offset, number) in &track.indexes {
            out.extend(offset.to_be_bytes());
            out.extend([*number, 0, 0, 0]);
        }
    }
    Ok(())
}

fn push_padded(out: &mut Vec<u8>, text: &str, len: usize) -> Result<()> {
    if text.len() > len {
        return Err(Error::Unsupported("text too long for the cue sheet"));
    }
    out.extend(text.as_bytes());
    out.resize(out.len() + len - text.len(), 0);
    Ok(())
}

/// What [`read_blocks`] found.
pub(crate) struct Blocks {
    /// Missing in some damaged files.
    pub(crate) info: Option<StreamInfo>,
    pub(crate) others: Vec<Metadata>,
    /// Bytes that were read but turned out not to be metadata.
    pub(crate) rest: Vec<u8>,
    /// What a container wants to be played.
    pub(crate) range: Option<Range>,
}

/// The part of a stream that a container wants to be played, in samples since
/// the start of its first frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Range {
    pub(crate) start: u64,
    /// `None` for everything up to the end.
    pub(crate) end: Option<u64>,
    /// How far off `end` may be.
    pub(crate) tolerance: u64,
    /// Length of all frames together, if known. Not always exact.
    pub(crate) available: Option<u64>,
}

impl Blocks {
    /// Adds pictures from a container, unless the FLAC stream has its own.
    pub(crate) fn add_pictures(&mut self, pictures: Vec<Picture>) {
        if !self.others.iter().any(|m| matches!(m, Metadata::Picture(_))) {
            self.others.extend(pictures.into_iter().map(Metadata::Picture));
        }
    }
}

/// Media type of a picture, by the way it starts.
pub(crate) fn picture_type(data: &[u8]) -> Option<&'static str> {
    const STARTS: [(&[u8], &str); 4] = [
        (b"\xFF\xD8\xFF", "image/jpeg"),
        (b"\x89PNG", "image/png"),
        (b"GIF8", "image/gif"),
        (b"BM", "image/bmp"),
    ];
    if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP") {
        return Some("image/webp");
    }
    STARTS.iter().find(|s| data.starts_with(s.0)).map(|s| s.1)
}

/// Reads all metadata blocks after the `fLaC` marker. STREAMINFO should be the
/// first one, but its place makes no difference here.
pub(crate) fn read_blocks(input: &mut impl Read) -> Result<Blocks> {
    let mut blocks = Blocks { info: None, others: Vec::new(), rest: Vec::new(), range: None };
    loop {
        let Block { block_type, last, data } = match read_block(input)? {
            Ok(block) => block,
            Err(audio) => {
                blocks.rest = audio.to_vec();
                return Ok(blocks);
            }
        };
        if block_type != STREAM_INFO {
            blocks.others.push(Metadata::parse(block_type, data));
        } else if blocks.info.is_none() {
            blocks.info = Some(StreamInfo::parse(&data)?);
        }
        if last {
            return Ok(blocks);
        }
    }
}

/// A metadata block as it is in the file.
pub(crate) struct Block {
    pub(crate) block_type: u8,
    pub(crate) last: bool,
    pub(crate) data: Vec<u8>,
}

/// Reads one block. If there is audio already, although no block was marked as
/// the last one, returns its first bytes as an error.
pub(crate) fn read_block(input: &mut impl Read) -> Result<std::result::Result<Block, [u8; 4]>> {
    let mut header = [0; 4];
    input.read_exact(&mut header).map_err(end_of_input)?;
    let block_type = header[0] & 0x7F;
    if block_type == FORBIDDEN {
        return Ok(Err(header));
    }
    let len = u32::from_be_bytes([0, header[1], header[2], header[3]]);
    // Grows with the data that is really there, not with the claimed size.
    let mut data = Vec::new();
    input.by_ref().take(len.into()).read_to_end(&mut data)?;
    if data.len() < len as usize {
        return Err(Error::UnexpectedEnd);
    }
    Ok(Ok(Block { block_type, last: header[0] & 0x80 != 0, data }))
}

/// Checks that new metadata follows the rules of the format. What a file has
/// already is accepted, so that other parts of it can be changed.
pub(crate) fn check_blocks(blocks: &[Metadata], original: &[Metadata]) -> Result<()> {
    const ONCE: [&str; 4] = [
        "more than one block of tags",
        "more than one seek table",
        "two pictures of type 1",
        "two pictures of type 2",
    ];
    let count = |blocks: &[Metadata]| {
        let mut counts = [0; ONCE.len()];
        for block in blocks {
            match block {
                Metadata::VorbisComment(_) => counts[0] += 1,
                Metadata::SeekTable(_) => counts[1] += 1,
                Metadata::Picture(p) if p.picture_type == 1 => counts[2] += 1,
                Metadata::Picture(p) if p.picture_type == 2 => counts[3] += 1,
                _ => {}
            }
        }
        counts
    };
    for ((new, old), error) in count(blocks).into_iter().zip(count(original)).zip(ONCE) {
        if new > old.max(1) {
            return Err(Error::Unsupported(error));
        }
    }
    for block in blocks.iter().filter(|m| !original.contains(m)) {
        match block {
            Metadata::VorbisComment(tags) => {
                let is_old = |comment: &String| {
                    let has = |m: &Metadata| matches!(m, Metadata::VorbisComment(old) if old.comments.contains(comment));
                    original.iter().any(has)
                };
                let is_valid = |comment: &String| {
                    let name = comment.split_once('=').map(|(name, _)| name);
                    name.is_some_and(|n| n.bytes().all(|b| (0x20..0x7F).contains(&b)))
                };
                if !tags.comments.iter().all(|c| is_valid(c) || is_old(c)) {
                    return Err(Error::Unsupported("name of a tag"));
                }
            }
            Metadata::SeekTable(points) => {
                // Placeholders have the largest number and may repeat.
                let sorted = |p: &[SeekPoint]| {
                    p[0].sample < p[1].sample || p[0].sample == u64::MAX && p[1].sample == u64::MAX
                };
                if !points.windows(2).all(sorted) {
                    return Err(Error::Unsupported("seek table that is not sorted"));
                }
            }
            Metadata::CueSheet(sheet) => check_cue_sheet(sheet)?,
            _ => {}
        }
    }
    Ok(())
}

fn check_cue_sheet(sheet: &CueSheet) -> Result<()> {
    let bad = |what| Err(Error::Unsupported(what));
    let Some((lead_out, tracks)) = sheet.tracks.split_last() else {
        return bad("cue sheet without a lead-out");
    };
    if lead_out.number != if sheet.is_cd { 170 } else { 255 } || !lead_out.indexes.is_empty() {
        return bad("cue sheet whose last track is no lead-out");
    }
    let mut used = [false; 256];
    used[0] = true;
    for track in &sheet.tracks {
        if std::mem::replace(&mut used[usize::from(track.number)], true) {
            return bad("cue sheet with a track number of 0 or used twice");
        }
        let offsets = track.indexes.iter().map(|i| i.0).chain([track.offset]);
        if sheet.is_cd && offsets.into_iter().any(|o| o % 588 != 0) {
            return bad("cue sheet of a CD with offsets between its sectors");
        }
    }
    if tracks.iter().any(|t| t.indexes.is_empty()) {
        return bad("cue sheet with a track without an index");
    }
    Ok(())
}

/// Reads all metadata blocks from what a container stores for the decoder. The
/// marker may be missing, and the mark of the last block does not matter.
pub(crate) fn parse_header(data: &[u8]) -> Result<Blocks> {
    let mut f = Fields(data.strip_prefix(b"fLaC").unwrap_or(data));
    let mut blocks = Blocks { info: None, others: Vec::new(), rest: Vec::new(), range: None };
    while !f.0.is_empty() {
        let block_type = f.u8()? & 0x7F;
        let len = f.u24()?;
        let body = f.bytes(len as usize)?;
        if block_type != STREAM_INFO {
            blocks.others.push(Metadata::parse(block_type, body.to_vec()));
        } else if blocks.info.is_none() {
            blocks.info = Some(StreamInfo::parse(body)?);
        }
    }
    match blocks.info {
        Some(_) => Ok(blocks),
        None => Err(Error::Invalid("missing STREAMINFO")),
    }
}

/// Writes the marker and all blocks.
pub(crate) fn write_blocks(
    output: &mut impl Write,
    info: &StreamInfo,
    blocks: &[Metadata],
) -> Result<()> {
    check_blocks(blocks, &[])?;
    let blocks = blocks.iter().map(Metadata::to_block).collect::<Result<Vec<_>>>()?;
    output.write_all(b"fLaC")?;
    write_block(output, STREAM_INFO, blocks.is_empty(), &info.body())?;
    for (i, (block_type, body)) in blocks.iter().enumerate() {
        write_block(output, *block_type, i + 1 == blocks.len(), body)?;
    }
    Ok(())
}

pub(crate) fn write_block(
    output: &mut impl Write,
    block_type: u8,
    last: bool,
    body: &[u8],
) -> Result<()> {
    let header = u32::from(last) << 31 | u32::from(block_type) << 24 | body.len() as u32;
    output.write_all(&header.to_be_bytes())?;
    output.write_all(body)?;
    Ok(())
}

pub(crate) fn end_of_input(e: std::io::Error) -> Error {
    match e.kind() {
        std::io::ErrorKind::UnexpectedEof => Error::UnexpectedEnd,
        _ => Error::Io(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_blocks() -> Vec<Metadata> {
        vec![
            Metadata::Application { id: *b"TEST", data: vec![1, 2, 3] },
            Metadata::SeekTable(vec![SeekPoint { sample: 4096, offset: 900, samples: 4096 }]),
            Metadata::VorbisComment(VorbisComment {
                vendor: "flac-tracer".into(),
                comments: vec!["TITLE=Whiplash".into(), "artist=Moonforge".into()],
            }),
            Metadata::CueSheet(CueSheet {
                catalog_number: "1234567890123".into(),
                lead_in: 88200,
                is_cd: true,
                tracks: vec![
                    CueTrack {
                        number: 1,
                        isrc: "ZZABC1234567".into(),
                        is_audio: true,
                        pre_emphasis: true,
                        indexes: vec![(0, 0), (588, 1)],
                        ..Default::default()
                    },
                    CueTrack { offset: 58800, number: 170, ..Default::default() },
                ],
            }),
            Metadata::Picture(Picture {
                picture_type: 3,
                mime_type: "image/png".into(),
                description: "Calypso".into(),
                width: 5,
                height: 6,
                color_depth: 24,
                colors: 0,
                data: vec![9; 100],
            }),
            Metadata::Other { block_type: 42, data: vec![7; 5] },
            Metadata::Padding(64),
        ]
    }

    #[test]
    fn blocks_survive_a_round_trip() {
        let info = StreamInfo {
            min_block_size: 4096,
            max_block_size: 4608,
            min_frame_size: 14,
            max_frame_size: 0x12_3456,
            sample_rate: 655_350,
            channels: 8,
            bits_per_sample: 32,
            total_samples: Some((1 << 36) - 1),
            md5: Some([5; 16]),
        };
        let mut file = Vec::new();
        write_blocks(&mut file, &info, &sample_blocks()).unwrap();
        let blocks = read_blocks(&mut &file[4..]).unwrap();
        assert_eq!(blocks.info, Some(info));
        assert_eq!(blocks.others, sample_blocks());
        assert!(blocks.rest.is_empty());
    }

    #[test]
    fn tags_are_found_in_any_case() {
        let blocks = sample_blocks();
        let Metadata::VorbisComment(tags) = &blocks[2] else { panic!() };
        assert_eq!(tags.get("title"), Some("Whiplash"));
        assert_eq!(tags.get("ARTIST"), Some("Moonforge"));
        assert_eq!(tags.get("ALBUM"), None);
    }

    #[test]
    fn broken_tags_are_kept_as_raw_data() {
        // Claims a vendor name of 4 GiB.
        let data = vec![255, 255, 255, 255, 65];
        assert_eq!(
            Metadata::parse(VORBIS_COMMENT, data.clone()),
            Metadata::Other { block_type: VORBIS_COMMENT, data }
        );
    }
}
