//! Taking a FLAC stream out of a Matroska file (RFC 9559, RFC 9639 section
//! 10.2).
//!
//! Matroska consists of nested elements. The audio is in blocks, which hold one
//! or several frames each, and these are in clusters. [`Matroska`] does not
//! build a tree: it enters clusters and walks over everything else, which also
//! suits recordings whose elements have no known size.

use std::io::{self, Read, Seek, SeekFrom};

use crate::container::{RawInput, Track, Tracks};
use crate::error::{Error, Result};
use crate::metadata::{parse_header, picture_type, Blocks, Metadata, Picture, MAX_BLOCK_LEN};
use crate::tags::{has_tags, Tags};

/// Longest header of an element: an identifier and a size.
const MAX_HEADER_LEN: usize = 12;
/// No sensible block or list is larger.
const MAX_LEN: u64 = 1 << 28;

const EBML: u32 = 0x1A45_DFA3;
const SEGMENT: u32 = 0x1853_8067;
const CLUSTER: u32 = 0x1F43_B675;
const TRACKS: u32 = 0x1654_AE6B;
const TRACK_ENTRY: u32 = 0xAE;
const TRACK_NUMBER: u32 = 0xD7;
const TRACK_UID: u32 = 0x73C5;
const CODEC_ID: u32 = 0x86;
const CODEC_PRIVATE: u32 = 0x63A2;
const CONTENT_ENCODINGS: u32 = 0x6D80;
const CONTENT_ENCODING: u32 = 0x6240;
const ENCODING_SCOPE: u32 = 0x5032;
const ENCODING_TYPE: u32 = 0x5033;
const COMPRESSION: u32 = 0x5034;
const COMPRESSION_METHOD: u32 = 0x4254;
const COMPRESSION_SETTINGS: u32 = 0x4255;
const TRACK_NAME: u32 = 0x536E;
const TRACK_LANGUAGE: u32 = 0x22_B59C;
const TRACK_LANGUAGE_BCP47: u32 = 0x22_B59D;
const TRACK_IS_DEFAULT: u32 = 0x88;
const ATTACHMENTS: u32 = 0x1941_A469;
const ATTACHED_FILE: u32 = 0x61A7;
const FILE_NAME: u32 = 0x466E;
const FILE_DESCRIPTION: u32 = 0x467E;
const FILE_TYPE: u32 = 0x4660;
const FILE_DATA: u32 = 0x465C;
const SEEK_HEAD: u32 = 0x114D_9B74;
const SEEK: u32 = 0x4DBB;
const SEEK_ID: u32 = 0x53AB;
const SEEK_POSITION: u32 = 0x53AC;
const INFO: u32 = 0x1549_A966;
const TITLE: u32 = 0x7BA9;
const TAGS: u32 = 0x1254_C367;
const TAG: u32 = 0x7373;
const TARGETS: u32 = 0x63C0;
const TARGET_LEVEL: u32 = 0x68CA;
const TARGET_TRACK: u32 = 0x63C5;
/// Editions, chapters and attachments.
const OTHER_TARGETS: [u32; 3] = [0x63C9, 0x63C4, 0x63C6];
const SIMPLE_TAG: u32 = 0x67C8;
const TAG_NAME: u32 = 0x45A3;
const TAG_STRING: u32 = 0x4487;
const SIMPLE_BLOCK: u32 = 0xA3;
const BLOCK_GROUP: u32 = 0xA0;
const BLOCK: u32 = 0xA1;
const TIMESTAMP: u32 = 0xE7;
const VOID: u32 = 0xEC;
const CRC32: u32 = 0xBF;
const POSITION: u32 = 0xA7;
const PREVIOUS_SIZE: u32 = 0xAB;

/// Other elements to walk over: Cues, Chapters and Attachments in the segment, SilentTracks and EncryptedBlock in clusters,
/// and what a BlockGroup holds next to its block.
const OTHERS: [u32; 15] = [
    0x1C53_BB6B,
    0x1043_A770,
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
fn children(mut data: &[u8]) -> impl Iterator<Item = (u32, &[u8])> + Clone {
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

fn text(data: &[u8]) -> String {
    String::from_utf8_lossy(data).trim_end_matches('\0').into()
}

fn describe_track(entry: &[u8]) -> Track {
    let language = child(entry, TRACK_LANGUAGE_BCP47).or(child(entry, TRACK_LANGUAGE));
    // English is the default.
    let language = language.map_or("eng".into(), text);
    Track {
        name: child(entry, TRACK_NAME).map(text).unwrap_or_default(),
        language: if language == "und" { String::new() } else { language },
        is_default: child(entry, TRACK_IS_DEFAULT).is_none_or(|d| unsigned(d) != 0),
        stream_info: child(entry, CODEC_PRIVATE).and_then(|h| parse_header(h).ok()?.info),
    }
}

/// Returns what was removed from the start of every frame of a track.
fn removed_prefix(entry: &[u8]) -> Result<Vec<u8>> {
    let mut prefix = Vec::new();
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
        prefix.extend(child(compression, COMPRESSION_SETTINGS).unwrap_or_default());
    }
    Ok(prefix)
}

/// Returns an attached file if it is a picture. By convention, covers are named
/// `cover` or `small_cover`, sometimes with an addition such as `_land`.
fn read_picture(file: &[u8]) -> Option<Picture> {
    let data = child(file, FILE_DATA)?;
    let claimed = child(file, FILE_TYPE).map(text).filter(|t| t.starts_with("image/"));
    let mime_type = picture_type(data).map(String::from).or(claimed)?;
    let name = child(file, FILE_NAME).map(text).unwrap_or_default().to_ascii_lowercase();
    Some(Picture {
        picture_type: if name.starts_with("cover") { 3 } else { 0 },
        mime_type,
        description: child(file, FILE_DESCRIPTION).map(text).unwrap_or_default(),
        data: data.into(),
        ..Default::default()
    })
}

/// What comes before the audio of a segment.
struct Start {
    blocks: Blocks,
    title: Option<String>,
    /// Contents of all lists of tags so far.
    tags: Vec<u8>,
    pictures: Vec<Picture>,
    /// Where the tags and the attached files are, according to the index.
    tags_at: Option<u64>,
    attachments_at: Option<u64>,
}

/// Reads one of the tracks in a Matroska file.
pub(crate) struct Matroska {
    raw: RawInput,
    pub(crate) tracks: Tracks,
    /// Number of the track to read.
    track: u64,
    /// Another number, which tags use to name the track.
    track_uid: u64,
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
            tracks: Tracks::default(),
            track: 0,
            track_uid: 0,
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
        let mut start = self.open_segment(input)?.ok_or(Error::NotFlac)?;
        self.finish_start(&mut start);
        Ok(start.blocks)
    }

    /// Does the same, and also finds tags at the end of the file. `origin` is
    /// where positions start to count in the input.
    pub(crate) fn open_seekable(
        &mut self,
        input: &mut (impl Read + Seek),
        origin: u64,
    ) -> Result<Blocks> {
        let mut start = self.open_segment(input)?.ok_or(Error::NotFlac)?;
        let back = self.raw.position();
        let has_pictures = start.blocks.others.iter().any(|m| matches!(m, Metadata::Picture(_)));
        let wanted = [
            (TAGS, start.tags_at.filter(|_| start.tags.is_empty() && !has_tags(&start.blocks))),
            // These may have been there already, if they came before the audio.
            (ATTACHMENTS, start.attachments_at.filter(|&at| at >= back && !has_pictures)),
        ];
        for (id, position) in wanted {
            let Some((position, target)) = position.and_then(|p| Some((p, origin.checked_add(p)?)))
            else {
                continue;
            };
            input.seek(SeekFrom::Start(target))?;
            self.raw.reset(position);
            self.raw.fill(input, MAX_HEADER_LEN)?;
            if let Some(element) = Element::parse(self.raw.available()).filter(|e| e.id == id) {
                if id == TAGS {
                    start.tags = self.take_contents(input, element)?.unwrap_or_default();
                } else {
                    start.pictures = self.read_attachments(input, element)?;
                }
            }
            input.seek(SeekFrom::Start(origin + back))?;
            self.raw.reset(back);
        }
        self.finish_start(&mut start);
        Ok(start.blocks)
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
            if let Some(mut start) = self.open_segment(input)? {
                self.finish_start(&mut start);
                return Ok(Some(start.blocks));
            }
        }
    }

    /// Reads a segment up to its first cluster. Returns `None` if there is no
    /// FLAC in it.
    fn open_segment(&mut self, input: &mut impl Read) -> Result<Option<Start>> {
        self.segment_end = None;
        self.cluster_end = None;
        self.first_cluster = None;
        self.ended = false;
        self.gap = false;
        self.clear_body();
        let bad = Error::Invalid("damaged start of a Matroska file");
        let mut blocks = None;
        let (mut title, mut tags, mut pictures) = (None, Vec::new(), Vec::new());
        let (mut tags_at, mut attachments_at) = (None, None);
        let mut contents_start = 0;
        loop {
            self.raw.fill(input, MAX_HEADER_LEN)?;
            // With a track, the rest is for `load_block` to judge.
            let at_end = self.segment_end.is_some_and(|end| self.raw.position() >= end);
            let element = Element::parse(self.raw.available()).filter(|_| !at_end);
            let Some(element) = element else {
                if blocks.is_some() {
                    break;
                }
                return Err(bad);
            };
            let Element { id, header_len, size } = element;
            match (id, size) {
                (CLUSTER, _) => break,
                (SEGMENT | EBML, _) if blocks.is_some() => break,
                (SEGMENT, _) => {
                    self.raw.skip(header_len as u64);
                    contents_start = self.raw.position();
                    self.segment_end = size.map(|s| contents_start.saturating_add(s));
                }
                (TRACKS, _) if blocks.is_none() => {
                    let tracks = self.take_contents(input, element)?;
                    blocks = self.choose_track(&tracks.ok_or(Error::UnexpectedEnd)?)?;
                    if blocks.is_none() {
                        return Ok(None);
                    }
                }
                (INFO, _) => {
                    let info = self.take_contents(input, element)?.unwrap_or_default();
                    title = child(&info, TITLE).map(text);
                }
                (TAGS, _) => tags.extend(self.take_contents(input, element)?.unwrap_or_default()),
                (SEEK_HEAD, _) => {
                    let list = self.take_contents(input, element)?.unwrap_or_default();
                    let find = |id: u32| {
                        let id = id.to_be_bytes();
                        let entry = children(&list)
                            .find(|c| c.0 == SEEK && child(c.1, SEEK_ID) == Some(&id[..]))?;
                        contents_start.checked_add(unsigned(child(entry.1, SEEK_POSITION)?))
                    };
                    (tags_at, attachments_at) = (find(TAGS), find(ATTACHMENTS));
                }
                (ATTACHMENTS, Some(_)) => {
                    pictures.extend(self.read_attachments(input, element)?);
                }
                (_, Some(size)) => self.raw.skip((header_len as u64).saturating_add(size)),
                _ if blocks.is_some() => break,
                _ => return Err(bad),
            }
        }
        Ok(blocks.map(|blocks| Start { blocks, title, tags, pictures, tags_at, attachments_at }))
    }

    /// Reads the pictures among the attached files.
    fn read_attachments(
        &mut self,
        input: &mut impl Read,
        element: Element,
    ) -> io::Result<Vec<Picture>> {
        self.raw.skip(element.header_len as u64);
        let end = self.raw.position().saturating_add(element.size.unwrap_or(0));
        let mut pictures = Vec::new();
        while self.raw.position() < end {
            self.raw.fill(input, MAX_HEADER_LEN)?;
            let Some(file) = Element::parse(self.raw.available()) else { break };
            let Some(len) = file.size.and_then(|s| s.checked_add(file.header_len as u64)) else {
                break;
            };
            // Others can be fonts, for example.
            if file.id != ATTACHED_FILE || len > MAX_BLOCK_LEN as u64 {
                self.raw.skip(len.min(end - self.raw.position()));
            } else if let Some(file) = self.take_contents(input, file)? {
                pictures.extend(read_picture(&file));
            }
        }
        self.raw.skip(end.saturating_sub(self.raw.position()));
        // The cover comes first, whatever its place in the file.
        pictures.sort_by_key(|p| p.picture_type != 3);
        if let Some(first) = pictures.first_mut() {
            first.picture_type = 3;
        }
        Ok(pictures)
    }

    /// Adds what the file has besides the track.
    fn finish_start(&self, start: &mut Start) {
        self.add_tags(start);
        start.blocks.add_pictures(std::mem::take(&mut start.pictures));
    }

    /// Reads the element that is next in the input. Returns `None` if it is cut
    /// off or far too large.
    fn take_contents(
        &mut self,
        input: &mut impl Read,
        element: Element,
    ) -> io::Result<Option<Vec<u8>>> {
        let Element { header_len, size, .. } = element;
        let size = size.unwrap_or(u64::MAX);
        if size > MAX_LEN {
            self.raw.skip(header_len as u64);
            return Ok(None);
        }
        let len = header_len + size as usize;
        let complete = self.raw.fill(input, len)?;
        let contents = complete.then(|| self.raw.available()[header_len..len].to_vec());
        self.raw.skip(len as u64);
        Ok(contents)
    }

    /// Adds the tags that belong to the track.
    fn add_tags(&self, start: &mut Start) {
        let level = |targets| child(targets, TARGET_LEVEL).map_or(50, unsigned);
        let fits = |targets| {
            let others =
                children(targets).any(|c| OTHER_TARGETS.contains(&c.0) && unsigned(c.1) != 0);
            let mut tracks = children(targets).filter(|c| c.0 == TARGET_TRACK);
            // Zero stands for all tracks.
            let all = tracks.clone().next().is_none();
            !others && (all || tracks.any(|c| [0, self.track_uid].contains(&unsigned(c.1))))
        };
        let list: Vec<_> = children(&start.tags)
            .filter(|c| c.0 == TAG)
            .map(|(_, tag)| (child(tag, TARGETS).unwrap_or_default(), tag))
            .filter(|(targets, _)| fits(targets))
            .map(|(targets, tag)| (level(targets), tag))
            .collect();
        // Level 30 is for a song, 50 for an album. Many programs use 50, which
        // is the default, for everything. Only if there are tags for the song
        // too can those for the album be taken at their word.
        let has_levels = list.iter().any(|t| t.0 == 30);
        let mut tags = Tags::default();
        for &(level, tag) in &list {
            for (_, simple) in children(tag).filter(|c| c.0 == SIMPLE_TAG) {
                let (Some(name), Some(value)) =
                    (child(simple, TAG_NAME), child(simple, TAG_STRING))
                else {
                    continue;
                };
                let (name, value) = (text(name), text(value));
                let name = match &name[..] {
                    _ if !has_levels || level < 50 => &name,
                    // A collection of albums.
                    _ if level > 50 => continue,
                    "TITLE" => "ALBUM",
                    "ARTIST" => "ALBUMARTIST",
                    "PART_NUMBER" => "DISCNUMBER",
                    // The number of songs, not of discs.
                    _ => &name,
                };
                tags.push(name, &value);
            }
        }
        if let Some(title) = start.title.as_ref().filter(|_| !tags.has("TITLE")) {
            tags.push("TITLE", title);
        }
        tags.add_to(&mut start.blocks);
    }

    fn choose_track(&mut self, tracks: &[u8]) -> Result<Option<Blocks>> {
        let entries: Vec<_> = children(tracks)
            .filter(|c| c.0 == TRACK_ENTRY && is_flac(c.1))
            .map(|(_, entry)| entry)
            .collect();
        self.tracks.list = entries.iter().map(|entry| describe_track(entry)).collect();
        let mut chosen = None;
        let blocks = self.tracks.open(|index| {
            let entry = entries[index];
            let bad = Error::Invalid("incomplete FLAC track in Matroska");
            let (Some(number), Some(header)) =
                (child(entry, TRACK_NUMBER), child(entry, CODEC_PRIVATE))
            else {
                return Err(bad);
            };
            let prefix = removed_prefix(entry)?;
            let uid = child(entry, TRACK_UID).map_or(0, unsigned);
            let blocks = parse_header(header)?;
            chosen = Some((unsigned(number), uid, prefix));
            Ok(blocks)
        })?;
        if let Some((number, uid, prefix)) = chosen {
            (self.track, self.track_uid, self.prefix) = (number, uid, prefix);
        }
        Ok(blocks)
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
                SEEK_HEAD | INFO | TRACKS | TAGS | TIMESTAMP | VOID | CRC32 | POSITION
                | PREVIOUS_SIZE => {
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
    use crate::container::testing::{check, noise, packets, pictures, tags, title, MONO, STEREO};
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

    /// A tag with a level, or none for 0, and one more target.
    fn tag(level: u8, target: (u32, u8), tags: &[(&str, &str)]) -> Vec<u8> {
        let mut targets = element(target.0, &[target.1]);
        if level != 0 {
            targets.extend(element(TARGET_LEVEL, &[level]));
        }
        let mut tag = element(TARGETS, &targets);
        for (name, value) in tags {
            let name = element(TAG_NAME, name.as_bytes());
            tag.extend(element(
                SIMPLE_TAG,
                &[name, element(TAG_STRING, value.as_bytes())].concat(),
            ));
        }
        element(TAG, &tag)
    }

    /// A file with a list of tags in front of the audio or at the end.
    fn tagged(list: &[Vec<u8>], at_end: bool, own_title: bool, samples: &[i32]) -> Vec<u8> {
        let packets = packets(MONO, samples, "Calypso");
        let mut header = packets[0][9..].to_vec();
        if own_title {
            header = [&header, &packets[1][..], &packets[2]].concat();
        } else {
            // The last block.
            header[4] |= 0x80;
        }
        let track = [
            element(TRACK_NUMBER, &[1]),
            element(TRACK_UID, &[77]),
            element(CODEC_ID, b"A_FLAC"),
            element(CODEC_PRIVATE, &header),
        ];
        let blocks: Vec<_> =
            packets[3..].iter().map(|p| block(1, std::slice::from_ref(p), PLAIN)).collect();
        let cluster = element(CLUSTER, &blocks.concat());
        let info = element(INFO, &element(TITLE, b"Whiplash\0"));
        let tracks = element(TRACKS, &element(TRACK_ENTRY, &track.concat()));
        let list = element(TAGS, &list.concat());
        let index = |position: u64| {
            let entry = [
                element(SEEK_ID, &TAGS.to_be_bytes()),
                element(SEEK_POSITION, &position.to_be_bytes()),
            ];
            element(SEEK_HEAD, &element(SEEK, &entry.concat()))
        };
        let segment = if at_end {
            let before = index(0).len() + info.len() + tracks.len() + cluster.len();
            [index(before as u64), info, tracks, cluster, list].concat()
        } else {
            [info, tracks, list, cluster].concat()
        };
        [element(EBML, &[]), element(SEGMENT, &segment)].concat()
    }

    #[test]
    fn tags_outside_of_the_track() {
        let samples = noise(20_000, 14);
        let list = [
            tag(0, (TARGET_TRACK, 0), &[("ARTIST", "Moonforge"), ("ALBUM_ARTIST", "Märchen")]),
            tag(0, (TARGET_TRACK, 77), &[("PART_NUMBER", "3"), ("DURATION", "00:01\0")]),
            tag(0, (TARGET_TRACK, 78), &[("GENRE", "of another track")]),
            tag(0, (OTHER_TARGETS[1], 5), &[("GENRE", "of a chapter")]),
        ];
        let all = ["ARTIST=Moonforge", "ALBUMARTIST=Märchen", "TRACKNUMBER=3", "TITLE=Whiplash"];
        for at_end in [false, true] {
            let file = tagged(&list, at_end, false, &samples);
            let mut input = Cursor::new([b"junk", &file[..]].concat());
            input.set_position(4);
            let mut reader = FlacReader::new_seekable(input).unwrap();
            assert_eq!(tags(&reader), all);
            assert_eq!(check(&mut reader, &samples), (samples.len(), 0));
            assert_eq!(reader.seek(5000).unwrap(), 5000);

            // Without seeking, what is at the end stays unknown.
            let mut reader = FlacReader::new(&file[..]).unwrap();
            assert_eq!(tags(&reader), if at_end { &all[3..] } else { &all[..] });
            assert_eq!(check(&mut reader, &samples), (samples.len(), 0));

            // Those of the track itself come first.
            let file = tagged(&list, at_end, true, &samples);
            let reader = FlacReader::new_seekable(Cursor::new(file)).unwrap();
            assert_eq!(tags(&reader), ["TITLE=Calypso"]);
        }
    }

    #[test]
    fn tags_of_an_album_and_a_song() {
        let samples = noise(2000, 14);
        let of = |level, tags| tag(level, (TARGET_TRACK, 0), tags);
        let album = [("TITLE", "Overdrive"), ("ARTIST", "Various"), ("PART_NUMBER", "2")];
        let song = [("TITLE", "Whiplash"), ("ARTIST", "Moonforge"), ("PART_NUMBER", "3")];
        let read = |list: &[Vec<u8>]| {
            let file = tagged(list, false, false, &samples);
            let reader = FlacReader::new(&file[..]).unwrap();
            tags(&reader).join(", ")
        };
        assert_eq!(
            read(&[of(70, &[("TITLE", "Box")]), of(0, &album), of(30, &song)]),
            "ALBUM=Overdrive, ALBUMARTIST=Various, DISCNUMBER=2, \
             TITLE=Whiplash, ARTIST=Moonforge, TRACKNUMBER=3"
        );
        assert_eq!(read(&[of(50, &song)]), "TITLE=Whiplash, ARTIST=Moonforge, TRACKNUMBER=3");
    }

    #[test]
    fn attached_pictures() {
        let samples = noise(20_000, 14);
        let file = |name: &str, mime_type: &str, data: &[u8]| {
            let parts = [
                element(FILE_NAME, name.as_bytes()),
                element(FILE_TYPE, mime_type.as_bytes()),
                element(FILE_DATA, data),
            ];
            element(ATTACHED_FILE, &parts.concat())
        };
        let jpeg = b"\xFF\xD8\xFF\xE0 cover";
        let files = [
            file("font.ttf", "font/ttf", &[1; 5000]),
            file("back.png", "image/png", b"back"),
            file("Cover.jpg", "image/jpeg", jpeg),
            file("huge.png", "image/png", &vec![0; 1 << 24]),
        ];
        let attachments = element(ATTACHMENTS, &files.concat());
        let expected = [(3, "image/jpeg", &jpeg[..]), (0, "image/png", b"back")];

        let plain = tagged(&[], false, false, &samples);
        // Both are the last elements in front of the audio.
        let before = plain.windows(4).position(|w| w == TAGS.to_be_bytes()).unwrap();
        let segment = 12 + 12;
        let (head, tail) = plain[segment..].split_at(before - segment);
        let index = |position: u64| {
            let entry = [
                element(SEEK_ID, &ATTACHMENTS.to_be_bytes()),
                element(SEEK_POSITION, &position.to_be_bytes()),
            ];
            element(SEEK_HEAD, &element(SEEK, &entry.concat()))
        };
        let len = index(0).len();
        for at_end in [false, true] {
            let contents = if at_end {
                let position = (len + head.len() + tail.len()) as u64;
                [&index(position), head, tail, &attachments].concat()
            } else {
                [&index((len + head.len()) as u64), head, &attachments, tail].concat()
            };
            let file = [element(EBML, &[]), element(SEGMENT, &contents)].concat();
            let mut reader = FlacReader::new_seekable(Cursor::new(&file)).unwrap();
            assert_eq!(pictures(&reader), expected);
            assert_eq!(check(&mut reader, &samples), (samples.len(), 0));
            let mut reader = FlacReader::new(&file[..]).unwrap();
            assert_eq!(pictures(&reader), if at_end { &[][..] } else { &expected });
            assert_eq!(check(&mut reader, &samples), (samples.len(), 0));
        }
    }

    #[test]
    fn several_tracks() {
        let streams = [("Whiplash", 5000), ("Moonforge", 9000), ("Calypso", 7000)];
        let mut entries = track(9, b"A_OPUS", &[], PLAIN);
        let mut clusters = Vec::new();
        for (i, (name, len)) in streams.into_iter().enumerate() {
            let packets = packets(MONO, &noise(len, 14), name);
            let header = [&packets[0][9..], &packets[1], &packets[2]].concat();
            let mut extra = vec![element(TRACK_NAME, name.as_bytes())];
            if i == 0 {
                // Compressed in a way that is not supported.
                let encoding = element(CONTENT_ENCODING, &element(COMPRESSION, &[]));
                extra.push(element(CONTENT_ENCODINGS, &encoding));
            } else {
                extra.push(element(TRACK_IS_DEFAULT, &[0]));
                extra.push(element(TRACK_LANGUAGE, if i == 1 { b"und" } else { b"hun" }));
            }
            let entry = track(i as u8 + 1, b"A_FLAC", &header, PLAIN);
            let (_, body) = children(&entry).next().unwrap();
            entries.extend(element(TRACK_ENTRY, &[body, &extra.concat()].concat()));
            for frame in &packets[3..] {
                clusters.push(block(i as u8 + 1, std::slice::from_ref(frame), PLAIN));
            }
        }
        let cluster = element(CLUSTER, &clusters.concat());
        let segment = element(SEGMENT, &[element(TRACKS, &entries), cluster].concat());
        let file = [b"junk".to_vec(), element(EBML, &[]), segment].concat();
        let mut input = Cursor::new([&file[..], &file[4..]].concat());
        input.set_position(4);

        let mut reader = FlacReader::new(input).unwrap();
        // The first one that works.
        assert_eq!((title(&reader), reader.current_track()), ("Moonforge".into(), 1));
        let list: Vec<_> =
            reader.tracks().iter().map(|t| (&t.name[..], &t.language[..], t.is_default)).collect();
        let expected =
            [("Whiplash", "eng", true), ("Moonforge", "", false), ("Calypso", "hun", false)];
        assert_eq!(list, expected);
        for index in [2, 1, 2] {
            assert!(matches!(reader.select_track(0), Err(Error::Unsupported(_))));
            assert!(reader.next_frame().unwrap().is_none());
            reader.select_track(index).unwrap();
            let (name, len) = streams[index];
            assert_eq!((title(&reader), reader.current_track()), (name.into(), index));
            assert_eq!(check(&mut reader, &noise(len, 14)), (len, 0));
            assert_eq!(reader.seek(1234).unwrap(), 1234);
        }
        // The choice also applies to what follows.
        assert!(reader.next_stream().unwrap());
        assert_eq!(title(&reader), "Calypso");
        assert!(!reader.next_stream().unwrap());
        assert!(reader.select_track(3).is_err());
        reader.select_track(1).unwrap();
        assert_eq!(check(&mut reader, &noise(9000, 14)), (9000, 0));
    }

    #[test]
    fn damaged_tags() {
        let samples = noise(5000, 14);
        let list = [tag(30, (TARGET_TRACK, 77), &[("ARTIST", "Moonforge")])];
        for at_end in [false, true] {
            let file = tagged(&list, at_end, false, &samples);
            let find = |id: u32| file.windows(4).rposition(|w| w == id.to_be_bytes()).unwrap();
            let start = find(TAGS);
            let len = element(TAGS, &list.concat()).len();
            // Behind the audio, even its header may be damaged.
            for i in start + if at_end { 0 } else { 12 }..start + len {
                for bit in 0..8 {
                    let mut file = file.clone();
                    file[i] ^= 1 << bit;
                    let mut reader = FlacReader::new_seekable(Cursor::new(file)).unwrap();
                    assert_eq!(check(&mut reader, &samples).0, samples.len());
                }
            }
            if at_end {
                // The end is missing, or the index points nowhere.
                let cut = &file[..start + 20];
                let mut reader = FlacReader::new_seekable(Cursor::new(cut)).unwrap();
                assert_eq!(tags(&reader), ["TITLE=Whiplash"]);
                assert_eq!(check(&mut reader, &samples).0, samples.len());
                let mut file = file.clone();
                let position = file.windows(2).position(|w| w == id(SEEK_POSITION)).unwrap() + 10;
                file[position..position + 8].fill(0x7F);
                let mut reader = FlacReader::new_seekable(Cursor::new(file)).unwrap();
                assert_eq!(tags(&reader), ["TITLE=Whiplash"]);
                assert_eq!(check(&mut reader, &samples).0, samples.len());
            }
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
