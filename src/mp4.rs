//! Taking a FLAC stream out of an MP4 file (ISO/IEC 14496-12, and
//! "Encapsulation of FLAC in ISO Base Media File Format" by Xiph).
//!
//! MP4 consists of nested boxes. A table in the `moov` box tells where every
//! frame is. Fragmented files, which suit streaming, have a `moof` box with a
//! table in front of each part of the audio instead.

use std::io::{self, Read, Seek, SeekFrom};

use crate::container::RawInput;
use crate::error::{Error, Result};
use crate::metadata::{parse_header, Blocks};
use crate::tags::Tags;

/// Longest header of a box: a size, a name, and a longer size.
const MAX_HEADER_LEN: usize = 16;
/// No sensible table is larger.
const MAX_LEN: u64 = 1 << 28;
/// No sensible frame is larger.
const MAX_FRAME_LEN: u64 = 1 << 24;
/// Most frames of the same size, whose number is not limited by the file.
const MAX_SAME_SIZE: usize = 1 << 22;

/// Header of a box.
struct Header {
    name: [u8; 4],
    len: usize,
    /// Size of the box with its header, `None` if it goes on to the end.
    size: Option<u64>,
}

impl Header {
    /// Reads a header. Returns `None` if it is malformed or cut off.
    fn parse(data: &[u8]) -> Option<Self> {
        let mut f = Fields(data);
        let short = f.u32()?;
        let name = f.array()?;
        let (len, size) = match short {
            0 => (8, None),
            1 => (16, Some(f.u64()?)),
            _ => (8, Some(short.into())),
        };
        (size.is_none_or(|s| s >= len as u64)).then_some(Header { name, len, size })
    }
}

/// Goes through the boxes in `data`, each with its contents. Stops at anything
/// malformed.
fn children(mut data: &[u8]) -> impl Iterator<Item = ([u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let header = Header::parse(data)?;
        let size = header.size.map_or(Some(data.len()), |s| usize::try_from(s).ok())?;
        let (this, rest) = data.split_at_checked(size)?;
        data = rest;
        Some((header.name, &this[header.len..]))
    })
}

/// Follows a path of names to a box.
fn find<'a>(data: &'a [u8], path: &[&[u8; 4]]) -> Option<&'a [u8]> {
    path.iter().try_fold(data, |data, &&name| children(data).find(|c| c.0 == name).map(|c| c.1))
}

/// Takes numbers off the front of a box.
struct Fields<'a>(&'a [u8]);

impl Fields<'_> {
    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (head, tail) = self.0.split_first_chunk()?;
        self.0 = tail;
        Some(*head)
    }

    fn u32(&mut self) -> Option<u32> {
        self.array().map(u32::from_be_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.array().map(u64::from_be_bytes)
    }

    /// Reads the number only if one of the `flags` says that it is there.
    fn optional(&mut self, flags: u32, flag: u32) -> Option<Option<u32>> {
        if flags & flag == 0 {
            return Some(None);
        }
        self.u32().map(Some)
    }
}

/// Where a frame is in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Place {
    start: u64,
    len: u64,
}

/// Reads one of the tracks in an MP4 file.
pub(crate) struct Mp4 {
    raw: RawInput,
    /// Number of the track to read.
    track: u32,
    /// Default sizes of frames in fragments, for each track.
    default_sizes: Vec<(u32, u32)>,
    /// Whether there are fragments.
    fragmented: bool,
    /// The frames listed in the `moov` box.
    table: Vec<Place>,
    next_in_table: usize,
    /// The frames of the current fragment. They come after those in `table`.
    fragment: Vec<Place>,
    next_in_fragment: usize,
    audio_start: u64,
    sync_point: u64,
    /// The current frame.
    body: Vec<u8>,
    /// Start of the unused part of `body`.
    body_start: usize,
}

impl Mp4 {
    /// Whether the first eight bytes look like MP4.
    pub(crate) fn detect(data: &[u8]) -> bool {
        matches!(data.get(4..8), Some(b"ftyp" | b"moov"))
    }

    pub(crate) fn new(raw: RawInput) -> Self {
        Mp4 {
            raw,
            track: 0,
            default_sizes: Vec::new(),
            fragmented: false,
            table: Vec::new(),
            next_in_table: 0,
            fragment: Vec::new(),
            next_in_fragment: 0,
            audio_start: 0,
            sync_point: 0,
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
        self.audio_start
    }

    /// Reads the table, which has to come before the audio.
    pub(crate) fn open(&mut self, input: &mut impl Read) -> Result<Blocks> {
        loop {
            let header = self.next_header(input)?;
            match &header.name {
                b"moov" => return self.read_movie(input, &header),
                b"mdat" => {
                    let what = "MP4 with its index at the end, which needs `new_seekable`";
                    return Err(Error::Unsupported(what));
                }
                _ => self.raw.skip(header.size.ok_or(Error::NotFlac)?),
            }
        }
    }

    /// Reads the table, wherever it is, and goes back to the audio. `origin` is
    /// where positions start to count in the input.
    pub(crate) fn open_seekable(
        &mut self,
        input: &mut (impl Read + Seek),
        origin: u64,
    ) -> Result<Blocks> {
        loop {
            let header = self.next_header(input)?;
            if &header.name == b"moov" {
                let blocks = self.read_movie(input, &header)?;
                if self.audio_start < self.raw.position() {
                    self.go_to(input, origin, self.audio_start)?;
                }
                return Ok(blocks);
            }
            let end = self.raw.position().checked_add(header.size.ok_or(Error::NotFlac)?);
            self.go_to(input, origin, end.ok_or(Error::UnexpectedEnd)?)?;
        }
    }

    fn go_to(&mut self, input: &mut impl Seek, origin: u64, position: u64) -> Result<()> {
        input.seek(SeekFrom::Start(origin.checked_add(position).ok_or(Error::UnexpectedEnd)?))?;
        self.raw.reset(position);
        Ok(())
    }

    fn next_header(&mut self, input: &mut impl Read) -> Result<Header> {
        self.raw.fill(input, MAX_HEADER_LEN)?;
        match Header::parse(self.raw.available()) {
            Some(header) => Ok(header),
            None if self.raw.available().len() < MAX_HEADER_LEN => Err(Error::UnexpectedEnd),
            None => Err(Error::Invalid("damaged start of an MP4 file")),
        }
    }

    /// Reads the `moov` box, which is next in the input.
    fn read_movie(&mut self, input: &mut impl Read, header: &Header) -> Result<Blocks> {
        let size = header.size.filter(|&s| s <= MAX_LEN);
        let size = size.ok_or(Error::Invalid("size of the MP4 index"))?;
        if !self.raw.fill(input, size as usize)? {
            return Err(Error::UnexpectedEnd);
        }
        let movie = self.raw.available()[header.len..size as usize].to_vec();
        self.raw.skip(size);
        let mut blocks = self.choose_track(&movie)?;
        read_tags(&movie).add_to(&mut blocks);
        self.audio_start = self.table.first().map_or(self.raw.position(), |p| p.start);
        Ok(blocks)
    }

    fn choose_track(&mut self, movie: &[u8]) -> Result<Blocks> {
        let mut encrypted = false;
        for (_, track) in children(movie).filter(|c| &c.0 == b"trak") {
            let Some(tables) = find(track, &[b"mdia", b"minf", b"stbl"]) else { continue };
            let Some(entries) = find(tables, &[b"stsd"]).and_then(|d| d.get(8..)) else {
                continue;
            };
            encrypted |= children(entries)
                .any(|(name, body)| &name == b"enca" && body.windows(4).any(|w| w == b"fLaC"));
            let Some((_, entry)) = children(entries).find(|c| &c.0 == b"fLaC") else { continue };

            let bad = Error::Invalid("incomplete FLAC track in MP4");
            let (Some(number), Some(header), Some(table)) =
                (track_number(track), flac_header(entry), read_table(tables))
            else {
                return Err(bad);
            };
            self.track = number;
            self.table = table;
            if let Some(extends) = find(movie, &[b"mvex"]) {
                self.fragmented = true;
                self.default_sizes = children(extends)
                    .filter(|c| &c.0 == b"trex")
                    .filter_map(|(_, body)| {
                        let mut f = Fields(body.get(4..)?);
                        let (track, _, _) = (f.u32()?, f.u32()?, f.u32()?);
                        Some((track, f.u32()?))
                    })
                    .collect();
            }
            return parse_header(header);
        }
        Err(if encrypted { Error::Unsupported("encrypted track in MP4") } else { Error::NotFlac })
    }

    pub(crate) fn read(&mut self, input: &mut impl Read, out: &mut [u8]) -> io::Result<usize> {
        while self.body_start == self.body.len() {
            if !self.load_frame(input)? {
                return Ok(0);
            }
        }
        let len = out.len().min(self.body.len() - self.body_start);
        out[..len].copy_from_slice(&self.body[self.body_start..][..len]);
        self.body_start += len;
        Ok(len)
    }

    /// Where the input should be moved to before `sync` is called with these
    /// positions. Returns `None` if that would find nothing.
    pub(crate) fn locate(&self, position: u64, end: u64) -> Option<u64> {
        let next = self.table.partition_point(|p| p.start < position);
        match self.table.get(next) {
            Some(place) => Some(place.start).filter(|&s| s < end),
            None => self.fragmented.then_some(position),
        }
    }

    /// Reading can start at every frame in the table, and at every fragment.
    pub(crate) fn sync(
        &mut self,
        input: &mut impl Read,
        position: u64,
        end: u64,
    ) -> io::Result<bool> {
        self.raw.reset(position);
        self.fragment.clear();
        self.next_in_fragment = 0;
        self.body.clear();
        self.body_start = 0;
        self.next_in_table = self.table.partition_point(|p| p.start < position);
        if let Some(place) = self.table.get(self.next_in_table) {
            self.sync_point = place.start;
            return Ok(place.start < end);
        }
        if !self.fragmented || !self.find_fragment(input, end)? {
            return Ok(false);
        }
        self.sync_point = self.raw.position();
        Ok(true)
    }

    /// Loads the next frame of the track. Returns false at the end.
    fn load_frame(&mut self, input: &mut impl Read) -> io::Result<bool> {
        loop {
            let (list, next) = if self.next_in_table < self.table.len() {
                (&self.table, &mut self.next_in_table)
            } else {
                (&self.fragment, &mut self.next_in_fragment)
            };
            if let Some(&Place { start, len }) = list.get(*next) {
                self.body.clear();
                self.body_start = 0;
                let position = self.raw.position();
                if start < position || len > MAX_FRAME_LEN {
                    *next += 1;
                    self.body.push(0);
                    return Ok(true);
                }
                self.raw.skip(start - position);
                if !self.raw.fill(input, len as usize)? {
                    return Ok(false);
                }
                *next += 1;
                self.body.extend(&self.raw.available()[..len as usize]);
                self.raw.skip(len);
                return Ok(true);
            }
            if !self.fragmented || !self.find_fragment(input, u64::MAX)? {
                return Ok(false);
            }
            let header = Header::parse(self.raw.available());
            let Some((header, size)) = header.and_then(|h| Some((h.len, h.size?))) else {
                self.raw.skip(1);
                continue;
            };
            if size > MAX_LEN || !self.raw.fill(input, size as usize)? {
                self.raw.skip(1);
                continue;
            }
            let body = &self.raw.available()[header..size as usize];
            self.fragment = self.read_fragment(body, self.raw.position());
            self.next_in_fragment = 0;
            self.raw.skip(size);
        }
    }

    /// Goes to the next `moof` box that starts before `end`. It is found by its
    /// name and that of the box inside it, wherever the input is.
    fn find_fragment(&mut self, input: &mut impl Read, end: u64) -> io::Result<bool> {
        loop {
            let complete = self.raw.fill(input, MAX_HEADER_LEN)?;
            if !complete || self.raw.position() >= end {
                return Ok(false);
            }
            let data = self.raw.available();
            let is_start = |w: &[u8]| &w[4..8] == b"moof" && &w[12..] == b"mfhd";
            match data.windows(MAX_HEADER_LEN).position(is_start) {
                Some(0) => return Ok(true),
                Some(n) => self.raw.skip(n as u64),
                None => self.raw.skip((data.len() - MAX_HEADER_LEN + 1) as u64),
            }
        }
    }

    /// Lists the frames of a `moof` box that starts at `start`.
    fn read_fragment(&self, body: &[u8], start: u64) -> Vec<Place> {
        let mut places = Vec::new();
        // Without other information, data follows that of the previous track.
        let mut end = start;
        for (_, part) in children(body).filter(|c| &c.0 == b"traf") {
            if self.read_part(part, start, &mut end, &mut places).is_none() {
                break;
            }
        }
        places
    }

    /// Reads a `traf` box. Returns `None` if it makes no sense.
    fn read_part(
        &self,
        part: &[u8],
        fragment_start: u64,
        end: &mut u64,
        places: &mut Vec<Place>,
    ) -> Option<()> {
        let mut f = Fields(find(part, &[b"tfhd"])?);
        let flags = f.u32()?;
        let track = f.u32()?;
        let base = if flags & 1 != 0 {
            f.u64()?
        } else if flags & 0x2_0000 != 0 {
            fragment_start
        } else {
            *end
        };
        f.optional(flags, 2)?;
        f.optional(flags, 8)?;
        let default = self.default_sizes.iter().find(|d| d.0 == track).map(|d| d.1);
        let default = f.optional(flags, 0x10)?.or(default);

        let mut position = base;
        for (_, run) in children(part).filter(|c| &c.0 == b"trun") {
            let mut f = Fields(run);
            let flags = f.u32()?;
            let count = f.u32()?;
            if let Some(offset) = f.optional(flags, 1)? {
                position = base.checked_add_signed(i64::from(offset as i32))?;
            }
            f.optional(flags, 4)?;
            if flags & 0xF00 == 0 {
                if track != self.track {
                    let len = u64::from(default?) * u64::from(count);
                    position = position.checked_add(len)?;
                    continue;
                }
                if places.len() + count as usize > MAX_SAME_SIZE {
                    return None;
                }
            }
            for _ in 0..count {
                f.optional(flags, 0x100)?;
                let len = u64::from(f.optional(flags, 0x200)?.or(default)?);
                f.optional(flags, 0x400)?;
                f.optional(flags, 0x800)?;
                if track == self.track {
                    places.push(Place { start: position, len });
                }
                position = position.checked_add(len)?;
            }
        }
        *end = position;
        Some(())
    }
}

/// How the value of a tag is stored.
enum Value {
    Text,
    Number,
    /// A number and a total, and the name for the total.
    Pair(&'static str),
}

/// Reads the tags of the whole file.
fn read_tags(movie: &[u8]) -> Tags {
    let mut tags = Tags::default();
    let meta = find(movie, &[b"udta", b"meta"]).or_else(|| find(movie, &[b"meta"]));
    // QuickTime does without the four bytes for a version and flags.
    let meta = meta.map(|m| if m.get(4..8) == Some(b"hdlr") { m } else { &m[m.len().min(4)..] });
    let Some(meta) = meta else { return tags };
    let names = find(meta, &[b"keys"]).and_then(|k| k.get(8..)).unwrap_or_default();
    let names: Vec<_> = children(names).map(|(_, name)| String::from_utf8_lossy(name)).collect();

    for (id, item) in children(find(meta, &[b"ilst"]).unwrap_or_default()) {
        let own_name;
        let (name, kind) = match &id {
            b"\xA9nam" => ("TITLE", Value::Text),
            b"\xA9ART" => ("ARTIST", Value::Text),
            b"\xA9alb" => ("ALBUM", Value::Text),
            b"aART" => ("ALBUMARTIST", Value::Text),
            b"\xA9day" => ("DATE", Value::Text),
            b"\xA9gen" => ("GENRE", Value::Text),
            b"\xA9wrt" => ("COMPOSER", Value::Text),
            b"\xA9cmt" => ("COMMENT", Value::Text),
            b"\xA9grp" => ("GROUPING", Value::Text),
            b"\xA9lyr" => ("LYRICS", Value::Text),
            b"\xA9too" => ("ENCODER", Value::Text),
            b"\xA9trk" => ("TRACKNUMBER", Value::Text),
            b"cprt" => ("COPYRIGHT", Value::Text),
            b"desc" => ("DESCRIPTION", Value::Text),
            b"tmpo" => ("BPM", Value::Number),
            b"cpil" => ("COMPILATION", Value::Number),
            b"trkn" => ("TRACKNUMBER", Value::Pair("TRACKTOTAL")),
            b"disk" => ("DISCNUMBER", Value::Pair("DISCTOTAL")),
            b"----" => match find(item, &[b"name"]).and_then(|n| n.get(4..)) {
                Some(name) => {
                    own_name = String::from_utf8_lossy(name);
                    (&own_name[..], Value::Text)
                }
                None => continue,
            },
            // The number of a name in the other list, starting at 1.
            _ => {
                match (u32::from_be_bytes(id) as usize).checked_sub(1).and_then(|i| names.get(i)) {
                    Some(name) => (name.trim_start_matches("com.apple.quicktime."), Value::Text),
                    None => continue,
                }
            }
        };
        for (_, data) in children(item).filter(|c| &c.0 == b"data") {
            // In front of the value are its type and a language.
            let (Some(1 | 0 | 21), Some(value)) = (Fields(data).u32(), data.get(8..)) else {
                continue;
            };
            let number = |bytes: &[u8]| bytes.iter().fold(0, |n: u64, &b| n << 8 | u64::from(b));
            match kind {
                Value::Text => tags.push(name, &String::from_utf8_lossy(value)),
                Value::Number => tags.push(name, &number(value).to_string()),
                Value::Pair(total) => {
                    for (name, bytes) in [(name, value.get(2..4)), (total, value.get(4..6))] {
                        let number = bytes.map_or(0, number);
                        if number != 0 {
                            tags.push(name, &number.to_string());
                        }
                    }
                }
            }
        }
    }
    tags
}

fn track_number(track: &[u8]) -> Option<u32> {
    let header = find(track, &[b"tkhd"])?;
    // Version 1 has longer times in front of it.
    Fields(header.get(if *header.first()? == 1 { 20 } else { 12 }..)?).u32()
}

/// Returns the metadata blocks in a sample entry.
fn flac_header(entry: &[u8]) -> Option<&[u8]> {
    // QuickTime has longer versions of the entry.
    let len = match entry.get(8..10)? {
        [0, 1] => 28 + 16,
        [0, 2] => 28 + 36,
        _ => 28,
    };
    find(entry.get(len..)?, &[b"dfLa"])?.get(4..)
}

/// Combines the tables of a track to a list of its frames.
fn read_table(tables: &[u8]) -> Option<Vec<Place>> {
    let mut f = Fields(find(tables, &[b"stsz"])?.get(4..)?);
    let same_size = f.u32()?;
    let count = f.u32()? as usize;
    let mut sizes = f.0.chunks_exact(4).map(|s| u32::from_be_bytes([s[0], s[1], s[2], s[3]]));
    if same_size == 0 && sizes.len() < count || same_size != 0 && count > MAX_SAME_SIZE {
        return None;
    }

    let (offsets, width) = match find(tables, &[b"stco"]) {
        Some(offsets) => (offsets, 4),
        None => (find(tables, &[b"co64"])?, 8),
    };
    let offsets = offsets.get(8..)?.chunks_exact(width);
    let offsets = offsets.map(|o| o.iter().fold(0, |n, &b| n << 8 | u64::from(b)));

    // Each entry tells how many frames are in a chunk, from the chunk with the
    // given number on, which starts at 1.
    let mut chunks = find(tables, &[b"stsc"])?.get(8..)?.chunks_exact(12).map(|e| {
        let mut f = Fields(e);
        Some((f.u32()?, f.u32()?))
    });
    let mut next = chunks.next().flatten();
    let mut per_chunk = 0;
    let mut places = Vec::with_capacity(count);
    for (number, mut start) in (1..).zip(offsets) {
        while let Some((_, frames)) = next.filter(|n| n.0 <= number) {
            per_chunk = frames;
            next = chunks.next().flatten();
        }
        for _ in 0..per_chunk {
            if places.len() == count {
                break;
            }
            let len = if same_size != 0 { same_size } else { sizes.next()? }.into();
            places.push(Place { start, len });
            start = start.checked_add(len)?;
        }
    }
    (places.len() == count).then_some(places)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container::testing::{check, noise, packets, tags, title, MONO, STEREO};
    use crate::reader::FlacReader;
    use crate::writer::AudioFormat;
    use std::io::Cursor;

    /// How to write a file.
    #[derive(Clone, Copy)]
    struct Layout {
        /// Put the index behind the audio.
        index_at_end: bool,
        /// Use the forms with 64-bit numbers.
        long: bool,
        /// Put all but the first ten frames into fragments, with positions
        /// given in one of three ways.
        fragments: Option<u8>,
    }

    fn layouts() -> impl Iterator<Item = Layout> + Clone {
        (0..16u8).map(|i| Layout {
            index_at_end: i & 1 != 0,
            long: i & 2 != 0,
            fragments: (i / 4).checked_sub(1),
        })
    }

    fn boxed(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
        [&(body.len() as u32 + 8).to_be_bytes(), &name[..], body].concat()
    }

    fn numbers(numbers: &[u32]) -> Vec<u8> {
        numbers.iter().flat_map(|n| n.to_be_bytes()).collect()
    }

    /// A track whose chunks start at `offsets` and hold up to three frames.
    fn track(
        number: u32,
        codec: &[u8; 4],
        header: &[u8],
        frames: &[Vec<u8>],
        offsets: &[u64],
        long: bool,
    ) -> Vec<u8> {
        let mut entry = vec![0; 28];
        entry.extend(boxed(b"free", b"something"));
        entry.extend(boxed(b"dfLa", &[&[0; 4], header].concat()));
        let entries = [numbers(&[0, 1]), boxed(codec, &entry)].concat();
        let mut sizes = vec![0, 0, frames.len() as u32];
        sizes.extend(frames.iter().map(|f| f.len() as u32));
        let count = offsets.len() as u32;
        // The last chunk may have fewer frames.
        let last = frames.len() as u32 - 3 * count.saturating_sub(1);
        let chunks = numbers(&[0, 2, 1, 3, 1, count, last, 1]);
        let chunks = if count > 1 { chunks } else { numbers(&[0, 1, 1, last, 1]) };
        let offsets: Vec<u8> = if long {
            offsets.iter().flat_map(|o| o.to_be_bytes()).collect()
        } else {
            offsets.iter().flat_map(|&o| (o as u32).to_be_bytes()).collect()
        };
        let tables = [
            boxed(b"stsd", &entries),
            boxed(b"stsc", &chunks),
            boxed(b"stsz", &numbers(&sizes)),
            boxed(if long { b"co64" } else { b"stco" }, &[numbers(&[0, count]), offsets].concat()),
        ];
        let id = if long { vec![1 << 24, 0, 0, 0, 0, number] } else { vec![0, 0, 0, number] };
        let media = boxed(b"minf", &boxed(b"stbl", &tables.concat()));
        boxed(b"trak", &[boxed(b"tkhd", &numbers(&id)), boxed(b"mdia", &media)].concat())
    }

    fn fragment(start: u64, frames: &[Vec<u8>], form: u8) -> Vec<u8> {
        let other = vec![0xFF; 500];
        let same = frames.iter().all(|f| f.len() == frames[0].len());
        let build = |data: u32| {
            // Another track comes first, with frames of a default size.
            let offset = if form == 0 { start as u32 + data } else { data };
            let run = numbers(&[1, 5, offset]);
            let head = match form {
                0 => numbers(&[1, 7, 0, 0]),
                1 => numbers(&[0x2_0000, 7]),
                _ => numbers(&[0, 7]),
            };
            let first = [boxed(b"tfhd", &head), boxed(b"trun", &run)].concat();
            let (head, run) = if form == 2 {
                // Follows the data of the other track.
                (numbers(&[0, 2]), vec![0x700, frames.len() as u32])
            } else if form == 1 && same {
                let size = frames[0].len() as u32;
                let run = vec![1, frames.len() as u32, data + 500];
                (numbers(&[0x2_0038, 2, 1024, size, 0]), run)
            } else {
                let head = if form == 0 { vec![1, 2, 0, 0] } else { vec![0x2_0000, 2] };
                (numbers(&head), vec![0x705, frames.len() as u32, offset + 500, 0])
            };
            let mut run = run;
            if run[0] & 0x700 != 0 {
                run.extend(frames.iter().flat_map(|f| [1024, f.len() as u32, 0]));
            }
            let second = [boxed(b"tfhd", &head), boxed(b"trun", &numbers(&run))].concat();
            let parts = [boxed(b"traf", &first), boxed(b"traf", &second)].concat();
            boxed(b"moof", &[boxed(b"mfhd", &[0; 8]), parts].concat())
        };
        let len = build(0).len() as u32;
        [build(len + 8), boxed(b"mdat", &[other, frames.concat()].concat())].concat()
    }

    fn file(format: AudioFormat, samples: &[i32], name: &str, layout: Layout) -> Vec<u8> {
        let mut packets = packets(format, samples, name);
        let frames = packets.split_off(3);
        let header = [&packets[0][13..], &packets[1], &packets[2]].concat();
        let (listed, rest) =
            frames.split_at(if layout.fragments.is_some() { 10 } else { frames.len() });

        // Video goes between the chunks.
        let video = vec![0xFF; 3000];
        let mut data = Vec::new();
        let mut offsets = Vec::new();
        for chunk in listed.chunks(3) {
            data.extend(&video);
            offsets.push(data.len() as u64);
            data.extend(chunk.concat());
        }
        let index = |shift: u64| {
            let offsets: Vec<_> = offsets.iter().map(|o| o + shift).collect();
            let mut movie = track(1, b"avc1", &[], &[vec![0; 9]], &[shift], layout.long);
            for number in [2, 3] {
                movie.extend(track(number, b"fLaC", &header, listed, &offsets, layout.long));
            }
            if layout.fragments.is_some() {
                let defaults = [7, 2].map(|id| boxed(b"trex", &numbers(&[0, id, 1, 0, 100, 0])));
                movie.extend(boxed(b"mvex", &defaults.concat()));
            }
            boxed(b"moov", &movie)
        };
        let mut file = boxed(b"ftyp", b"isom\0\0\0\0");
        let mut data_box = numbers(&[1]);
        data_box.extend(b"mdat");
        data_box.extend((data.len() as u64 + 16).to_be_bytes());
        data_box.extend(data);
        if layout.index_at_end {
            let index = index(file.len() as u64 + 16);
            file.extend(data_box);
            file.extend(index);
        } else {
            let index = index((file.len() + index(0).len()) as u64 + 16);
            file.extend(index);
            file.extend(data_box);
        }
        for frames in rest.chunks(7) {
            let fragment = fragment(file.len() as u64, frames, layout.fragments.unwrap_or(0));
            file.extend(fragment);
        }
        file
    }

    #[test]
    fn every_layout() {
        let samples = noise(2 * 40_500, 16);
        for layout in layouts() {
            let file = file(STEREO, &samples, "Whiplash", layout);
            let mut reader = FlacReader::new_seekable(Cursor::new(&file)).unwrap();
            assert_eq!(title(&reader), "Whiplash");
            assert_eq!(reader.stream_info().total_samples, Some(40_500));
            assert_eq!(check(&mut reader, &samples), (samples.len(), 0));
            assert_eq!(reader.md5_matches(), Some(true));

            let reader = FlacReader::new(&file[..]);
            if layout.index_at_end {
                assert!(matches!(reader.err(), Some(Error::Unsupported(_))));
            } else {
                let mut reader = reader.unwrap();
                assert_eq!(check(&mut reader, &samples), (samples.len(), 0));
                assert_eq!(reader.md5_matches(), Some(true));
                assert!(!reader.next_stream().unwrap());
            }
        }
    }

    #[test]
    fn seeking() {
        let samples = noise(60_000, 14);
        for layout in layouts() {
            // Positions of the first form count from the start of the file, but
            // that need not be the start of the input.
            let file = file(MONO, &samples, "Moonforge", layout);
            let mut input = Cursor::new([b"junk".to_vec(), file].concat());
            input.set_position(4);
            let mut reader = FlacReader::new_seekable(input).unwrap();
            for target in (0..60_000).step_by(3083).chain([0, 59_999, 1023, 1024, 10_240]) {
                assert_eq!(reader.seek(target as u64).unwrap(), target as u64);
                let mut out = Vec::new();
                for _ in 0..3 {
                    let Some(frame) = reader.next_frame().unwrap() else { break };
                    frame.append_interleaved(&mut out);
                }
                assert!(!out.is_empty() && out == samples[target..][..out.len()]);
            }
            assert_eq!(reader.seek(u64::MAX).unwrap(), 60_000);
        }
    }

    #[test]
    fn missing_end() {
        let samples = noise(2 * 40_500, 16);
        for layout in layouts().filter(|l| !l.index_at_end) {
            let mut file = file(STEREO, &samples, "Whiplash", layout);
            file.truncate(file.len() - 10_000);
            let mut reader = FlacReader::new(&file[..]).unwrap();
            let (len, errors) = check(&mut reader, &samples);
            assert_eq!(errors, 1);
            assert!(len < samples.len() && len >= samples.len() - 2 * 10 * 1024);
        }
    }

    #[test]
    fn any_damage_and_any_truncation() {
        let samples = noise(2 * 20_000, 16);
        for (i, layout) in layouts().cycle().take(1600).enumerate() {
            let mut file = file(STEREO, &samples, "Whiplash", layout);
            // Anywhere, or in the index or the fragments.
            let names = [&b"stsd"[..], b"stsz", b"stsc", b"stco", b"co64", b"tfhd", b"trun"];
            let name = names[i / 16 % 7];
            let table = file.windows(4).position(|w| w == name).unwrap_or(0);
            let position = if i % 3 == 0 { i * 99_991 % file.len() } else { table + i % 37 };
            file[position] ^= 1 << (i % 8);
            file.truncate(if i % 5 == 0 { i * 7919 % file.len() } else { file.len() });
            if let Ok(mut reader) = FlacReader::new_seekable(Cursor::new(&file)) {
                while !matches!(reader.next_frame(), Ok(None)) {}
                reader.seek(i as u64 * 12).unwrap();
                while !matches!(reader.next_frame(), Ok(None)) {}
            }
        }
    }

    #[test]
    fn frames_of_the_same_size() {
        let table = |size, count| {
            let tables = [
                boxed(b"stsz", &numbers(&[0, size, count])),
                boxed(b"stsc", &numbers(&[0, 1, 1, 2, 1])),
                boxed(b"stco", &numbers(&[0, 2, 100, 500])),
            ];
            read_table(&tables.concat())
        };
        let places = [100, 107, 500].map(|start| Place { start, len: 7 });
        assert_eq!(table(7, 3).unwrap(), places);
        // More than the chunks hold, and more than makes sense.
        assert!(table(7, 5).is_none());
        assert!(table(7, u32::MAX).is_none());
    }

    fn item(name: &[u8; 4], values: &[(u32, &[u8])]) -> Vec<u8> {
        let value = |v: &(u32, &[u8])| boxed(b"data", &[&numbers(&[v.0, 0]), v.1].concat());
        boxed(name, &values.iter().flat_map(value).collect::<Vec<_>>())
    }

    /// Reads the tags in a file whose track has none, or a title.
    fn read(meta: &[u8], own_title: bool) -> Vec<String> {
        let packets = packets(MONO, &noise(1000, 14), "Calypso");
        let mut header = packets[0][13..].to_vec();
        if own_title {
            header = [&header, &packets[1][..], &packets[2]].concat();
        } else {
            // The last block.
            header[0] |= 0x80;
        }
        let track = track(1, b"fLaC", &header, &packets[3..], &[8], false);
        let movie = boxed(b"moov", &[track, boxed(b"udta", &boxed(b"meta", meta))].concat());
        let file = [boxed(b"ftyp", b"isom"), movie].concat();
        let reader = FlacReader::new(&file[..]).unwrap();
        tags(&reader).into_iter().map(String::from).collect()
    }

    #[test]
    fn tags_outside_of_the_track() {
        let own = [
            boxed(b"mean", b"\0\0\0\0com.example"),
            boxed(b"name", b"\0\0\0\0mood"),
            boxed(b"data", b"\0\0\0\x01\0\0\0\0Loud"),
        ];
        let list = [
            item(b"\xA9nam", &[(1, b"Whiplash")]),
            item(b"\xA9ART", &[(1, b"Moonforge"), (1, "Märchen".as_bytes())]),
            item(b"trkn", &[(0, &[0, 0, 0, 3, 0, 12, 0, 0])]),
            item(b"disk", &[(0, &[0, 0, 0, 2, 0, 0])]),
            item(b"tmpo", &[(21, &[0, 140])]),
            item(b"covr", &[(13, &[0xFF; 100])]),
            // Types that are not text, and values that are cut off.
            item(b"\xA9alb", &[(13, b"picture")]),
            boxed(b"\xA9gen", &boxed(b"data", &[0, 0, 0, 1])),
            item(b"trkn", &[(0, &[0])]),
            boxed(b"----", &own.concat()),
        ];
        let handler = boxed(b"hdlr", &[0; 25]);
        let meta = [handler, boxed(b"ilst", &list.concat())].concat();
        let expected = [
            "TITLE=Whiplash",
            "ARTIST=Moonforge",
            "ARTIST=Märchen",
            "TRACKNUMBER=3",
            "TRACKTOTAL=12",
            "DISCNUMBER=2",
            "BPM=140",
            "MOOD=Loud",
        ];
        assert_eq!(read(&[&[0; 4], &meta[..]].concat(), false), expected);
        // As in QuickTime.
        assert_eq!(read(&meta, false), expected);
        // Those of the track itself come first.
        assert_eq!(read(&meta, true), ["TITLE=Calypso"]);

        for i in 0..meta.len() {
            read(&meta[..i], false);
            let mut meta = meta.clone();
            meta[i] ^= 0x81;
            read(&meta, false);
        }
    }

    #[test]
    fn tags_with_a_list_of_names() {
        let names = [boxed(b"mdta", b"title"), boxed(b"mdta", b"com.apple.quicktime.artist")];
        let names = boxed(b"keys", &[numbers(&[0, 2]), names.concat()].concat());
        let list = [
            item(&[0, 0, 0, 1], &[(1, b"Whiplash")]),
            item(&[0, 0, 0, 2], &[(1, b"Moonforge")]),
            item(&[0, 0, 0, 3], &[(1, b"without a name")]),
            item(&[0; 4], &[(1, b"without a name")]),
        ];
        let meta = [vec![0; 4], names, boxed(b"ilst", &list.concat())].concat();
        assert_eq!(read(&meta, false), ["TITLE=Whiplash", "ARTIST=Moonforge"]);
    }

    #[test]
    fn unsupported_tracks() {
        let with = |codec| {
            let track = track(1, codec, b"fLaC", &[vec![0; 9]], &[0], false);
            let file = [boxed(b"ftyp", b"isom"), boxed(b"moov", &track)].concat();
            FlacReader::new(&file[..]).err()
        };
        assert!(matches!(with(b"mp4a"), Some(Error::NotFlac)));
        assert!(matches!(with(b"enca"), Some(Error::Unsupported(_))));
        assert!(matches!(with(b"fLaC"), Some(Error::UnexpectedEnd | Error::Invalid(_))));
    }
}
