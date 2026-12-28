//! Taking a FLAC stream out of an Ogg file (RFC 3533, RFC 9639 section 10.1).
//!
//! Ogg stores packets, here one frame each, on pages. A page can hold many
//! packets, and a packet can span many pages. [`Ogg`] strips all that, so what
//! is left reads like the audio part of a FLAC file.

use std::collections::VecDeque;
use std::io::{self, Read};

use crate::error::{Error, Result};
use crate::metadata::{Blocks, Metadata, StreamInfo};

/// How much is read from the input at once.
const CHUNK: usize = 1 << 16;
/// Size of a page header without the table of segments.
const HEADER_LEN: usize = 27;
/// The largest metadata block with its header.
const MAX_PACKET_LEN: usize = (1 << 24) + 3;

/// The page starts in the middle of a packet.
const CONTINUED: u8 = 1;
/// First page of a stream.
const FIRST: u8 = 2;
/// Last page of a stream.
const LAST: u8 = 4;

const CRC32: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = (i as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            crc = (crc << 1) ^ (if crc >> 31 != 0 { 0x04C1_1DB7 } else { 0 });
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

fn crc32(crc: u32, data: &[u8]) -> u32 {
    data.iter().fold(crc, |crc, &b| (crc << 8) ^ CRC32[((crc >> 24) as u8 ^ b) as usize])
}

/// Header of a page that has passed its checksum.
struct Page {
    /// Distance from the start of the input.
    start: u64,
    flags: u8,
    serial: u32,
    sequence: u32,
    /// Number of segments, whose sizes follow the fixed part of the header.
    segments: usize,
    /// Size of the whole page.
    len: usize,
}

/// Reads one of the streams in an Ogg file.
pub(crate) struct Ogg {
    raw: Vec<u8>,
    /// Start of the unused part of `raw`.
    raw_start: usize,
    /// Distance of that part from the start of the input.
    raw_position: u64,

    /// Which of the streams to read.
    serial: u32,
    /// Number the next page should have, if one was read before.
    expected: Option<u32>,
    /// Whether the last page ended in the middle of a packet.
    open: bool,
    /// Whether pages other than first pages were seen.
    started: bool,
    /// Whether no more pages belong to the stream.
    ended: bool,

    /// Contents of the current page, without what can't be used.
    body: Vec<u8>,
    /// Start of the unused part of `body`.
    body_start: usize,
    /// Where packets end in `body`. Not kept up to date in the audio.
    ends: VecDeque<usize>,
    /// Distance of the current page from the start of the input.
    page_start: u64,
    /// Whether something is missing in front of the current page.
    gap: bool,
    /// Whether the metadata is over, so that `read` is in use.
    in_audio: bool,
    /// The page on which the audio starts.
    audio_page: u64,
}

impl Ogg {
    /// `raw` was read from the input already and starts at `position`.
    pub(crate) fn new(raw: Vec<u8>, position: u64) -> Self {
        Ogg {
            raw,
            raw_start: 0,
            raw_position: position,
            serial: 0,
            expected: None,
            open: false,
            started: false,
            ended: false,
            body: Vec::new(),
            body_start: 0,
            ends: VecDeque::new(),
            page_start: 0,
            gap: false,
            in_audio: false,
            audio_page: 0,
        }
    }

    /// How far the input was read.
    pub(crate) fn input_position(&self) -> u64 {
        self.raw_position + self.available().len() as u64
    }

    /// Distance of the page on which the audio starts from the input's start.
    pub(crate) fn audio_page(&self) -> u64 {
        self.audio_page
    }

    /// Distance of the current page from the input's start.
    pub(crate) fn page_start(&self) -> u64 {
        self.page_start
    }

    /// Goes to the first FLAC stream among those that start here.
    pub(crate) fn open(&mut self, input: &mut impl Read) -> Result<Blocks> {
        match self.find_stream(input, false)? {
            true => self.read_metadata(input),
            false => Err(Error::NotFlac),
        }
    }

    /// Goes to the next FLAC stream that starts after the current one.
    pub(crate) fn open_next(&mut self, input: &mut impl Read) -> Result<Option<Blocks>> {
        match self.find_stream(input, true)? {
            true => self.read_metadata(input).map(Some),
            false => Ok(None),
        }
    }

    /// Looks for the first page of a FLAC stream. Other pages are in the way
    /// only if `skip` is set.
    fn find_stream(&mut self, input: &mut impl Read, skip: bool) -> Result<bool> {
        while let Some(page) = self.next_page(input)? {
            let body = &self.available()[HEADER_LEN + page.segments..page.len];
            if page.flags & FIRST != 0 && body.starts_with(b"\x7FFLAC") {
                self.serial = page.serial;
                self.expected = None;
                self.open = false;
                self.started = false;
                self.ended = false;
                self.in_audio = false;
                self.take_page(&page);
                return Ok(true);
            }
            if page.flags & FIRST == 0 && !skip {
                return Ok(false);
            }
            self.skip_raw(page.len);
        }
        Ok(false)
    }

    /// Reads the packets in front of the audio, which hold a block each.
    fn read_metadata(&mut self, input: &mut impl Read) -> Result<Blocks> {
        let first = self.next_packet(input)?.ok_or(Error::UnexpectedEnd)?;
        // After the signature come the version of the mapping (two bytes), the
        // number of further packets (two bytes), and the start of a FLAC file.
        if first.get(5).is_some_and(|&version| version != 1) {
            return Err(Error::Unsupported("version of the Ogg mapping"));
        }
        if first.get(9..14) != Some(b"fLaC\0") && first.get(9..14) != Some(b"fLaC\x80") {
            return Err(Error::Invalid("Ogg stream does not start with STREAMINFO"));
        }
        let info = StreamInfo::parse(first.get(17..).ok_or(Error::UnexpectedEnd)?)?;
        let mut others = Vec::new();
        // Neither the number of packets nor the mark of the last block is
        // always right, but frames cannot be mistaken for blocks.
        while let Some(mut packet) = self.next_packet(input)? {
            if packet.len() >= 4 {
                let body = packet.split_off(4);
                others.push(Metadata::parse(packet[0] & 0x7F, body));
            }
        }
        self.in_audio = true;
        self.audio_page = self.page_start;
        if self.gap {
            self.body.insert(self.body_start, 0);
        }
        Ok(Blocks { info: Some(info), others, rest: Vec::new() })
    }

    /// Returns the next packet unless it is a frame.
    fn next_packet(&mut self, input: &mut impl Read) -> Result<Option<Vec<u8>>> {
        let mut packet = Vec::new();
        loop {
            let end = self.ends.front().copied();
            let part = &self.body[self.body_start..end.unwrap_or(self.body.len())];
            if packet.is_empty() && part.first() == Some(&0xFF) {
                return Ok(None);
            }
            packet.extend(part);
            self.body_start += part.len();
            if self.ends.pop_front().is_some() {
                return Ok(Some(packet));
            }
            if packet.len() > MAX_PACKET_LEN {
                return Err(Error::Invalid("metadata packet of more than 16 MiB"));
            }
            if !self.load_page(input)? {
                return Ok(None);
            }
            if self.gap {
                packet.clear();
            }
        }
    }

    /// Reads audio. Where pages are missing, there is a zero byte instead,
    /// which can't be the start of a frame and so shows up as damage.
    pub(crate) fn read(&mut self, input: &mut impl Read, out: &mut [u8]) -> io::Result<usize> {
        while self.body_start == self.body.len() {
            if !self.load_page(input)? {
                return Ok(0);
            }
        }
        let len = out.len().min(self.body.len() - self.body_start);
        out[..len].copy_from_slice(&self.body[self.body_start..][..len]);
        self.body_start += len;
        Ok(len)
    }

    /// Goes on at the first page that has the start of a packet, after the
    /// input was moved to `position`. Returns false if there is no such page
    /// before `end`.
    pub(crate) fn sync(
        &mut self,
        input: &mut impl Read,
        position: u64,
        end: u64,
    ) -> io::Result<bool> {
        self.raw.clear();
        self.raw_start = 0;
        self.raw_position = position;
        self.expected = None;
        self.open = false;
        self.started = true;
        self.ended = false;
        self.body.clear();
        self.body_start = 0;
        while let Some(page) = self.next_page(input)? {
            if page.start >= end || page.flags & FIRST != 0 {
                break;
            }
            if page.serial != self.serial {
                self.skip_raw(page.len);
            } else if self.take_page(&page) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Loads the next page of the stream. Returns false at its end.
    fn load_page(&mut self, input: &mut impl Read) -> io::Result<bool> {
        while !self.ended {
            let Some(page) = self.next_page(input)? else { return Ok(false) };
            if page.flags & FIRST != 0 && self.started {
                // Another stream follows, although no page was the last one.
                self.ended = true;
            } else if page.flags & FIRST != 0 || page.serial != self.serial {
                self.started |= page.flags & FIRST == 0;
                self.skip_raw(page.len);
            } else {
                self.started = true;
                self.take_page(&page);
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Makes the page at the start of `raw` the current one. Returns whether
    /// there is anything on it that can be used.
    fn take_page(&mut self, page: &Page) -> bool {
        let raw = &self.raw[self.raw_start..][..page.len];
        let (segments, body) = raw[HEADER_LEN..].split_at(page.segments);
        let continued = page.flags & CONTINUED != 0;
        self.gap = self.expected.is_some_and(|n| n != page.sequence) || self.open && !continued;
        let resumes = continued && self.open && !self.gap;

        // The rest of a packet is useless without its start. A segment with
        // less than 255 bytes ends a packet.
        let unusable = if continued && !resumes {
            segments.iter().position(|&s| s < 255).map_or(segments.len(), |i| i + 1)
        } else {
            0
        };
        let (dropped, segments) = segments.split_at(unusable);
        let skip: usize = dropped.iter().map(|&s| usize::from(s)).sum();

        self.body.clear();
        self.body_start = 0;
        self.ends.clear();
        if self.gap && self.in_audio {
            self.body.push(0);
        }
        let mut end = self.body.len();
        for &segment in segments {
            end += usize::from(segment);
            if segment < 255 {
                self.ends.push_back(end);
            }
        }
        self.body.extend(&body[skip..]);
        self.open = segments.last().map_or(resumes, |&s| s == 255);
        self.expected = Some(page.sequence.wrapping_add(1));
        self.ended = page.flags & LAST != 0;
        self.page_start = page.start;
        let usable = !segments.is_empty();
        self.skip_raw(page.len);
        usable
    }

    /// Finds the next intact page of any stream, without using it up.
    fn next_page(&mut self, input: &mut impl Read) -> io::Result<Option<Page>> {
        while self.fill(input, HEADER_LEN)? {
            let raw = self.available();
            if !raw.starts_with(b"OggS\0") {
                let next = raw[1..].windows(4).position(|w| w == b"OggS");
                self.skip_raw(next.map_or(raw.len() - 3, |n| n + 1));
                continue;
            }
            let segments = usize::from(raw[26]);
            if self.fill(input, HEADER_LEN + segments)? {
                let table = &self.available()[HEADER_LEN..][..segments];
                let len = table.iter().map(|&s| usize::from(s)).sum::<usize>();
                let len = HEADER_LEN + segments + len;
                if self.fill(input, len)? {
                    let raw = &self.available()[..len];
                    let number = |at| u32::from_le_bytes([0, 1, 2, 3].map(|i: usize| raw[at + i]));
                    // The checksum counts as zero in its own computation.
                    let crc = crc32(crc32(crc32(0, &raw[..22]), &[0; 4]), &raw[26..]);
                    if crc == number(22) {
                        return Ok(Some(Page {
                            start: self.raw_position,
                            flags: raw[5],
                            serial: number(14),
                            sequence: number(18),
                            segments,
                            len,
                        }));
                    }
                }
            }
            self.skip_raw(1);
        }
        Ok(None)
    }

    fn available(&self) -> &[u8] {
        &self.raw[self.raw_start..]
    }

    fn skip_raw(&mut self, len: usize) {
        self.raw_start += len;
        self.raw_position += len as u64;
    }

    /// Makes sure that `len` bytes are available. Returns false if the input
    /// ends before that.
    fn fill(&mut self, input: &mut impl Read, len: usize) -> io::Result<bool> {
        if self.available().len() < len {
            self.raw.drain(..self.raw_start);
            self.raw_start = 0;
        }
        while self.available().len() < len {
            let old = self.raw.len();
            self.raw.resize(old + CHUNK, 0);
            let result = input.read(&mut self.raw[old..]);
            self.raw.truncate(old + *result.as_ref().unwrap_or(&0));
            match result {
                Ok(0) => return Ok(false),
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{decode_frame, Frame, FrameHeader};
    use crate::metadata::VorbisComment;
    use crate::reader::FlacReader;
    use crate::writer::{AudioFormat, EncoderOptions, FlacWriter};
    use std::io::Cursor;

    const STEREO: AudioFormat =
        AudioFormat { sample_rate: 44100, channels: 2, bits_per_sample: 16 };
    /// A depth that frames can only take from STREAMINFO.
    const MONO: AudioFormat = AudioFormat { sample_rate: 48000, channels: 1, bits_per_sample: 14 };

    fn noise(len: usize, bits: u32) -> Vec<i32> {
        let mut state = 1u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state as i32 >> (32 - bits)
        };
        (0..len).map(|_| next()).collect()
    }

    /// The packets of a stream: a header, blocks of metadata, and frames.
    fn packets(format: AudioFormat, samples: &[i32], title: &str) -> Vec<Vec<u8>> {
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

    /// Puts packets on pages of at most `segments` segments.
    fn pages(packets: &[Vec<u8>], serial: u32, segments: usize) -> Vec<Vec<u8>> {
        let mut pages = Vec::new();
        let (mut table, mut body) = (Vec::new(), Vec::new());
        let mut flags = FIRST;
        let mut finish = |table: &mut Vec<u8>, body: &mut Vec<u8>, flags: u8| {
            let mut page = b"OggS\0".to_vec();
            page.push(flags);
            page.extend([0; 8]);
            page.extend(serial.to_le_bytes());
            page.extend((pages.len() as u32).to_le_bytes());
            page.extend([0; 4]);
            page.push(table.len() as u8);
            page.append(table);
            page.append(body);
            let crc = crc32(0, &page);
            page[22..26].copy_from_slice(&crc.to_le_bytes());
            pages.push(page);
        };
        for (i, packet) in packets.iter().enumerate() {
            for start in (0..=packet.len()).step_by(255) {
                let part = &packet[start..packet.len().min(start + 255)];
                table.push(part.len() as u8);
                body.extend(part);
                if part.len() == 255 && table.len() == segments {
                    finish(&mut table, &mut body, flags);
                    flags = CONTINUED;
                }
            }
            // The header and the metadata end their pages.
            let last = i + 1 == packets.len();
            if last || packets[i + 1][0] != 0xFF || packet[0] != 0xFF || table.len() == segments {
                finish(&mut table, &mut body, if last { flags | LAST } else { flags });
                flags = 0;
            }
        }
        pages
    }

    fn title<R: Read>(reader: &FlacReader<R>) -> String {
        let Metadata::VorbisComment(tags) = &reader.metadata()[0] else { panic!() };
        tags.get("title").unwrap().into()
    }

    /// Decodes the current stream. Every frame has to be right. Returns the
    /// numbers of samples and errors.
    fn check<R: Read>(reader: &mut FlacReader<R>, samples: &[i32]) -> (usize, usize) {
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

    #[test]
    fn known_checksum() {
        // Published check value of CRC-32/MPEG-2 without its start value.
        assert_eq!(crc32(0xFFFF_FFFF, b"123456789"), 0x0376_E6E7);
    }

    #[test]
    fn pages_of_every_size() {
        let samples = noise(2 * 30_500, 16);
        let packets = packets(STEREO, &samples, "Whiplash");
        for segments in [1, 2, 3, 16, 17, 100, 255] {
            let file = pages(&packets, 7, segments).concat();
            let mut reader = FlacReader::new(&file[..]).unwrap();
            assert_eq!(title(&reader), "Whiplash");
            assert_eq!(reader.metadata()[1..], [Metadata::Padding(70_000)]);
            assert_eq!(reader.stream_info().total_samples, Some(30_500));
            assert_eq!(check(&mut reader, &samples), (samples.len(), 0));
            assert_eq!(reader.md5_matches(), Some(true));
            assert!(!reader.next_stream().unwrap());
        }
    }

    #[test]
    fn packets_that_fill_their_segments() {
        // The packet ends with an empty segment, here on a page of its own.
        let mut packets = packets(STEREO, &noise(5000, 16), "Whiplash");
        packets[2] = [vec![1, 0, 0, 251], vec![0; 251]].concat();
        let file = pages(&packets, 7, 1).concat();
        let mut reader = FlacReader::new(&file[..]).unwrap();
        assert_eq!(reader.metadata()[1..], [Metadata::Padding(251)]);
        assert_eq!(check(&mut reader, &noise(5000, 16)), (5000, 0));
    }

    /// Two streams at once, then a third one in another format.
    fn mixed_file() -> [Vec<i32>; 2] {
        [noise(2 * 100_000, 16), noise(90_000, 14)]
    }

    fn mix(samples: &[Vec<i32>; 2]) -> Vec<u8> {
        let first = pages(&packets(STEREO, &samples[0], "Whiplash"), 7, 20);
        let mut other = pages(&packets(STEREO, &noise(100_000, 16), "Calypso"), 8, 9);
        other[0][29] = b'x'; // No longer FLAC.
        let crc = {
            other[0][22..26].fill(0);
            crc32(0, &other[0])
        };
        other[0][22..26].copy_from_slice(&crc.to_le_bytes());
        let mut file = Vec::new();
        for i in 0..first.len().max(other.len()) {
            file.extend(other.get(i).into_iter().flatten());
            file.extend(first.get(i).into_iter().flatten());
        }
        file.extend(pages(&packets(MONO, &samples[1], "Moonforge"), 9, 255).concat());
        file
    }

    #[test]
    fn mixed_and_chained_streams() {
        let samples = mixed_file();
        let file = mix(&samples);
        let mut reader = FlacReader::new(&file[..]).unwrap();
        assert_eq!(check(&mut reader, &samples[0]), (samples[0].len(), 0));
        assert_eq!(reader.md5_matches(), Some(true));
        assert!(reader.next_stream().unwrap());
        assert_eq!(title(&reader), "Moonforge");
        assert_eq!(reader.stream_info().bits_per_sample, 14);
        assert_eq!(check(&mut reader, &samples[1]), (samples[1].len(), 0));
        assert_eq!(reader.md5_matches(), Some(true));
        assert!(!reader.next_stream().unwrap());
        assert!(reader.next_frame().unwrap().is_none());

        // Without decoding the first one.
        let mut reader = FlacReader::new(&file[..]).unwrap();
        assert!(reader.next_stream().unwrap());
        assert_eq!(check(&mut reader, &samples[1]), (samples[1].len(), 0));
    }

    #[test]
    fn seeking() {
        let samples = mixed_file();
        // The stream does not have to start where the input starts.
        let mut input = Cursor::new([b"junk".to_vec(), mix(&samples)].concat());
        input.set_position(4);
        let mut reader = FlacReader::new(input).unwrap();
        for (samples, channels) in samples.iter().zip([2, 1]) {
            let len = samples.len() / channels;
            for target in (0..len).step_by(3083).chain([0, len - 1, 1023, 1024]) {
                assert_eq!(reader.seek(target as u64).unwrap(), target as u64);
                let mut out = Vec::new();
                for _ in 0..3 {
                    let Some(frame) = reader.next_frame().unwrap() else { break };
                    frame.append_interleaved(&mut out);
                }
                assert!(!out.is_empty() && out == samples[target * channels..][..out.len()]);
            }
            assert_eq!(reader.seek(u64::MAX).unwrap(), len as u64);
            assert_eq!(reader.next_stream().unwrap(), channels == 2);
        }
    }

    #[test]
    fn damage_is_reported_once() {
        let samples = noise(2 * 30_500, 16);
        let pages = pages(&packets(STEREO, &samples, "Whiplash"), 7, 40);
        let is_audio = |page: &Vec<u8>| page[HEADER_LEN + usize::from(page[26])] == 0xFF;
        let audio = pages.iter().position(is_audio).unwrap();
        assert!(pages.len() > audio + 8);
        for missing in audio..pages.len() {
            // A page that is damaged, and one that is not there at all.
            let mut damaged = pages.clone();
            damaged[missing][50] ^= 1;
            let mut without = pages.clone();
            without.remove(missing);
            for file in [damaged.concat(), without.concat()] {
                let mut reader = FlacReader::new(Cursor::new(&file)).unwrap();
                let (len, errors) = check(&mut reader, &samples);
                assert_eq!(errors, 1, "{missing}");
                assert!(len >= samples.len() - 2 * 5 * 1024 && len < samples.len());
                assert_eq!(reader.md5_matches(), None);
                for target in (0..30_500).step_by(1000) {
                    let position = reader.seek(target).unwrap();
                    let end = 30_500 - 5 * 1024;
                    let lost = position < target && position >= end;
                    assert!(
                        lost || (target..=target + 5 * 1024).contains(&position),
                        "{missing}/{} {target} {position}",
                        pages.len()
                    );
                }
            }
        }
    }

    #[test]
    fn any_damage_and_any_truncation() {
        let samples = noise(2 * 20_000, 16);
        let file = pages(&packets(STEREO, &samples, "Whiplash"), 7, 30).concat();
        for i in 0..400 {
            let mut damaged = file.clone();
            damaged[i * 997 % file.len()] ^= 1 << (i % 8);
            damaged.truncate(if i % 2 == 0 { file.len() } else { i * 7919 % file.len() });
            if let Ok(mut reader) = FlacReader::new(Cursor::new(&damaged)) {
                check(&mut reader, &samples);
                reader.seek(i as u64 * 40).unwrap();
                let _ = check(&mut reader, &samples);
            }
        }
    }

    #[test]
    fn other_contents_are_not_flac() {
        let file = pages(&[b"\x01vorbis".to_vec(), vec![3; 100]], 7, 255).concat();
        assert!(matches!(FlacReader::new(&file[..]).err(), Some(Error::NotFlac)));
    }
}
