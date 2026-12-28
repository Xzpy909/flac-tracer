//! FLAC files that were joined end to end have to be decoded one by one.

mod common;

use common::music;
use flac_tracer::{encode, AudioFormat, EncoderOptions, Error, FlacReader, FrameDecoder};
use std::cell::Cell;
use std::io::{Cursor, Read, Seek};

const STEREO: AudioFormat = AudioFormat { sample_rate: 44100, channels: 2, bits_per_sample: 16 };
const MONO: AudioFormat = AudioFormat { sample_rate: 96000, channels: 1, bits_per_sample: 24 };

/// A file, and its samples and format.
struct Part {
    file: Vec<u8>,
    samples: Vec<i32>,
    format: AudioFormat,
}

fn part(format: AudioFormat, len: usize) -> Part {
    let samples = music(format.channels, format.bits_per_sample, len);
    Part { file: encode(format, EncoderOptions::FAST, &samples).unwrap(), samples, format }
}

fn joined(parts: &[Part]) -> Vec<u8> {
    parts.iter().flat_map(|p| p.file.clone()).collect()
}

/// Decodes the rest of the current stream. Returns the samples and errors.
fn decode<R: Read>(reader: &mut FlacReader<R>) -> (Vec<i32>, Vec<Error>) {
    let (mut samples, mut errors) = (Vec::new(), Vec::new());
    loop {
        match reader.next_frame() {
            Ok(Some(frame)) => frame.append_interleaved(&mut samples),
            Ok(None) => return (samples, errors),
            Err(e) => errors.push(e),
        }
    }
}

fn check_all<R: Read>(reader: &mut FlacReader<R>, parts: &[Part]) {
    for (i, part) in parts.iter().enumerate() {
        assert_eq!(reader.stream_info().sample_rate, part.format.sample_rate);
        let (samples, errors) = decode(reader);
        assert!(errors.is_empty(), "{errors:?}");
        assert!(samples == part.samples);
        assert_eq!(reader.next_stream().unwrap(), i + 1 < parts.len());
    }
    assert!(!reader.next_stream().unwrap());
    assert!(reader.next_frame().unwrap().is_none());
}

fn check_seeks<R: Read + Seek>(reader: &mut FlacReader<R>, part: &Part) {
    let channels = part.format.channels as usize;
    let len = part.samples.len() / channels;
    for target in (0..len).step_by(len / 23).chain([len - 1, 0]) {
        assert_eq!(reader.seek(target as u64).unwrap(), target as u64);
        let mut out = Vec::new();
        reader.next_frame().unwrap().unwrap().append_interleaved(&mut out);
        assert!(out == part.samples[target * channels..][..out.len()], "at {target}");
    }
    assert_eq!(reader.seek(u64::MAX).unwrap(), len as u64);
}

#[test]
fn one_after_the_other() {
    let parts = [part(STEREO, 50_000), part(MONO, 30_000), part(STEREO, 20_000)];
    let mut reader = FlacReader::new(Cursor::new(joined(&parts))).unwrap();
    for (i, part) in parts.iter().enumerate() {
        assert!(decode(&mut reader).0 == part.samples);
        assert_eq!(reader.md5_matches(), Some(true));
        assert_eq!(reader.next_stream().unwrap(), i < 2);
    }

    // From the middle of a stream, and without decoding any of it.
    let mut reader = FlacReader::new(Cursor::new(joined(&parts))).unwrap();
    reader.next_frame().unwrap();
    assert!(reader.next_stream().unwrap());
    assert!(reader.next_stream().unwrap());
    check_all(&mut reader, &parts[2..]);
}

#[test]
fn with_tags_or_an_unknown_length() {
    let mut parts = [part(STEREO, 50_000), part(MONO, 30_000)];
    let id3v2 = [&b"ID3\x04\0\0\0\0\x01\0"[..], &[0; 128]].concat();
    let id3v1 = [&b"TAG"[..], &[b' '; 125]].concat();
    let file = [&parts[0].file[..], &id3v1, &id3v2, &parts[1].file].concat();
    check_all(&mut FlacReader::new(&file[..]).unwrap(), &parts);

    for part in &mut parts {
        // The number of samples is in the last 36 of these bits.
        part.file[21] &= 0xF0;
        part.file[22..26].fill(0);
    }
    let file = joined(&parts);
    check_all(&mut FlacReader::new(&file[..]).unwrap(), &parts);
    let mut reader = FlacReader::new(Cursor::new(file)).unwrap();
    check_seeks(&mut reader, &parts[0]);
    assert!(reader.next_stream().unwrap());
    check_seeks(&mut reader, &parts[1]);
}

#[test]
fn seeking_stays_in_the_current_file() {
    // Long enough to go without reading everything, or not. Streams of the same
    // length cannot be told apart by their last frame.
    for lens in [[600_000, 600_000, 600_000], [900_000, 300_000, 700_000], [20_000, 9000, 50_000]] {
        let parts = lens.map(|len| part(STEREO, len));
        let mut input = Cursor::new([b"junk".to_vec(), joined(&parts)].concat());
        input.set_position(4);
        let mut reader = FlacReader::new_seekable(input).unwrap();
        for (i, part) in parts.iter().enumerate() {
            check_seeks(&mut reader, part);
            assert_eq!(reader.next_stream().unwrap(), i < 2);
        }
    }
}

#[test]
fn damage_at_the_seam() {
    let parts = [part(STEREO, 50_000), part(STEREO, 30_000)];
    let seam = parts[0].file.len();

    // The last frame is damaged, or the end of the first file is missing.
    let mut damaged = joined(&parts);
    damaged[seam - 100] ^= 1;
    let mut cut = joined(&parts);
    cut.drain(seam - 100..seam);
    for file in [damaged, cut] {
        let mut reader = FlacReader::new(&file[..]).unwrap();
        let (samples, errors) = decode(&mut reader);
        assert_eq!(errors.len(), 1);
        assert!(samples.len() < parts[0].samples.len());
        assert!(samples == parts[0].samples[..samples.len()]);
        assert!(reader.next_stream().unwrap());
        check_all(&mut reader, &parts[1..]);
    }

    // The first file ends between two frames.
    let whole = encode(STEREO, EncoderOptions::FAST, &parts[0].samples[..2 * 4096 * 12]).unwrap();
    let mut file = [&parts[0].file[..42], &whole[42..], &parts[1].file].concat();
    let mut reader = FlacReader::new(&file[..]).unwrap();
    let (samples, errors) = decode(&mut reader);
    assert_eq!(samples.len(), 2 * 4096 * 12);
    assert!(matches!(errors[..], [Error::UnexpectedEnd]));
    assert!(reader.next_stream().unwrap());

    // The second file is only a header.
    file = joined(&parts);
    for len in 8..42 {
        let mut reader = FlacReader::new(&file[..seam + len]).unwrap();
        assert!(decode(&mut reader).1.is_empty());
        assert!(reader.next_stream().is_err());
        assert!(!reader.next_stream().unwrap());
    }
}

/// Hands out a few bytes at a time, as a network does, and counts them.
struct Slow<'a> {
    data: &'a [u8],
    step: usize,
    used: &'a Cell<usize>,
}

impl Read for Slow<'_> {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let len = self.step.min(out.len()).min(self.data.len());
        let (now, later) = self.data.split_at(len);
        out[..len].copy_from_slice(now);
        self.data = later;
        self.used.set(self.used.get() + len);
        Ok(len)
    }
}

#[test]
fn live_streams_are_decoded_without_delay() {
    let silence = vec![0; 2 * 4096 * 50];
    let music = music(2, 16, 4096 * 20);
    for samples in [silence, music] {
        let file = encode(STEREO, EncoderOptions::BALANCED, &samples).unwrap();
        // The sizes of the frames, from decoding only parts of the file.
        for step in [1, 100, 1400] {
            let used = Cell::new(0);
            let mut reader = FlacReader::new(Slow { data: &file, step, used: &used }).unwrap();
            let average = (file.len() - 42) / (samples.len() / 8192);
            let largest = reader.stream_info().max_frame_size as usize;
            assert!(largest < 2 * average + 10);
            let mut end = 42;
            let mut decoder = FrameDecoder::from_header(&file[..42]).unwrap();
            while reader.next_frame().unwrap().is_some() {
                // The shortest part that is a whole frame.
                let complete = |len: &usize| decoder.decode(&file[end..][..*len]).is_ok();
                let least = reader.stream_info().min_frame_size as usize;
                end += (least..=largest).find(complete).unwrap();
                assert!(used.get() <= end + largest / 8 + 1 + step, "{} {end}", used.get());
            }
            assert_eq!(end, file.len());
        }
    }
}

#[test]
fn foreign_tags_at_the_end() {
    let mut part = part(STEREO, 20_000);
    part.file[21] &= 0xF0;
    part.file[22..26].fill(0);
    for tag in [&b"APETAGEX\xD0\x07\0\0"[..], b"ID3\x04\0\0\0\0\x01\0"] {
        let file = [&part.file[..], tag, &[0; 300]].concat();
        let mut reader = FlacReader::new(&file[..]).unwrap();
        let (samples, errors) = decode(&mut reader);
        assert!(errors.is_empty() && samples == part.samples);
        assert_eq!(reader.md5_matches(), Some(true));
        assert!(!reader.next_stream().unwrap());
    }
}
