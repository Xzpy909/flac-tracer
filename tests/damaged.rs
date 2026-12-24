//! Damaged input must neither crash the decoder nor stop it for good.

mod common;

use common::{decode, decode_damaged, music, Random};
use flac_tracer::{encode, AudioFormat, EncoderOptions, Error, FlacReader};
use std::io::Cursor;

const FORMAT: AudioFormat = AudioFormat { sample_rate: 44100, channels: 2, bits_per_sample: 16 };
const BLOCK: usize = 1024;

fn sample_file() -> (Vec<i32>, Vec<u8>) {
    let samples = music(2, 16, 20 * BLOCK);
    let options = EncoderOptions { block_size: BLOCK as u32, ..EncoderOptions::default() };
    let file = encode(FORMAT, options, &samples).unwrap();
    (samples, file)
}

/// Every frame that comes out has to be right, whatever else is lost.
fn check_frames(frames: &[(u64, Vec<i32>)], original: &[i32]) {
    for (position, samples) in frames {
        let start = *position as usize * 2;
        assert!(original[start..start + samples.len()] == samples[..]);
    }
}

#[test]
fn a_flipped_bit_costs_one_frame() {
    let (original, file) = sample_file();
    let mut random = Random(3);
    for _ in 0..200 {
        let mut damaged = file.clone();
        // Behind the metadata: 4 bytes of marker, 4 of header, 34 of body.
        let position = 42 + random.below(file.len() - 42);
        damaged[position] ^= 1 << random.below(8);
        let (frames, errors) = decode_damaged(&damaged);
        assert_eq!((frames.len(), errors.len()), (19, 1), "at {position}");
        check_frames(&frames, &original);
    }
}

#[test]
fn any_truncation() {
    let (original, file) = sample_file();
    for len in (0..200).chain((200..file.len()).step_by(97)) {
        let (frames, errors) = decode_damaged(&file[..len]);
        assert!(!errors.is_empty(), "{len}");
        check_frames(&frames, &original);
    }
}

#[test]
fn heavy_damage() {
    let (_, file) = sample_file();
    let mut random = Random(4);
    for _ in 0..300 {
        let mut damaged = file.clone();
        for _ in 0..=random.below(100) {
            let position = random.below(file.len());
            damaged[position] = random.next() as u8;
        }
        // Move a part, so that positions no longer fit either.
        let (a, b) = (random.below(file.len()), random.below(file.len()));
        damaged.copy_within(a.min(b)..a.max(b), 0);
        decode_damaged(&damaged);
        if let Ok(mut reader) = FlacReader::new(Cursor::new(&damaged)) {
            for _ in 0..5 {
                let target = random.next() >> random.below(64);
                reader.seek(target).unwrap();
                let _ = reader.next_frame();
            }
        }
    }
}

#[test]
fn random_bytes_are_not_flac() {
    let mut random = Random(5);
    let junk: Vec<u8> = (0..100_000).map(|_| random.next() as u8).collect();
    assert!(matches!(FlacReader::new(&junk[..]).err(), Some(Error::NotFlac)));
    assert!(matches!(FlacReader::new(&[][..]).err(), Some(Error::NotFlac)));
}

#[test]
fn tags_around_the_stream() {
    let (original, file) = sample_file();
    let mut tagged = b"ID3\x04\x00\x00\x00\x00\x01\x02".to_vec();
    tagged.extend([0xFF; 130]);
    tagged.extend(&file);
    tagged.extend(b"TAG");
    tagged.extend([0; 125]);
    let (decoded, reader) = decode(&tagged[..]);
    assert!(decoded == original);
    assert_eq!(reader.md5_matches(), Some(true));
}

#[test]
fn a_stream_joined_in_the_middle() {
    let (original, file) = sample_file();
    // Starts inside some frame, as when tuning in to a broadcast.
    let (frames, errors) = decode_damaged(&file[file.len() / 2..]);
    assert!(errors.is_empty());
    assert!(frames.len() >= 8);
    check_frames(&frames, &original);
}

#[test]
fn wrong_audio_shows_in_the_checksum() {
    let (_, mut file) = sample_file();
    file[30] ^= 1; // The MD5 checksum is in bytes 26 to 41.
    let (_, reader) = decode(&file[..]);
    assert_eq!(reader.md5_matches(), Some(false));
}
