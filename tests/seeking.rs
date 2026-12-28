//! After seeking, the audio has to continue at exactly the right sample.

mod common;

use common::{music, Random};
use flac_tracer::{
    encode, AudioFormat, EncoderOptions, FlacReader, FlacWriter, Metadata, SeekPoint,
};
use std::io::{Cursor, Read, Seek};

const FORMAT: AudioFormat = AudioFormat { sample_rate: 44100, channels: 2, bits_per_sample: 16 };
const LEN: usize = 300_000;

fn check<R: Read + Seek>(reader: &mut FlacReader<R>, samples: &[i32], target: usize) {
    assert_eq!(reader.seek(target as u64).unwrap(), target as u64);
    let mut out = Vec::new();
    for i in 0..3 {
        let Some(frame) = reader.next_frame().unwrap() else { break };
        if i == 0 {
            assert_eq!(frame.first_sample(), target as u64);
        }
        frame.append_interleaved(&mut out);
    }
    assert!(!out.is_empty());
    assert!(out == samples[2 * target..][..out.len()], "at {target}");
}

#[test]
fn any_position() {
    let samples = music(2, 16, LEN);
    let mut input = Cursor::new(b"junk".to_vec());
    input.get_mut().extend(encode(FORMAT, EncoderOptions::FAST, &samples).unwrap());
    input.set_position(4);
    let mut reader = FlacReader::new(input).unwrap();
    let mut random = Random(6);
    for target in [0, LEN - 1, 1, 4095, 4096, 4097, 0] {
        check(&mut reader, &samples, target);
    }
    for _ in 0..200 {
        check(&mut reader, &samples, random.below(LEN));
    }
    for target in [LEN as u64, LEN as u64 + 1, u64::MAX] {
        assert_eq!(reader.seek(target).unwrap(), LEN as u64);
        assert!(reader.next_frame().unwrap().is_none());
    }
    check(&mut reader, &samples, 1000);
}

#[test]
fn a_wrong_seek_table_does_no_harm() {
    let samples = music(2, 16, LEN);
    let mut random = Random(7);
    for _ in 0..50 {
        let mut points: Vec<_> = (0..20)
            .map(|_| SeekPoint {
                sample: random.below(LEN) as u64,
                offset: random.next() >> random.below(64),
                samples: 4096,
            })
            .collect();
        if random.below(2) == 0 {
            points.sort_by_key(|p| p.sample);
        }
        // The encoder refuses a table that is not sorted, but not raw data.
        let entry = |p: &SeekPoint| {
            let numbers = [p.sample.to_be_bytes(), p.offset.to_be_bytes()].concat();
            [&numbers[..], &p.samples.to_be_bytes()].concat()
        };
        let data = points.iter().flat_map(entry).collect();
        let metadata = [Metadata::Other { block_type: 3, data }];
        let output = Cursor::new(Vec::new());
        let mut writer = FlacWriter::new(output, FORMAT, EncoderOptions::FAST, &metadata).unwrap();
        writer.write_interleaved(&samples[..100_000]).unwrap();
        let mut file = writer.finish().unwrap();
        file.set_position(0);
        let mut reader = FlacReader::new(file).unwrap();
        for _ in 0..20 {
            check(&mut reader, &samples[..100_000], random.below(50_000));
        }
    }
}

#[test]
fn a_damaged_target_leads_to_the_next_frame() {
    let samples = music(2, 16, LEN);
    let mut file = encode(FORMAT, EncoderOptions::FAST, &samples).unwrap();
    let middle = file.len() / 2;
    file[middle] ^= 1;
    let mut reader = FlacReader::new(Cursor::new(file)).unwrap();
    let mut moved = 0;
    for target in (0..LEN as u64).step_by(4096) {
        let position = reader.seek(target).unwrap();
        assert!(position == target || position == target + 4096);
        moved += u32::from(position != target);
        assert_eq!(reader.next_frame().unwrap().unwrap().first_sample(), position);
    }
    assert_eq!(moved, 1);
}
