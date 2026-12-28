//! Whatever goes into the encoder has to come out of the decoder.

mod common;

use common::{decode, music, Random};
use flac_tracer::{
    encode, AudioFormat, EncoderOptions, Error, FlacReader, FlacWriter, Metadata, VorbisComment,
};
use std::io::Cursor;

const PRESETS: [EncoderOptions; 4] = [
    EncoderOptions::FAST,
    EncoderOptions::BALANCED,
    EncoderOptions::SMALLEST,
    EncoderOptions::EXTREME,
];

fn check(format: AudioFormat, options: EncoderOptions, samples: &[i32]) -> usize {
    let file = encode(format, options, samples).unwrap();
    let (decoded, reader) = decode(&file[..]);
    assert!(decoded == samples, "{format:?} {options:?}");
    let info = reader.stream_info();
    let len = samples.len() as u64 / u64::from(format.channels);
    assert_eq!(info.total_samples.unwrap_or(0), len);
    assert_eq!(reader.md5_matches(), Some(true));
    file.len()
}

fn format(channels: u32, bits_per_sample: u32) -> AudioFormat {
    AudioFormat { sample_rate: 44100, channels, bits_per_sample }
}

#[test]
fn every_bit_depth_and_channel_count() {
    for bits in 4..=32 {
        let channels = bits % 8 + 1;
        for options in PRESETS {
            check(format(channels, bits), options, &music(channels, bits, 5000));
            check(format(2, bits), options, &music(2, bits, 5000));
        }
    }
}

#[test]
fn extreme_samples() {
    let mut random = Random(1);
    for bits in [4, 8, 16, 17, 24, 31, 32] {
        let (min, max) = (i32::MIN >> (32 - bits), i32::MAX >> (32 - bits));
        let signals: [Vec<i32>; 6] = [
            (0..9000).map(|_| (random.next() >> 32) as i32 >> (32 - bits)).collect(),
            (0..9000).map(|i| if i % 2 == 0 { min } else { max }).collect(),
            (0..9000).map(|i| if i % 4 < 2 { min } else { max }).collect(),
            (0..9000).map(|_| if random.below(2) == 0 { min } else { max }).collect(),
            (0..9000).map(|i| if i == 5000 { min } else { 0 }).collect(),
            vec![min; 9000],
        ];
        for signal in &signals {
            for options in PRESETS {
                check(format(1, bits), options, signal);
                check(format(2, bits), options, signal);
            }
        }
    }
}

#[test]
fn every_short_length() {
    for len in 0..=70 {
        for options in PRESETS {
            let mut options = options;
            options.block_size = 32;
            check(format(2, 16), options, &music(2, 16, len));
        }
    }
}

#[test]
fn unusual_settings() {
    let samples = music(2, 16, 70_000);
    for (block_size, max_lpc_order, max_partition_order) in
        [(16, 32, 15), (17, 32, 0), (192, 5, 3), (4608, 1, 8), (32768, 32, 15), (65535, 32, 15)]
    {
        for variable_blocks in [false, true] {
            let mut options = EncoderOptions::BALANCED;
            options.block_size = block_size;
            options.max_lpc_order = max_lpc_order;
            options.max_partition_order = max_partition_order;
            options.variable_blocks = variable_blocks;
            check(format(2, 16), options, &samples);
        }
    }
}

#[test]
fn silence_and_unused_bits_take_little_space() {
    assert!(check(format(2, 16), EncoderOptions::BALANCED, &vec![0; 80_000]) < 250);
    let samples = music(1, 16, 40_000);
    let shifted: Vec<i32> = samples.iter().map(|s| s << 8).collect();
    let small = check(format(1, 16), EncoderOptions::BALANCED, &samples);
    let large = check(format(1, 24), EncoderOptions::BALANCED, &shifted);
    assert!(large < small + 100, "{small} {large}");
}

#[test]
fn pieces_and_metadata() {
    let format = format(3, 16);
    let samples = music(3, 16, 20_000);
    let tags =
        VorbisComment { vendor: "flac-tracer".into(), comments: vec!["TITLE=Whiplash".into()] };
    let metadata = [Metadata::VorbisComment(tags), Metadata::Padding(1000)];

    // The stream does not have to start where the output starts.
    let mut output = Cursor::new(b"junk".to_vec());
    output.set_position(4);
    let mut writer = FlacWriter::new(output, format, EncoderOptions::default(), &metadata).unwrap();
    let mut random = Random(2);
    let mut rest = &samples[..];
    while !rest.is_empty() {
        let len = rest.len().min(3 * random.below(4000));
        let (now, later) = rest.split_at(len);
        if random.below(2) == 0 {
            writer.write_interleaved(now).unwrap();
        } else {
            let channel = |c| now.iter().skip(c).step_by(3).copied().collect::<Vec<_>>();
            writer.write_channels(&[channel(0), channel(1), channel(2)]).unwrap();
        }
        rest = later;
    }
    let file = writer.finish().unwrap().into_inner();
    assert!(file.starts_with(b"junkfLaC"));
    let (decoded, reader) = decode(&file[4..]);
    assert!(decoded == samples);
    assert_eq!(reader.metadata(), metadata);
    assert_eq!(reader.md5_matches(), Some(true));
}

#[test]
fn output_that_cannot_seek() {
    let samples = music(2, 16, 10_000);
    let mut writer =
        FlacWriter::new(Vec::new(), format(2, 16), EncoderOptions::default(), &[]).unwrap();
    writer.write_interleaved(&samples).unwrap();
    let file = writer.finish_without_seeking().unwrap();
    let (decoded, reader) = decode(&file[..]);
    assert!(decoded == samples);
    assert_eq!(reader.stream_info().total_samples, None);
    assert_eq!(reader.md5_matches(), None);
}

#[test]
fn bad_input_is_refused() {
    let new = |format, options| FlacWriter::new(Vec::new(), format, options, &[]).err();
    let good = EncoderOptions::default();
    let bad_formats = [
        AudioFormat { sample_rate: 0, ..format(2, 16) },
        AudioFormat { sample_rate: 1 << 20, ..format(2, 16) },
        format(0, 16),
        format(9, 16),
        format(2, 3),
        format(2, 33),
    ];
    for bad in bad_formats {
        assert!(matches!(new(bad, good), Some(Error::Unsupported(_))), "{bad:?}");
    }
    for block_size in [0, 15, 65536] {
        let mut options = good;
        options.block_size = block_size;
        assert!(matches!(new(format(2, 16), options), Some(Error::Unsupported(_))));
    }
    assert!(encode(format(2, 16), good, &[1, 2, 3]).is_err());
    assert!(encode(format(2, 16), good, &[1, 32768]).is_err());
}

#[test]
fn floating_point_output() {
    let file =
        encode(format(1, 16), EncoderOptions::default(), &[0, 16384, -32768, 32767]).unwrap();
    let mut reader = FlacReader::new(&file[..]).unwrap();
    let mut out = Vec::new();
    reader.next_frame().unwrap().unwrap().append_interleaved_f32(&mut out);
    assert_eq!(out, [0.0, 0.5, -1.0, 32767.0 / 32768.0]);
}

#[test]
fn threads_do_not_change_the_output() {
    let format = format(2, 16);
    // Whole batches, a part of one, and an incomplete last block.
    for len in [0, 100, 192, 192 * 16, 192 * 40, 192 * 53 + 7, 192 * 16 * 8 + 1, 192 * 16 * 9 + 25]
    {
        let samples = music(2, 16, len);
        let mut options = EncoderOptions::SMALLEST;
        options.block_size = 192;
        options.variable_blocks = len % 3 == 1;
        let expected = encode(format, options, &samples).unwrap();
        for threads in [0, 1, 2, 3, 8] {
            let output = Cursor::new(Vec::new());
            let writer = FlacWriter::new(output, format, options, &[]).unwrap();
            let mut writer = writer.with_threads(threads);
            for part in samples.chunks(1000) {
                writer.write_interleaved(part).unwrap();
            }
            let file = writer.finish().unwrap().into_inner();
            assert!(file == expected, "{len} samples, {threads} threads");
        }

        // Changing the number on the way is fine too.
        let output = Cursor::new(Vec::new());
        let mut writer = FlacWriter::new(output, format, options, &[]).unwrap();
        for (i, part) in samples.chunks(1000).enumerate() {
            writer = writer.with_threads([4, 1, 2][i % 3]);
            writer.write_interleaved(part).unwrap();
        }
        assert!(writer.finish().unwrap().into_inner() == expected, "{len} samples");
    }
}

#[test]
fn settings_for_high_sample_rates() {
    for options in PRESETS {
        assert_eq!(options.for_sample_rate(48000), options);
        let longer = options.for_sample_rate(96000);
        assert_eq!(longer.block_size, 2 * options.block_size);
        assert_eq!(longer.max_lpc_order, 2 * options.max_lpc_order);
        // Never beyond the subset, but what is there already stays.
        let limit = longer.for_sample_rate(96000).for_sample_rate(96000);
        assert_eq!(limit.block_size, 16384);
        assert!(limit.max_lpc_order <= 32);
        let mut beyond = options;
        beyond.block_size = 65535;
        assert_eq!(beyond.for_sample_rate(96000).block_size, 65535);

        let format = AudioFormat { sample_rate: 96000, channels: 2, bits_per_sample: 24 };
        check(format, longer, &music(2, 24, 20_000));
    }
}

#[test]
fn variable_blocks() {
    let format = format(2, 16);
    // Clicks at irregular places in a quiet sound.
    let mut random = Random(5);
    let mut samples = music(2, 16, 200_000);
    let mut loudness = 0.0;
    for s in &mut samples {
        loudness = if random.below(30_000) == 0 { 1.0 } else { loudness * 0.999 };
        let click = loudness * (random.below(20_000) as f64 - 10_000.0);
        *s = *s / 100 + click as i32;
    }
    let mut same_size = EncoderOptions::EXTREME;
    same_size.variable_blocks = false;
    let sizes =
        [check(format, same_size, &samples), check(format, EncoderOptions::EXTREME, &samples)];
    assert!(sizes[1] * 100 < sizes[0] * 99, "{sizes:?}");

    let file = encode(format, EncoderOptions::EXTREME, &samples).unwrap();
    let mut reader = FlacReader::new_seekable(Cursor::new(&file)).unwrap();
    let info = reader.stream_info().clone();
    assert_eq!((info.min_block_size, info.max_block_size), (576, 4608));
    let mut lengths = Vec::new();
    while let Some(frame) = reader.next_frame().unwrap() {
        lengths.push(frame.len());
    }
    lengths.pop();
    assert!(lengths.iter().all(|len| len % 576 == 0 && (576..=4608).contains(len)));
    assert!(lengths.iter().any(|len| *len != lengths[0]));

    for _ in 0..50 {
        let target = random.below(samples.len() / 2);
        assert_eq!(reader.seek(target as u64).unwrap(), target as u64);
        let mut decoded = Vec::new();
        reader.next_frame().unwrap().unwrap().append_interleaved(&mut decoded);
        assert!(decoded[..] == samples[2 * target..][..decoded.len()], "{target}");
    }
}

#[test]
fn stereo_with_32_bits() {
    // Channels with much in common, and some whose difference has 33 bits.
    let mono = music(1, 32, 20_000);
    let similar: Vec<i32> = mono.iter().flat_map(|&s| [s, s / 8 * 7]).collect();
    let opposite: Vec<i32> = mono.iter().flat_map(|&s| [s, !s]).collect();
    for options in PRESETS {
        let single = check(format(1, 32), options, &mono);
        assert!(check(format(2, 32), options, &similar) < single * 2 * 95 / 100);
        check(format(2, 32), options, &opposite);
    }
    let edges = [i32::MIN, i32::MAX, 0, -1, 1, i32::MIN + 1];
    let mut random = Random(9);
    let signal: Vec<_> = (0..20_000).map(|_| edges[random.below(6)]).collect();
    check(format(2, 32), EncoderOptions::SMALLEST, &signal);
}

#[test]
fn length_known_in_advance() {
    let samples = music(2, 16, 10_000);
    let encode = |length| {
        let options = EncoderOptions::FAST;
        let mut writer =
            FlacWriter::with_length(Vec::new(), format(2, 16), options, &[], length).unwrap();
        writer.write_interleaved(&samples).unwrap();
        writer
    };
    let file = encode(10_000).finish_without_seeking().unwrap();
    let (decoded, reader) = decode(&file[..]);
    assert!(decoded == samples);
    assert_eq!(reader.stream_info().total_samples, Some(10_000));
    for wrong in [0, 9999, 10_001] {
        assert!(encode(wrong).finish_without_seeking().is_err());
    }
}
