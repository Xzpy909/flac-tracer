//! Checks with files that are not part of this repository. They are expected in
//! `reference/flac-test-files`, a copy of
//! <https://github.com/ietf-wg-cellar/flac-test-files>, and
//! `reference/flac-specification`, a copy of
//! <https://github.com/ietf-wg-cellar/flac-specification>.
//!
//! `cargo test --release --test reference -- --ignored`

mod common;

use common::{decode, decode_damaged, Random};
use flac_tracer::{encode, AudioFormat, EncoderOptions, FlacReader};
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

fn flac_files(folder: &str) -> Vec<PathBuf> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("reference").join(folder);
    let entries = fs::read_dir(&folder).unwrap_or_else(|e| panic!("{}: {e}", folder.display()));
    let mut files: Vec<_> = entries.map(|e| e.unwrap().path()).collect();
    files.retain(|f| f.extension().is_some_and(|e| e == "flac"));
    files.sort();
    assert!(!files.is_empty());
    files
}

/// Decodes a file, compares the checksum, seeks around in it, and encodes and
/// decodes the audio again.
fn check(path: &Path) {
    println!("{}", path.display());
    let (samples, mut reader) = decode(Cursor::new(fs::read(path).unwrap()));
    assert_eq!(reader.md5_matches(), Some(true));

    let info = reader.stream_info().clone();
    let channels = info.channels as usize;
    let len = samples.len() / channels;
    let mut random = Random(8);
    for _ in 0..20 {
        let target = random.below(len);
        assert_eq!(reader.seek(target as u64).unwrap(), target as u64);
        let mut out = Vec::new();
        reader.next_frame().unwrap().unwrap().append_interleaved(&mut out);
        assert!(out == samples[target * channels..][..out.len()]);
    }

    let format = AudioFormat {
        sample_rate: info.sample_rate,
        channels: info.channels,
        bits_per_sample: info.bits_per_sample,
    };
    let start = samples.len().min(channels << 18);
    let file = encode(format, EncoderOptions::default(), &samples[..start]).unwrap();
    assert!(decode(&file[..]).0 == samples[..start]);
}

#[test]
#[ignore = "needs downloaded files"]
fn specification_examples() {
    flac_files("flac-specification").iter().for_each(|f| check(f));
}

#[test]
#[ignore = "needs downloaded files"]
fn subset_files() {
    let files = flac_files("flac-test-files/subset");
    std::thread::scope(|s| {
        for part in files.chunks(files.len().div_ceil(4)) {
            s.spawn(|| part.iter().for_each(|f| check(f)));
        }
    });
}

#[test]
#[ignore = "needs downloaded files"]
fn uncommon_files() {
    for path in flac_files("flac-test-files/uncommon") {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        match &name[..2] {
            // These change their format on the way or have no metadata, and
            // come without a checksum.
            "01" | "02" | "03" | "04" | "10" | "11" => {
                let (frames, errors) = decode_damaged(&fs::read(&path).unwrap());
                assert!(!frames.is_empty() && errors.is_empty(), "{name}: {errors:?}");
            }
            _ => check(&path),
        }
    }
}

#[test]
#[ignore = "needs downloaded files"]
fn faulty_files() {
    for path in flac_files("flac-test-files/faulty") {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let mut reader = FlacReader::new(fs::File::open(&path).unwrap()).unwrap();
        let mut errors = 0;
        loop {
            match reader.next_frame() {
                Ok(Some(_)) => {}
                Ok(None) => break,
                Err(_) => errors += 1,
            }
        }
        match &name[..2] {
            // A checksum is missing with the rest of STREAMINFO.
            "06" => assert_eq!((errors, reader.md5_matches()), (0, None), "{name}"),
            // Blocks of a forbidden size, and metadata of an unknown length.
            "08" | "11" => assert!(errors > 0, "{name}"),
            // Only the metadata is wrong, so all of the audio is there.
            _ => assert_eq!((errors, reader.md5_matches()), (0, Some(true)), "{name}"),
        }
    }
}
