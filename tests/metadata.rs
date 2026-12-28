//! Changing metadata must not change the audio, and what is written has to
//! follow the rules of the format.

mod common;

use common::{decode, music};
use flac_tracer::{
    copy_with_metadata, edit_metadata, encode, replace_metadata, AudioFormat, CueSheet, CueTrack,
    EncoderOptions, Error, FlacReader, FlacWriter, FrameDecoder, Metadata, Picture, SeekPoint,
    VorbisComment,
};
use std::io::Cursor;

const FORMAT: AudioFormat = AudioFormat { sample_rate: 44100, channels: 2, bits_per_sample: 16 };

fn tags(comments: &[&str]) -> Metadata {
    let comments = comments.iter().map(|c| c.to_string()).collect();
    Metadata::VorbisComment(VorbisComment { vendor: "Calypso".into(), comments })
}

fn file(options: EncoderOptions, samples: &[i32], metadata: &[Metadata]) -> Vec<u8> {
    let output = Cursor::new(Vec::new());
    let mut writer = FlacWriter::new(output, FORMAT, options, metadata).unwrap();
    writer.write_interleaved(samples).unwrap();
    writer.finish().unwrap().into_inner()
}

fn padding(metadata: &[Metadata]) -> Vec<u32> {
    let sizes = metadata.iter().filter_map(|m| match m {
        Metadata::Padding(size) => Some(*size),
        _ => None,
    });
    sizes.collect()
}

#[test]
fn tag_values() {
    let mut metadata = vec![Metadata::Padding(5)];
    let tags = VorbisComment::find_or_add(&mut metadata);
    tags.add("ARTIST", "Moonforge");
    tags.add("Title", "Whiplash");
    tags.add("artist", "Calypso");
    tags.set("ARTIST", "Various");
    tags.set("ALBUM", "Overdrive=2");
    assert_eq!(tags.comments, ["ARTIST=Various", "Title=Whiplash", "ALBUM=Overdrive=2"]);
    tags.remove("TITLE");
    assert_eq!(VorbisComment::find_or_add(&mut metadata).comments.len(), 2);
    assert_eq!(metadata.len(), 2);
}

#[test]
fn in_place_if_there_is_room() {
    let samples = music(2, 16, 20_000);
    let old =
        file(EncoderOptions::FAST, &samples, &[tags(&["TITLE=Calypso"]), Metadata::Padding(50)]);
    let audio = &old[old.len() - 5000..];
    // The space for tags with a title of 7 letters and all of the padding.
    let space = 7 + 50;
    for len in 0..70 {
        let title = "x".repeat(len);
        let new = [tags(&[&format!("TITLE={title}")]), Metadata::Padding(9999)];
        let mut output = Cursor::new([b"junk", &old[..]].concat());
        output.set_position(4);
        // A header of padding takes four bytes, if there is any padding.
        let fits = len <= space || len == space + 4;
        assert_eq!(replace_metadata(&mut output, &new).unwrap(), fits, "{len}");
        let output = &output.into_inner()[4..];
        assert_eq!(output.len(), old.len());
        assert!(output.ends_with(audio));
        if fits {
            let (decoded, reader) = decode(output);
            assert!(decoded == samples);
            assert_eq!(reader.md5_matches(), Some(true));
            let VorbisComment { comments, .. } =
                VorbisComment::find_or_add(&mut reader.metadata().to_vec()).clone();
            assert_eq!(comments, [format!("TITLE={title}")]);
            let expected = if len <= space { vec![(space - len) as u32] } else { vec![] };
            assert_eq!(padding(reader.metadata()), expected);
        } else {
            assert!(output == old);
        }
    }

    // All metadata can go.
    let mut output = Cursor::new(old.clone());
    assert!(replace_metadata(&mut output, &[]).unwrap());
    let (decoded, reader) = decode(Cursor::new(output.into_inner()));
    assert!(decoded == samples);
    assert_eq!(reader.metadata().len(), 1);
}

#[test]
fn space_for_more_than_one_block_of_padding() {
    let picture = |picture_type| {
        Metadata::Picture(Picture { picture_type, data: vec![1; 16_000_000], ..Default::default() })
    };
    let samples = music(2, 16, 5000);
    for extra in 0..12 {
        let old = [picture(3), picture(4), Metadata::Padding(777_148 + extra)];
        let mut output = Cursor::new(file(EncoderOptions::FAST, &samples, &old));
        assert!(replace_metadata(&mut output, &[]).unwrap());
        let (decoded, reader) = decode(Cursor::new(output.into_inner()));
        assert!(decoded == samples);
        assert!(reader.metadata().len() >= 2);
    }
}

#[test]
fn copies_keep_everything_else() {
    let samples = music(2, 16, 20_000);
    let id3 = [&b"ID3\x04\0\0\0\0\x01\0"[..], &[7; 128]].concat();
    let flac = file(EncoderOptions::FAST, &samples, &[]);
    let old = [&id3, &id3, &flac[..], b"TAG at the end"].concat();
    let mut new = Vec::new();
    copy_with_metadata(&old[..], &mut new, &[tags(&["TITLE=Whiplash"])]).unwrap();
    assert!(new.starts_with(&[&id3[..], &id3, b"fLaC"].concat()));
    assert!(new.ends_with(&old[2 * id3.len() + 42..]));
    let mut back = Vec::new();
    copy_with_metadata(&new[..], &mut back, &[]).unwrap();
    assert!(back == old);
}

#[test]
fn unchanged_blocks_stay_byte_by_byte() {
    // Tags in another encoding, and names that are not allowed.
    let data = b"\x01\0\0\0\xFF\x02\0\0\0\x07\0\0\0TITLE=\xE9\x03\0\0\0\xE9=x".to_vec();
    let raw = Metadata::Other { block_type: 4, data: data.clone() };
    let old = file(EncoderOptions::FAST, &music(2, 16, 5000), &[raw, Metadata::Padding(500)]);
    let mut metadata = FlacReader::new(&old[..]).unwrap().metadata().to_vec();
    metadata.push(Metadata::Application { id: *b"TEST", data: vec![1] });
    let mut output = Cursor::new(old.clone());
    assert!(replace_metadata(&mut output, &metadata).unwrap());
    assert!(output.into_inner()[46..].starts_with(&data));

    // The other tags do not get in the way of a new one.
    VorbisComment::find_or_add(&mut metadata).add("ARTIST", "Moonforge");
    assert!(replace_metadata(&mut Cursor::new(old), &metadata).unwrap());
}

#[test]
fn files_on_the_disk() {
    let folder = std::env::temp_dir().join(format!("flac-tracer-test-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join("whiplash.flac");
    let samples = music(2, 16, 20_000);
    std::fs::write(&path, encode(FORMAT, EncoderOptions::FAST, &samples).unwrap()).unwrap();
    let mut sizes = Vec::new();
    for title in ["Whiplash", "Moonforge", ""] {
        edit_metadata(&path, |metadata| {
            VorbisComment::find_or_add(metadata).set("TITLE", title);
        })
        .unwrap();
        let file = std::fs::read(&path).unwrap();
        sizes.push(file.len());
        let (decoded, reader) = decode(&file[..]);
        assert!(decoded == samples);
        let Metadata::VorbisComment(tags) = &reader.metadata()[0] else { panic!() };
        assert_eq!(tags.get("TITLE"), Some(title));
    }
    // Only the first change needed a new file, which has room for the others.
    assert_eq!(sizes, [sizes[0]; 3]);

    // Mistakes leave the file alone, and nothing else is left behind.
    let before = std::fs::read(&path).unwrap();
    let result = edit_metadata(&path, |m| VorbisComment::find_or_add(m).set("A=B", "x\u{e9}"));
    result.unwrap();
    let result = edit_metadata(&path, |m| VorbisComment::find_or_add(m).set("T\u{e9}", "x"));
    assert!(matches!(result, Err(Error::Unsupported(_))));
    let result = edit_metadata(&path, |m| m.push(Metadata::Padding(1 << 24)));
    assert!(result.is_ok());
    assert_eq!(std::fs::read(&path).unwrap().len(), before.len());
    assert_eq!(std::fs::read_dir(&folder).unwrap().count(), 1);
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn what_cannot_be_changed() {
    let flac = file(EncoderOptions::FAST, &music(2, 16, 5000), &[tags(&["TITLE=Whiplash"])]);
    let error = |data: &[u8]| copy_with_metadata(data, Vec::new(), &[]).err();
    assert!(matches!(error(b"OggS\0\0\0\0\0\0\0\0"), Some(Error::Unsupported(_))));
    assert!(matches!(error(b"\0\0\0\x20ftypisom"), Some(Error::Unsupported(_))));
    assert!(matches!(error(b"\x1A\x45\xDF\xA3\0\0\0\0"), Some(Error::Unsupported(_))));
    assert!(matches!(error(b"RIFF\0\0\0\0WAVE"), Some(Error::NotFlac)));
    assert!(matches!(error(b""), Some(Error::NotFlac)));
    for len in 4..70 {
        assert!(error(&flac[..len]).is_some());
    }
}

#[test]
fn invalid_metadata_is_refused() {
    let point = |sample| SeekPoint { sample, offset: 0, samples: 4096 };
    let icon = Metadata::Picture(Picture { picture_type: 1, ..Default::default() });
    let track = |number, offset, indexes: &[(u64, u8)]| CueTrack {
        number,
        offset,
        indexes: indexes.to_vec(),
        ..Default::default()
    };
    let cue = |tracks: &[CueTrack]| {
        Metadata::CueSheet(CueSheet { is_cd: true, tracks: tracks.to_vec(), ..Default::default() })
    };
    let lead_out = track(170, 5880, &[]);
    let first = track(1, 0, &[(0, 1)]);
    let bad = [
        vec![tags(&[]), tags(&[])],
        vec![tags(&["without a value"])],
        vec![tags(&["T\u{f6}ne=x"])],
        vec![tags(&["A\nB=x"])],
        vec![Metadata::SeekTable(vec![]), Metadata::SeekTable(vec![])],
        vec![Metadata::SeekTable(vec![point(5), point(4)])],
        vec![Metadata::SeekTable(vec![point(5), point(5)])],
        vec![Metadata::SeekTable(vec![point(u64::MAX), point(4)])],
        vec![icon.clone(), icon],
        vec![cue(&[])],
        vec![cue(std::slice::from_ref(&first))],
        vec![cue(&[first.clone(), first.clone(), lead_out.clone()])],
        vec![cue(&[track(0, 0, &[(0, 1)]), lead_out.clone()])],
        vec![cue(&[track(1, 0, &[]), lead_out.clone()])],
        vec![cue(&[track(1, 5, &[(0, 1)]), lead_out.clone()])],
    ];
    for metadata in bad {
        let writer = FlacWriter::new(Vec::new(), FORMAT, EncoderOptions::FAST, &metadata);
        assert!(matches!(writer.err(), Some(Error::Unsupported(_))), "{metadata:?}");
    }
    let good = [
        vec![tags(&["~ any {name}=x\u{f6}=\n", "=x"])],
        vec![Metadata::SeekTable(vec![point(4), point(5), point(u64::MAX), point(u64::MAX)])],
        vec![cue(&[first, lead_out])],
    ];
    for metadata in good {
        FlacWriter::new(Vec::new(), FORMAT, EncoderOptions::FAST, &metadata).unwrap();
    }
}

#[test]
fn seek_tables() {
    let samples = music(2, 16, 300_000);
    let small = EncoderOptions::FAST;
    let mut many_frames = small;
    many_frames.block_size = 16;
    for (preset, seek_points, expected) in [
        (small, 1, 1),
        (small, 10, 10),
        // More than there are frames.
        (small, 1000, 74),
        (many_frames, 10, 10),
        (EncoderOptions::EXTREME, 20, 20),
    ] {
        let mut options = preset;
        options.seek_points = seek_points;
        let file = file(options, &samples, &[tags(&["TITLE=Whiplash"])]);
        let (decoded, reader) = decode(&file[..]);
        assert!(decoded == samples);
        let [Metadata::SeekTable(points), Metadata::VorbisComment(_)] = reader.metadata() else {
            panic!("{:?}", reader.metadata());
        };
        assert_eq!(points.len(), expected);
        // The other two blocks have 34 bytes and 33 or so.
        let audio = 42 + 4 + 18 * seek_points as usize + 4 + 4 + 7 + 4 + 4 + 14;
        let mut decoder = FrameDecoder::new(reader.stream_info().clone());
        for (i, point) in points.iter().enumerate() {
            let target = 300_000 * i / expected;
            assert!(point.sample as usize <= target.max(1) + 4608);
            let frame = &file[audio + point.offset as usize..];
            let frame = decoder.decode(frame).unwrap();
            assert_eq!(frame.first_sample(), point.sample);
            assert_eq!(frame.len(), usize::from(point.samples));
        }
    }

    // Nothing to point to.
    let mut options = small;
    options.seek_points = 5;
    let (_, reader) = decode(Cursor::new(file(options, &[], &[])));
    assert_eq!(reader.metadata(), [Metadata::SeekTable(vec![])]);
    let table = [Metadata::SeekTable(vec![])];
    assert!(FlacWriter::new(Vec::new(), FORMAT, options, &table).is_err());
    options.seek_points = u32::MAX;
    assert!(FlacWriter::new(Vec::new(), FORMAT, options, &[]).is_err());
}
