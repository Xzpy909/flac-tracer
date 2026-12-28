<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Xzpy909/flac-tracer/main/assets/flac-tracer-logo-dark.svg">
    <img src="https://raw.githubusercontent.com/Xzpy909/flac-tracer/main/assets/flac-tracer-logo-light.svg" alt="flac-tracer" width="480">
  </picture>
</p>

# flac-tracer

A FLAC decoder and encoder in Rust, written from the public specification
([RFC 9639](https://www.rfc-editor.org/rfc/rfc9639.html)). It has no
dependencies and no unsafe code. It needs Rust 1.85 or newer:

```toml
[dependencies]
flac-tracer = "1.1"
```

[CHANGELOG.md](CHANGELOG.md) lists what changes between versions.

## Decoding

```rust
let mut reader = flac_tracer::FlacReader::new_seekable(std::fs::File::open("whiplash.flac")?)?;
println!("{:?}", reader.stream_info());
reader.seek(44100)?;
let mut samples = Vec::new();
while let Some(frame) = reader.next_frame()? {
    frame.append_interleaved(&mut samples);
}
```

- All bit depths from 4 to 32, one to eight channels, every sample rate.
- Seeking to an exact sample, with or without a seek table.
- Tags, pictures, cue sheets and all other metadata.
- `speakers` tells which channel is left, right, center and so on.
- The MD5 checksum in the file is compared with the decoded audio.
- After damage, decoding continues with the next intact frame.
- FLAC in Ogg, Matroska (MKV) and MP4 files is read the same way, with tags and
  cover pictures. If there are several FLAC tracks, `select_track` chooses one.
- `next_stream` goes on to the next stream in files that hold several one after
  the other, such as FLAC files that were joined end to end, or internet radio.
- `FlacReader::new` reads from anything, also from a network connection.
  `new_seekable` is for files. Many MP4 files need it, because their index is at
  the end.

`FrameDecoder` decodes single frames, for programs that read another kind of
container by themselves.

## Encoding

```rust
use flac_tracer::{AudioFormat, EncoderOptions, FlacWriter};

let format = AudioFormat { sample_rate: 44100, channels: 2, bits_per_sample: 16 };
let file = std::fs::File::create("moonforge.flac")?;
let mut writer = FlacWriter::new(file, format, EncoderOptions::default(), &[])?;
writer.write_interleaved(&samples)?;
writer.finish()?;
```

There are four presets: `FAST`, `BALANCED` (the default), `SMALLEST` and the very
slow `EXTREME`, which varies the size of the blocks to suit the sound. The audio
is the same with each of them. With `for_sample_rate`, as in
`EncoderOptions::SMALLEST.for_sample_rate(96000)`, files with more than 48 kHz
get smaller still. `with_threads` makes the writer use several processor cores
for the same output.

The encoder writes a seek table if `EncoderOptions::seek_points` says how many
entries it should have. Metadata that breaks the rules of the format is refused.

## Changing tags

```rust
use flac_tracer::{edit_metadata, VorbisComment};

edit_metadata("whiplash.flac", |metadata| {
    let tags = VorbisComment::find_or_add(metadata);
    tags.set("TITLE", "Whiplash");
    tags.set("ARTIST", "Moonforge");
})?;
```

The audio is not encoded again. If the file has some padding, only its start is
written. Pictures and all other metadata can be changed the same way.
`replace_metadata` and `copy_with_metadata` do it for data that is not in a file.
This works for FLAC files, not for Ogg, Matroska and MP4.

## Not supported

- Writing Ogg, Matroska or MP4 files, and choosing among several FLAC streams that
  play at the same time in Ogg. The first is used.
- Encrypted tracks, and tracks in Matroska that are compressed once more with zlib.
- MP4 files that play several parts of a track in an order of their own. All of
  the audio is decoded then. A single part, as cutting without encoding leaves it,
  is respected.

## Testing

`cargo test` needs nothing else. More tests use the
[official test files](https://github.com/ietf-wg-cellar/flac-test-files) and
the [examples of the specification](https://github.com/ietf-wg-cellar/flac-specification).
Clone both into a folder named `reference`, which Git ignores, and run
`cargo test --release --test reference -- --ignored`.

Two small programs help with trying things out:

```
cargo run --release --example decode -- input.flac [output.raw]
cargo run --release --example reencode -- input.flac output.flac [fast|balanced|smallest|extreme] [threads]
```

## License

Either [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE), as you prefer.
[NOTICE](NOTICE) has the copyright line and the sources this project builds on.
