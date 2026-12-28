# Changelog

Versions follow [Semantic Versioning](https://semver.org).

## Unreleased

- A `NOTICE` file names the copyright holder and the specifications that
  flac-tracer was written from. The license is the same as before.

## 1.1.0

- `edit_metadata` changes tags, pictures and other metadata of a file without
  encoding the audio again. `replace_metadata` and `copy_with_metadata` do the
  same for other sources. `VorbisComment` has `find_or_add`, `set`, `add` and
  `remove`.
- `FlacReader::tracks` and `select_track` choose among several FLAC tracks in
  Matroska and MP4 files. If the first one cannot be decoded, the next one that
  can is read.
- Cover pictures that Matroska and MP4 files keep outside of the FLAC track are
  part of `FlacReader::metadata`.
- In MP4 files that were cut without encoding, the audio that was cut off is no
  longer decoded, and positions start at 0.
- `EncoderOptions::seek_points` makes the encoder write a seek table.
- `FlacWriter::with_length` stores the length of the audio in files and streams
  that cannot be changed later.
- `FlacReader::speakers` and `Speaker` tell which channel is for which speaker,
  and `VorbisComment::set_speakers` stores unusual layouts.
- Stereo with 32 bits is encoded smaller.
- Live streams are decoded with less delay, above all when they are silent.
- Tags in the APE and ID3v2 formats behind a file without a stored length are no
  longer reported as damage.
- Metadata that breaks the rules of the format is now refused with an error:
  several blocks of tags or seek tables, seek tables that are not sorted, tags
  without a valid name, and inconsistent cue sheets. This can affect programs
  that copy such metadata from a damaged file.
- `FlacReader::next_stream` also finds the next one of several FLAC files that
  were joined end to end. Before, everything after the first was left out without
  an error, and seeking could end up in the wrong file.

## 1.0.0

The first release.

- `FlacReader` decodes FLAC on its own and in Ogg, Matroska and MP4 files, with
  exact seeking, all metadata, a check of the MD5 checksum, and decoding that
  goes on after damage.
- `FrameDecoder` decodes single frames from any other source.
- `FlacWriter` and `encode` encode, with the presets `FAST`, `BALANCED`,
  `SMALLEST` and `EXTREME`, settings for high sample rates, and several threads
  if wanted.

If you used the code before this release: `EncoderOptions` can no longer be
written out field by field, so that later settings do not break programs. Start
from a preset and change its fields instead.
