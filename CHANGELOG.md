# Changelog

Versions follow [Semantic Versioning](https://semver.org).

## Unreleased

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
