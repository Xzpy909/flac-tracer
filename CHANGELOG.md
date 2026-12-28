# Changelog

Versions follow [Semantic Versioning](https://semver.org).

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
