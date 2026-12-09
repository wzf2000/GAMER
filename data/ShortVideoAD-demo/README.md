# ShortVideoAD Demo

This directory is the representative ShortVideoAD subset included with the anonymous review artifact.
It is intended to demonstrate the released schema, session-held-out preprocessing, and end-to-end code path.
It is not a replacement benchmark for the full ShortVideoAD dataset.

## Construction

The subset takes the first 5% of the global timestamp range in the processed ShortVideoAD interaction log, then retains users with at least three sessions.
User and item identifiers are remapped to contiguous zero-based identifiers.
Semantic item IDs are subset without modification.
Behavior labels are normalized from the internal names `p3s` and `cvr` to `play` and `conversion`.

The full source data had already undergone user-item 5-core filtering before sessionization.
Chronological subsampling can break that property, so the demo does not claim to remain 5-core.

Run the deterministic builder from the repository root:

```bash
node --max-old-space-size=4096 scripts/build_shortvideoad_demo.mjs \
  --fraction 0.05 \
  --min-sessions 3
```

## Contents

- `ShortVideoAD-demo.SMB.inter.json`: remapped item sequence for each user.
- `ShortVideoAD-demo.SMB.behavior.json`: consolidated behavior state per event.
- `ShortVideoAD-demo.SMB.session.json`: session index per event.
- `ShortVideoAD-demo.SMB.time.json`: timestamp per event.
- `ShortVideoAD-demo.index.json`: pretrained semantic ID tokens per retained item.
- `ShortVideoAD-demo.item.json`: retained item-side placeholder metadata.
- `ShortVideoAD-demo.behavior_level.json`: ordered behavior-depth mapping.
- `ShortVideoAD-demo.metadata.json`: construction parameters and subset statistics.

All four per-user event arrays are aligned by position.

## Statistics

The current deterministic subset contains 5,960 users, 25,886 items, and 91,854 interactions: 73,843 play, 13,266 click, and 4,745 conversion events.
Its uncompressed JSON representation is approximately 5 MB and its ZIP archive is approximately 1 MB.

## Use and Release

The review subset contains anonymized identifiers and excludes raw video, audio, text, visual features, user demographics, and personally identifiable information.
The full accepted-paper release is intended for non-commercial research use under CC BY-NC 4.0.
The code is intended for release under the MIT License.
