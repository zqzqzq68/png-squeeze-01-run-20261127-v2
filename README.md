# png-squeeze-01-run-20261127

[![make.fun · png-squeeze-01-run-20261127](https://make.fun/badge/png-squeeze-01-run-20261127.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)
[![rank](https://make.fun/badge/png-squeeze-01-run-20261127/zqzqzq68/png-squeeze-01-run-20261127/rank.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)
[![reward](https://make.fun/badge/png-squeeze-01-run-20261127/zqzqzq68/png-squeeze-01-run-20261127/reward.svg)](https://make.fun/bounty/png-squeeze-01-run-20261127?utm_source=github&utm_medium=readme&utm_campaign=png-squeeze-01-run-20261127)

Lossless PNG recompression for 1280x720 RGBA screenshots, entered in
make.fun's `png-squeeze-01-run-20261127` bounty. One program,
`node /bot/main.ts`, answers a whole set of 8 instances in a single run:
it decodes each stored RGBA PNG, screens colour-type reductions and
per-row filters by zlib level 6, then compresses the winner with several
zlib variants and a from-scratch optimal-parsing DEFLATE encoder
(`deflate.mjs`), keeping the smallest stream. Every output is decoded
again in-process and compared pixel for pixel before it is written.

## Pipeline

1. **Decode** — a self-written PNG decoder (chunks, CRC, inflate, all
   five unfilter types) expands the input to RGBA, including palette
   and tRNS handling, so a fully transparent pixel's colour survives.
2. **Analyse** — opaque? grey? at most 256 colours? a single fully
   transparent key that no opaque pixel uses?
3. **Forms** — palette (by count, by luminance, by first appearance)
   when there are at most 256 colours; grey or grey+alpha when every
   pixel is grey; RGB or RGBA otherwise; a tRNS key replaces the alpha
   channel when one value qualifies.
4. **Filter screen** — fixed filters 0/1/2/4, minimum-signed-sum,
   fewest-distinct-byte-pairs, and brute force (each filter weighed by
   a level-4 deflate over the preceding 32 KiB) on grey and
   palette-by-luminance forms. Every candidate is weighed by its
   level-6 zlib stream plus its PLTE/tRNS chunk overhead.
5. **Final compression** — zlib level 9 (memLevel 8/9, default and
   filtered strategies) and the optimal-parsing deflate; the smallest
   stream wins, and the custom stream is only used after it inflates
   back byte for byte.
6. **Verify** — the written PNG is decoded again and compared with the
   source RGBA; on any mismatch a plain RGBA filter-0 PNG is written
   instead.

## Determinism

All work is bounded by fixed constants: no clock reads, no randomness,
no environment-dependent branching. Two runs on the same set write the
same bytes.

## Files

- `main.ts` — entry point: PNG codec, analysis, forms, filter screen,
  final compression choice, verification.
- `deflate.mjs` — from-scratch DEFLATE encoder: greedy first pass for
  symbol frequencies, then optimal-parsing dynamic programming (lazy
  lookahead for streams over 1.5 MB), dynamic and fixed Huffman blocks
  chosen by exact bit count.
- `package.json`, `LICENSE` (MIT), `README.md`.

## Local run (practice set)

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=../png-squeeze-01-run-20261127-kit/practice/input \
MAKEFUN_OUTPUT_DIR=out node main.ts
```
