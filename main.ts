// PNG Squeeze — optimal-parse deflate, palette and filter search.
// Written from the design spec for png-squeeze-01-run-20261127.
// One file, node builtins only. No clock, no randomness, no network:
// the output bytes depend only on the input bytes and fixed constants,
// so two runs always write identical files.
//
// Pipeline per instance: decode the stored PNG to RGBA, measure the
// image (opaque / grey / distinct colours / single transparent value),
// pick the cheapest colour form (palette in two orders, grey, RGB,
// grey+alpha, RGBA), filter each candidate with every choice its form
// offers (fixed 0/1/2/4, per-row minsum, pairs and brute for channel
// forms; minsum, fixed 0, pairs and brute for a palette by luminance),
// screen the candidates with zlib level 6, then write the winner with
// an own optimal-parsing deflate (hash chains + three-pass dynamic programming + dynamic Huffman
// per 64 KiB block, fixed Huffman when that is smaller), always
// compared against Node zlib level 9, keeping whichever stream is
// smaller. Every answer is decoded back and compared to the source
// RGBA before it is written; on any failure the instance falls back
// to the house baseline's own shape (RGBA, Paeth, zlib-9), and if
// even that fails, to an exact copy of the input file.

import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateSync, inflateSync } from 'node:zlib';

// ---------------------------------------------------------------------------
// Small fixed tables (RFC 1951)
// ---------------------------------------------------------------------------

const BLOCK_SIZE = 65536;
const MAX_OUTPUT = 4194304;

// Length codes 257..285: base length + extra bits.
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
// Distance codes 0..29: base distance + extra bits.
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

// Lookup: length 3..258 -> code index (0..28) / extra bits;
// distance 1..32768 -> code index (0..29) / extra.
// LEN_CODE holds the code INDEX, not the symbol: the literal/length
// symbol is 257 + LEN_CODE[len]. (It must stay an index: storing
// 257+c in this Uint8Array wrapped mod 256 and shifted every match
// length by one code, corrupting every optimal stream.)
const LEN_CODE = new Uint8Array(259);
const LEN_EXT = new Uint8Array(259);
for (let c = 0; c < 29; c++) {
  const hi = c < 28 ? LEN_BASE[c + 1] : 259;
  for (let l = LEN_BASE[c]; l < hi; l++) { LEN_CODE[l] = c; LEN_EXT[l] = LEN_EXTRA[c]; }
}
const DIST_CODE = new Uint8Array(32769);
const DIST_EXT = new Uint8Array(32769);
for (let c = 0; c < 30; c++) {
  const hi = c < 29 ? DIST_BASE[c + 1] : 32769;
  for (let d = DIST_BASE[c]; d < hi; d++) { DIST_CODE[d] = c; DIST_EXT[d] = DIST_EXTRA[c]; }
}

// Fixed Huffman lengths (RFC 1951 section 3.2.6).
const FIXED_LIT = new Uint8Array(288);
for (let s = 0; s < 144; s++) FIXED_LIT[s] = 8;
for (let s = 144; s < 256; s++) FIXED_LIT[s] = 9;
for (let s = 256; s < 280; s++) FIXED_LIT[s] = 7;
for (let s = 280; s < 288; s++) FIXED_LIT[s] = 8;
const FIXED_DIST = new Uint8Array(30);
for (let s = 0; s < 30; s++) FIXED_DIST[s] = 5;

// Order in which code-length-code lengths are sent (RFC 1951 section 3.2.7).
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

// ---------------------------------------------------------------------------
// Checksums and PNG chunk assembly
// ---------------------------------------------------------------------------

const CRC_TABLE = new Int32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
  CRC_TABLE[n] = c;
}

function crc32(buf: Uint8Array, start: number, end: number): number {
  let c = 0xFFFFFFFF;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xFF] ^ (c >>> 8);
  return (c ^ 0xFFFFFFFF) >>> 0;
}

function adler32(buf: Uint8Array): number {
  const MOD = 65521;
  let a = 1;
  let b = 0;
  let i = 0;
  const n = buf.length;
  while (i < n) {
    const chunk = Math.min(n - i, 5552);
    for (let j = 0; j < chunk; j++) { a += buf[i++]; b += a; }
    a %= MOD;
    b %= MOD;
  }
  return ((b << 16) | a) >>> 0;
}

function chunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, data.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  dv.setUint32(8 + data.length, crc32(out, 4, 8 + data.length));
  return out;
}

function pngOf(width: number, height: number, colorType: number, plte: Uint8Array | null, trns: Uint8Array | null, idat: Uint8Array): Uint8Array {
  const sig = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = new Uint8Array(13);
  const dv = new DataView(ihdr.buffer);
  dv.setUint32(0, width);
  dv.setUint32(4, height);
  ihdr[8] = 8;
  ihdr[9] = colorType;
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;
  const parts: Uint8Array[] = [sig, chunk('IHDR', ihdr)];
  if (plte) parts.push(chunk('PLTE', plte));
  if (trns) parts.push(chunk('tRNS', trns));
  parts.push(chunk('IDAT', idat));
  parts.push(chunk('IEND', new Uint8Array(0)));
  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) { out.set(p, off); off += p.length; }
  return out;
}

// ---------------------------------------------------------------------------
// PNG filters
// ---------------------------------------------------------------------------

function paethPredict(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

// Write one filtered row into `out`. `prev` is the previous row's
// unfiltered samples (all zero for the first row).
// PNG filter: filtered byte = raw byte MINUS the predictor (mod 256).
// All predictors read the RAW row (`row`) and the previous RAW row
// (`prev`); never the already-filtered output bytes.
function filterRow(out: Uint8Array, row: Uint8Array, prev: Uint8Array, bpp: number, f: number): void {
  const n = row.length;
  if (f === 0) { out.set(row); return; }
  if (f === 1) {
    for (let x = 0; x < n; x++) {
      const left = x >= bpp ? row[x - bpp] : 0;
      out[x] = (row[x] - left) & 0xFF;
    }
    return;
  }
  if (f === 2) {
    for (let x = 0; x < n; x++) out[x] = (row[x] - prev[x]) & 0xFF;
    return;
  }
  if (f === 3) {
    for (let x = 0; x < n; x++) {
      const left = x >= bpp ? row[x - bpp] : 0;
      out[x] = (row[x] - ((left + prev[x]) >> 1)) & 0xFF;
    }
    return;
  }
  for (let x = 0; x < n; x++) {
    const a = x >= bpp ? row[x - bpp] : 0;
    const b = prev[x];
    const c = x >= bpp ? prev[x - bpp] : 0;
    out[x] = (row[x] - paethPredict(a, b, c)) & 0xFF;
  }
}

// Sum of absolute values reading each byte as a signed -128..127.
function signedSum(buf: Uint8Array): number {
  let s = 0;
  for (let i = 0; i < buf.length; i++) {
    const v = buf[i];
    s += v >= 128 ? 256 - v : v;
  }
  return s;
}

// How many distinct pairs of neighbouring bytes a filtered row holds.
// `seen` is a shared stamp array and `stamp` must be fresh for this
// row, so a pair counted in an earlier row never counts here.
function pairsOf(row: Uint8Array, seen: Uint32Array, stamp: number): number {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

// Per-row filter-choice modes. `force` 0..4 uses that filter for every
// row. Negative values pick a filter per row: MINSUM by the smallest
// signed sum, PAIRS by the fewest distinct adjacent byte pairs, BRUTE
// by the smallest zlib level-4 stream of the row after the 32 KiB
// already written. Every mode keeps the lowest filter type on a tie.
const FILTER_MINSUM = -1;
const FILTER_PAIRS = -2;
const FILTER_BRUTE = -3;
const BRUTE_CONTEXT = 32768;

// Filter a whole image. See the FILTER_* modes above for what `force`
// selects; `force` 0..4 uses that filter for every row.
function filterImage(samples: Uint8Array, width: number, height: number, bpp: number, force: number): Uint8Array {
  const stride = width * bpp;
  const out = new Uint8Array(height * (stride + 1));
  const trials: Uint8Array[] = [];
  for (let t = 0; t < 5; t++) trials.push(new Uint8Array(stride));
  const seen = new Uint32Array(65536);
  let stamp = 0;
  // Brute trials carry their filter byte, because the zlib stream
  // measured is exactly the bytes that will be written for the row.
  let full: Uint8Array[] | null = null;
  if (force === FILTER_BRUTE) {
    full = [];
    for (let t = 0; t < 5; t++) {
      const r = new Uint8Array(stride + 1);
      r[0] = t;
      full.push(r);
    }
  }
  let prev = new Uint8Array(stride);
  for (let y = 0; y < height; y++) {
    const row = samples.subarray(y * stride, (y + 1) * stride);
    const opos = y * (stride + 1);
    if (force >= 0) {
      filterRow(trials[force], row, prev, bpp, force);
      out[opos] = force;
      out.set(trials[force], opos + 1);
    } else if (force === FILTER_PAIRS) {
      let bestF = 0;
      let bestPairs = Infinity;
      for (let f = 0; f < 5; f++) {
        filterRow(trials[f], row, prev, bpp, f);
        const c = pairsOf(trials[f], seen, ++stamp);
        if (c < bestPairs) { bestPairs = c; bestF = f; }
      }
      out[opos] = bestF;
      out.set(trials[bestF], opos + 1);
    } else if (force === FILTER_BRUTE) {
      const before = out.subarray(Math.max(0, opos - BRUTE_CONTEXT), opos);
      let bestF = 0;
      let bestLen = Infinity;
      for (let f = 0; f < 5; f++) {
        const trial = (full as Uint8Array[])[f];
        filterRow(trial.subarray(1), row, prev, bpp, f);
        const len = before.length === 0
          ? deflateSync(trial, { level: 4, memLevel: 9 }).length
          : deflateSync(trial, { level: 4, memLevel: 9, dictionary: before }).length;
        if (len < bestLen) { bestLen = len; bestF = f; }
      }
      out[opos] = bestF;
      out.set((full as Uint8Array[])[bestF].subarray(1), opos + 1);
    } else {
      let bestF = 0;
      let bestSum = Infinity;
      for (let f = 0; f < 5; f++) {
        filterRow(trials[f], row, prev, bpp, f);
        const s = signedSum(trials[f]);
        if (s < bestSum) { bestSum = s; bestF = f; }
      }
      out[opos] = bestF;
      out.set(trials[bestF], opos + 1);
    }
    prev = row;
  }
  return out;
}

// Undo filters 0..4 for a whole image (bpp bytes per pixel).
function unfilter(raw: Uint8Array, width: number, height: number, bpp: number): Uint8Array {
  const stride = width * bpp;
  const out = new Uint8Array(height * stride);
  const prev = new Uint8Array(stride);
  for (let y = 0; y < height; y++) {
    const f = raw[y * (stride + 1)];
    const rowIn = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    const rowOut = out.subarray(y * stride, (y + 1) * stride);
    if (f === 0) {
      rowOut.set(rowIn);
    } else if (f === 1) {
      for (let x = 0; x < stride; x++) {
        const l = x >= bpp ? rowOut[x - bpp] : 0;
        rowOut[x] = (rowIn[x] + l) & 0xFF;
      }
    } else if (f === 2) {
      for (let x = 0; x < stride; x++) rowOut[x] = (rowIn[x] + prev[x]) & 0xFF;
    } else if (f === 3) {
      for (let x = 0; x < stride; x++) {
        const l = x >= bpp ? rowOut[x - bpp] : 0;
        rowOut[x] = (rowIn[x] + ((l + prev[x]) >> 1)) & 0xFF;
      }
    } else if (f === 4) {
      for (let x = 0; x < stride; x++) {
        const a = x >= bpp ? rowOut[x - bpp] : 0;
        const b = prev[x];
        const c = x >= bpp ? prev[x - bpp] : 0;
        rowOut[x] = (rowIn[x] + paethPredict(a, b, c)) & 0xFF;
      }
    } else {
      throw new Error('bad filter ' + f);
    }
    prev.set(rowOut);
  }
  return out;
}

// ---------------------------------------------------------------------------
// PNG decode (generic, checker-compatible; expands any accepted colour
// type to RGBA, keeping the RGB of fully transparent pixels intact)
// ---------------------------------------------------------------------------

function decodePng(bytes: Uint8Array): { width: number; height: number; rgba: Uint8Array } {
  if (bytes.length < 8 || bytes[0] !== 137 || bytes[1] !== 80 || bytes[2] !== 78 || bytes[3] !== 71 || bytes[4] !== 13 || bytes[5] !== 10 || bytes[6] !== 26 || bytes[7] !== 10) {
    throw new Error('bad PNG signature');
  }
  let pos = 8;
  let width = 0;
  let height = 0;
  let colorType = 0;
  let plte: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idatParts: Uint8Array[] = [];
  let seenIhdr = false;
  while (pos + 8 <= bytes.length) {
    const len = (((bytes[pos] << 24) | (bytes[pos + 1] << 16) | (bytes[pos + 2] << 8) | bytes[pos + 3]) >>> 0);
    if (pos + 12 + len > bytes.length) break;
    const type = String.fromCharCode(bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]);
    const data = bytes.subarray(pos + 8, pos + 8 + len);
    if (type === 'IHDR') {
      seenIhdr = true;
      width = ((data[0] << 24) | (data[1] << 16) | (data[2] << 8) | data[3]) >>> 0;
      height = ((data[4] << 24) | (data[5] << 16) | (data[6] << 8) | data[7]) >>> 0;
      if (data[8] !== 8 || data[10] !== 0 || data[11] !== 0 || data[12] !== 0) throw new Error('unsupported IHDR');
      if (width <= 0 || height <= 0 || width > 100000 || height > 100000) throw new Error('bad size');
      colorType = data[9];
    } else if (type === 'PLTE') {
      plte = data;
    } else if (type === 'tRNS') {
      trns = data;
    } else if (type === 'IDAT') {
      idatParts.push(data);
    } else if (type === 'IEND') {
      break;
    }
    pos += 12 + len;
  }
  if (!seenIhdr || idatParts.length === 0) throw new Error('missing IHDR/IDAT');
  let total = 0;
  for (const p of idatParts) total += p.length;
  const idat = new Uint8Array(total);
  let off = 0;
  for (const p of idatParts) { idat.set(p, off); off += p.length; }
  const bpp = colorType === 0 || colorType === 3 ? 1 : colorType === 4 ? 2 : colorType === 2 ? 3 : 4;
  if (colorType !== 0 && colorType !== 2 && colorType !== 3 && colorType !== 4 && colorType !== 6) throw new Error('bad colour type');
  const stride = width * bpp;
  const raw = inflateSync(idat, { maxOutputLength: height * (stride + 1) + 1 });
  if (raw.length !== height * (stride + 1)) throw new Error('bad raw length');
  let samples: Uint8Array;
  if (colorType === 6) {
    let allZero = true;
    for (let y = 0; y < height; y++) {
      if (raw[y * (stride + 1)] !== 0) { allZero = false; break; }
    }
    if (allZero) {
      samples = new Uint8Array(height * stride);
      for (let y = 0; y < height; y++) samples.set(raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1)), y * stride);
    } else {
      samples = unfilter(raw, width, height, bpp);
    }
    return { width, height, rgba: samples };
  }
  samples = unfilter(raw, width, height, bpp);
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colorType === 0) {
    const key = trns && trns.length >= 2 ? ((trns[0] << 8) | trns[1]) : -1;
    for (let i = 0; i < n; i++) {
      const g = samples[i];
      rgba[i * 4] = g; rgba[i * 4 + 1] = g; rgba[i * 4 + 2] = g;
      rgba[i * 4 + 3] = g === key ? 0 : 255;
    }
  } else if (colorType === 2) {
    const kr = trns && trns.length >= 6 ? ((trns[0] << 8) | trns[1]) : -1;
    const kg = trns && trns.length >= 6 ? ((trns[2] << 8) | trns[3]) : -1;
    const kb = trns && trns.length >= 6 ? ((trns[4] << 8) | trns[5]) : -1;
    for (let i = 0; i < n; i++) {
      const r = samples[i * 3];
      const g = samples[i * 3 + 1];
      const b = samples[i * 3 + 2];
      rgba[i * 4] = r; rgba[i * 4 + 1] = g; rgba[i * 4 + 2] = b;
      rgba[i * 4 + 3] = r === kr && g === kg && b === kb ? 0 : 255;
    }
  } else if (colorType === 3) {
    if (!plte) throw new Error('palette without PLTE');
    for (let i = 0; i < n; i++) {
      const idx = samples[i];
      rgba[i * 4] = plte[idx * 3];
      rgba[i * 4 + 1] = plte[idx * 3 + 1];
      rgba[i * 4 + 2] = plte[idx * 3 + 2];
      rgba[i * 4 + 3] = trns && idx < trns.length ? trns[idx] : 255;
    }
  } else {
    for (let i = 0; i < n; i++) {
      const g = samples[i * 2];
      rgba[i * 4] = g; rgba[i * 4 + 1] = g; rgba[i * 4 + 2] = g;
      rgba[i * 4 + 3] = samples[i * 2 + 1];
    }
  }
  return { width, height, rgba };
}

function bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Image analysis
// ---------------------------------------------------------------------------

interface ColourEntry { word: number; count: number; first: number; }

interface Analysis { opaque: boolean; grey: boolean; colours: ColourEntry[] | null; }

function analyse(rgba: Uint8Array): Analysis {
  const n = rgba.length >> 2;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  let opaque = true;
  let grey = true;
  const map = new Map<number, ColourEntry>();
  let many = false;
  for (let i = 0; i < n; i++) {
    const w = words[i];
    const r = rgba[i * 4];
    const g = rgba[i * 4 + 1];
    const b = rgba[i * 4 + 2];
    const a = rgba[i * 4 + 3];
    if (a !== 255) opaque = false;
    if (r !== g || g !== b) grey = false;
    if (!many) {
      const e = map.get(w);
      if (e) {
        e.count++;
      } else if (map.size < 256) {
        map.set(w, { word: w, count: 1, first: i });
      } else {
        many = true;
      }
    }
  }
  return { opaque, grey, colours: many ? null : Array.from(map.values()) };
}

// The single fully-transparent value, if every non-opaque pixel has
// alpha 0 and all of them share one RGB, and no opaque pixel uses
// that RGB. Null otherwise (including when there is no transparency).
function transparentKey(rgba: Uint8Array): { r: number; g: number; b: number } | null {
  const n = rgba.length >> 2;
  let kr = -1;
  let kg = -1;
  let kb = -1;
  let hasTransparent = false;
  for (let i = 0; i < n; i++) {
    const a = rgba[i * 4 + 3];
    if (a === 0) {
      const r = rgba[i * 4];
      const g = rgba[i * 4 + 1];
      const b = rgba[i * 4 + 2];
      if (!hasTransparent) {
        kr = r; kg = g; kb = b;
        hasTransparent = true;
      } else if (r !== kr || g !== kg || b !== kb) {
        return null;
      }
    } else if (a !== 255) {
      return null;
    }
  }
  if (!hasTransparent) return null;
  for (let i = 0; i < n; i++) {
    if (rgba[i * 4 + 3] === 255 && rgba[i * 4] === kr && rgba[i * 4 + 1] === kg && rgba[i * 4 + 2] === kb) return null;
  }
  return { r: kr, g: kg, b: kb };
}

// ---------------------------------------------------------------------------
// Colour forms: palette, grey, RGB
// ---------------------------------------------------------------------------

interface Form { colorType: number; bpp: number; plte: Uint8Array | null; trns: Uint8Array | null; chainLimit: number; }

// Build one palette ordering. Transparent entries come first (alpha
// ascending), then opaque entries by count or by luminance; ties break
// by the raw word so the order is fully deterministic.
function paletteForm(rgba: Uint8Array, entries: ColourEntry[], order: string): { plte: Uint8Array; trns: Uint8Array | null; indices: Uint8Array } {
  const sorted = entries.slice();
  sorted.sort((a, b) => {
    const aa = rgba[a.first * 4 + 3];
    const ab = rgba[b.first * 4 + 3];
    const aT = aa < 255;
    const bT = ab < 255;
    if (aT !== bT) return aT ? -1 : 1;
    if (aT) {
      if (aa !== ab) return aa - ab;
      return a.word - b.word;
    }
    if (order === 'count') {
      if (a.count !== b.count) return b.count - a.count;
      return a.word - b.word;
    }
    const la = 299 * rgba[a.first * 4] + 587 * rgba[a.first * 4 + 1] + 114 * rgba[a.first * 4 + 2];
    const lb = 299 * rgba[b.first * 4] + 587 * rgba[b.first * 4 + 1] + 114 * rgba[b.first * 4 + 2];
    if (la !== lb) return la - lb;
    return a.word - b.word;
  });
  const plte = new Uint8Array(sorted.length * 3);
  const idx = new Map<number, number>();
  let lastNonOpaque = -1;
  for (let i = 0; i < sorted.length; i++) {
    const e = sorted[i];
    plte[i * 3] = rgba[e.first * 4];
    plte[i * 3 + 1] = rgba[e.first * 4 + 1];
    plte[i * 3 + 2] = rgba[e.first * 4 + 2];
    idx.set(e.word, i);
    if (rgba[e.first * 4 + 3] < 255) lastNonOpaque = i;
  }
  let trns: Uint8Array | null = null;
  if (lastNonOpaque >= 0) {
    trns = new Uint8Array(lastNonOpaque + 1);
    for (let i = 0; i <= lastNonOpaque; i++) trns[i] = rgba[sorted[i].first * 4 + 3];
  }
  const n = rgba.length >> 2;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = idx.get(words[i]) as number;
  return { plte, trns, indices };
}

function greyForm(key: { r: number; g: number; b: number } | null, opaque: boolean): Form {
  if (opaque || key) {
    let trns: Uint8Array | null = null;
    if (key) {
      trns = new Uint8Array(2);
      trns[0] = 0;
      trns[1] = key.r;
    }
    return { colorType: 0, bpp: 1, plte: null, trns, chainLimit: 32 }; // [C1] v2 round 2: 16 -> 32
  }
  return { colorType: 4, bpp: 2, plte: null, trns: null, chainLimit: 32 }; // [C1] v2 round 2: 16 -> 32
}

function rgbForm(key: { r: number; g: number; b: number } | null, opaque: boolean): Form {
  if (opaque || key) {
    let trns: Uint8Array | null = null;
    if (key) {
      trns = new Uint8Array(6);
      trns[1] = key.r;
      trns[3] = key.g;
      trns[5] = key.b;
    }
    return { colorType: 2, bpp: 3, plte: null, trns, chainLimit: 8 }; // [C1] v2 round 2: 8 -> 32; round 3: 32 -> 16; round 4: 16 -> 8
  }
  return { colorType: 6, bpp: 4, plte: null, trns: null, chainLimit: 16 }; // [C1] v2 round 2: 16 -> 64; round 3: 64 -> 32; round 4: 32 -> 16
}

// Unfiltered samples for a channel form (palette uses indices).
function samplesFor(colorType: number, rgba: Uint8Array, indices: Uint8Array | null): Uint8Array {
  const n = rgba.length >> 2;
  if (colorType === 6) return rgba;
  if (colorType === 3) return indices as Uint8Array;
  if (colorType === 0) {
    const s = new Uint8Array(n);
    for (let i = 0; i < n; i++) s[i] = rgba[i * 4];
    return s;
  }
  if (colorType === 2) {
    const s = new Uint8Array(n * 3);
    for (let i = 0; i < n; i++) {
      s[i * 3] = rgba[i * 4];
      s[i * 3 + 1] = rgba[i * 4 + 1];
      s[i * 3 + 2] = rgba[i * 4 + 2];
    }
    return s;
  }
  const s = new Uint8Array(n * 2);
  for (let i = 0; i < n; i++) {
    s[i * 2] = rgba[i * 4];
    s[i * 2 + 1] = rgba[i * 4 + 3];
  }
  return s;
}

// ---------------------------------------------------------------------------
// Huffman codes (length-limited to 15, zlib gen_bitlen style)
// ---------------------------------------------------------------------------

interface HNode { f: number; ord: number; sym: number; left: number; right: number; }

function huffLengths(freq: Uint32Array, maxLen: number): Uint8Array {
  const n = freq.length;
  const lens = new Uint8Array(n);
  const syms: number[] = [];
  for (let s = 0; s < n; s++) if (freq[s] > 0) syms.push(s);
  if (syms.length === 0) syms.push(0);
  if (syms.length === 1) {
    const dummy = syms[0] === 0 ? 1 : 0;
    syms.push(dummy);
  }
  const nodes: HNode[] = [];
  const leafIdx = new Int32Array(n).fill(-1);
  for (const s of syms) {
    leafIdx[s] = nodes.length;
    nodes.push({ f: freq[s], ord: s, sym: s, left: -1, right: -1 });
  }
  const less = (a: number, b: number): boolean => nodes[a].f < nodes[b].f || (nodes[a].f === nodes[b].f && nodes[a].ord < nodes[b].ord);
  const heap: number[] = nodes.map((_, i) => i);
  const siftDown = (i: number): void => {
    for (;;) {
      const l = i * 2 + 1;
      const r = l + 1;
      let m = i;
      if (l < heap.length && less(heap[l], heap[m])) m = l;
      if (r < heap.length && less(heap[r], heap[m])) m = r;
      if (m === i) break;
      const t = heap[i]; heap[i] = heap[m]; heap[m] = t;
      i = m;
    }
  };
  for (let i = (heap.length >> 1) - 1; i >= 0; i--) siftDown(i);
  const pop = (): number => {
    const top = heap[0];
    const last = heap.pop() as number;
    if (heap.length > 0) {
      heap[0] = last;
      siftDown(0);
    }
    return top;
  };
  const push = (v: number): void => {
    heap.push(v);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!less(heap[i], heap[p])) break;
      const t = heap[i]; heap[i] = heap[p]; heap[p] = t;
      i = p;
    }
  };
  let nextOrd = n;
  while (heap.length > 1) {
    const a = pop();
    const b = pop();
    nodes.push({ f: nodes[a].f + nodes[b].f, ord: nextOrd++, sym: -1, left: a, right: b });
    push(nodes.length - 1);
  }
  const root = heap[0];
  const depth = new Int32Array(nodes.length);
  const stack: number[] = [root];
  depth[root] = 0;
  while (stack.length > 0) {
    const u = stack.pop() as number;
    const d = depth[u] + 1;
    const nd = nodes[u];
    if (nd.left >= 0) { depth[nd.left] = d; stack.push(nd.left); }
    if (nd.right >= 0) { depth[nd.right] = d; stack.push(nd.right); }
  }
  const blCount = new Int32Array(maxLen + 1);
  let overflow = 0;
  for (const s of syms) {
    let d = depth[leafIdx[s]];
    if (d > maxLen) { d = maxLen; overflow++; }
    if (d < 1) d = 1;
    lens[s] = d;
    blCount[d]++;
  }
  while (overflow > 0) {
    let bits = maxLen - 1;
    while (bits > 0 && blCount[bits] === 0) bits--;
    if (bits < 1) break;
    blCount[bits]--;
    blCount[bits + 1] += 2;
    blCount[maxLen]--;
    overflow -= 2;
  }
  // Give the shortest lengths to the most frequent symbols.
  const order = syms.slice().sort((a, b) => (freq[b] - freq[a]) || (a - b));
  let idx = 0;
  for (let bits = 1; bits <= maxLen; bits++) {
    const c = blCount[bits];
    for (let k = 0; k < c && idx < order.length; k++) lens[order[idx++]] = bits;
  }
  return lens;
}

// Kraft sum must be exactly 2^maxLen for a complete prefix code.
function kraftOk(lens: Uint8Array, maxLen: number): boolean {
  let sum = 0;
  for (let i = 0; i < lens.length; i++) if (lens[i] > 0) sum += 1 << (maxLen - lens[i]);
  return sum === (1 << maxLen);
}

// Canonical codes in symbol order, plus bit-reversed copies for the
// LSB-first bit writer.
function canonicalCodes(lens: Uint8Array): { codes: Uint32Array; rev: Uint32Array } {
  let maxLen = 0;
  for (let i = 0; i < lens.length; i++) if (lens[i] > maxLen) maxLen = lens[i];
  const blCount = new Int32Array(maxLen + 1);
  for (let i = 0; i < lens.length; i++) if (lens[i] > 0) blCount[lens[i]]++;
  const nextCode = new Int32Array(maxLen + 1);
  let code = 0;
  for (let bits = 1; bits <= maxLen; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const codes = new Uint32Array(lens.length);
  const rev = new Uint32Array(lens.length);
  for (let s = 0; s < lens.length; s++) {
    const l = lens[s];
    if (l > 0) {
      codes[s] = nextCode[l]++;
      let r = 0;
      for (let i = 0; i < l; i++) r = (r << 1) | ((codes[s] >> i) & 1);
      rev[s] = r;
    }
  }
  return { codes, rev };
}

const FIXED_CODES = canonicalCodes(FIXED_LIT);
const FIXED_DIST_CODES = canonicalCodes(FIXED_DIST);

// ---------------------------------------------------------------------------
// Bit writer (LSB-first accumulator)
// ---------------------------------------------------------------------------

interface Writer { buf: Uint8Array; pos: number; bitBuf: number; bitCnt: number; }

function newWriter(size: number): Writer {
  return { buf: new Uint8Array(Math.max(1024, size)), pos: 0, bitBuf: 0, bitCnt: 0 };
}

function wGrow(w: Writer, need: number): void {
  if (w.pos + need <= w.buf.length) return;
  let ns = w.buf.length * 2;
  while (ns < w.pos + need) ns *= 2;
  const nb = new Uint8Array(ns);
  nb.set(w.buf.subarray(0, w.pos));
  w.buf = nb;
}

function wPutBits(w: Writer, value: number, len: number): void {
  if (len === 0) return;
  w.bitBuf |= (value & ((1 << len) - 1)) << w.bitCnt;
  w.bitCnt += len;
  while (w.bitCnt >= 8) {
    wGrow(w, 1);
    w.buf[w.pos++] = w.bitBuf & 0xFF;
    w.bitBuf >>>= 8;
    w.bitCnt -= 8;
  }
}

function wAlign(w: Writer): void {
  if (w.bitCnt > 0) {
    wGrow(w, 1);
    w.buf[w.pos++] = w.bitBuf & 0xFF;
    w.bitBuf = 0;
    w.bitCnt = 0;
  }
}

// ---------------------------------------------------------------------------
// Dynamic Huffman header
// ---------------------------------------------------------------------------

interface RleOp { sym: number; extra: number; extraBits: number; }
interface DynHeader { litCount: number; distCount: number; hclen: number; clLens: Uint8Array; ops: RleOp[]; bits: number; }

// Build the dynamic header description for the given literal/length
// and distance code lengths. Returns null if the lengths do not form
// complete prefix codes (caller then falls back to fixed Huffman).
function dynamicHeader(litLens: Uint8Array, distLens: Uint8Array): DynHeader | null {
  if (!kraftOk(litLens, 15) || !kraftOk(distLens, 15)) return null;
  let litCount = 286;
  while (litCount > 257 && litLens[litCount - 1] === 0) litCount--;
  let distCount = 30;
  while (distCount > 1 && distLens[distCount - 1] === 0) distCount--;
  const seqLen = litCount + distCount;
  const get = (k: number): number => (k < litCount ? litLens[k] : distLens[k - litCount]);
  const ops: RleOp[] = [];
  let i = 0;
  while (i < seqLen) {
    const v = get(i);
    let run = 1;
    while (i + run < seqLen && get(i + run) === v) run++;
    if (v === 0) {
      let rem = run;
      while (rem > 0) {
        if (rem >= 11) {
          const c = Math.min(rem, 138);
          ops.push({ sym: 18, extra: c - 11, extraBits: 7 });
          rem -= c;
        } else if (rem >= 3) {
          const c = Math.min(rem, 10);
          ops.push({ sym: 17, extra: c - 3, extraBits: 3 });
          rem -= c;
        } else {
          for (let k = 0; k < rem; k++) ops.push({ sym: 0, extra: 0, extraBits: 0 });
          rem = 0;
        }
      }
    } else {
      ops.push({ sym: v, extra: 0, extraBits: 0 });
      let rem = run - 1;
      while (rem > 0) {
        if (rem >= 3) {
          const c = Math.min(rem, 6);
          ops.push({ sym: 16, extra: c - 3, extraBits: 2 });
          rem -= c;
        } else {
          for (let k = 0; k < rem; k++) ops.push({ sym: v, extra: 0, extraBits: 0 });
          rem = 0;
        }
      }
    }
    i += run;
  }
  const clFreq = new Uint32Array(19);
  for (const op of ops) clFreq[op.sym]++;
  const clLens = huffLengths(clFreq, 7);
  if (!kraftOk(clLens, 7)) return null;
  let hclen = 4;
  for (let k = 18; k >= 4; k--) {
    if (clLens[CL_ORDER[k]] > 0) { hclen = k + 1; break; }
  }
  let bits = 5 + 5 + 4 + 3 * hclen;
  for (const op of ops) bits += clLens[op.sym] + op.extraBits;
  return { litCount, distCount, hclen, clLens, ops, bits };
}

// ---------------------------------------------------------------------------
// Optimal deflate: hash chains + three-iteration optimal parse per block
// ---------------------------------------------------------------------------

const HEAD = new Int32Array(32768);
let PREV: Int32Array = new Int32Array(BLOCK_SIZE);
const BEST_LEN = new Uint16Array(BLOCK_SIZE);
const BEST_DIST = new Uint16Array(BLOCK_SIZE);
const DP = new Int32Array(BLOCK_SIZE + 1);
const DP_PREV = new Int32Array(BLOCK_SIZE + 1);
const DP_OLEN = new Int16Array(BLOCK_SIZE + 1);
const DP_ODIST = new Uint16Array(BLOCK_SIZE + 1);
const OP1K = new Uint8Array(BLOCK_SIZE);
const OP1V = new Uint16Array(BLOCK_SIZE);
const OP1D = new Uint16Array(BLOCK_SIZE);
const OP2K = new Uint8Array(BLOCK_SIZE);
const OP2V = new Uint16Array(BLOCK_SIZE);
const OP2D = new Uint16Array(BLOCK_SIZE);
const OP3K = new Uint8Array(BLOCK_SIZE); // [C2] v2 round 2: parse 3 ops
const OP3V = new Uint16Array(BLOCK_SIZE); // [C2] v2 round 2: parse 3 ops
const OP3D = new Uint16Array(BLOCK_SIZE); // [C2] v2 round 2: parse 3 ops
const F1L = new Uint32Array(286);
const F1D = new Uint32Array(30);
const F2L = new Uint32Array(286);
const F2D = new Uint32Array(30);
const F3L = new Uint32Array(286); // [C2] v2 round 2: parse 3 frequencies
const F3D = new Uint32Array(30); // [C2] v2 round 2: parse 3 frequencies
// [C2] v2 round 2: DP cost arrays. huffLengths gives length 0 to
// symbols absent from a parse, which would make runDP treat them as
// free; the DP instead pays the fixed-Huffman length for those
// symbols. These scratch arrays are filled from a parse's lengths
// before each DP run and never feed dynamicHeader's Kraft check.
const DPL = new Uint8Array(286);
const DPD = new Uint8Array(30);

// Pass A: for every position in [start, end), find the longest match
// (length + distance) by walking the hash chain, most recent first.
// Every position is inserted into the chain after it is searched, so
// the window stays global across blocks.
function scanBlock(data: Uint8Array, start: number, end: number, chainLimit: number): void {
  for (let i = start; i < end; i++) {
    let bestLen = 0;
    let bestDist = 0;
    let hh = -1;
    if (i + 2 < data.length) hh = ((data[i] << 10) ^ (data[i + 1] << 5) ^ data[i + 2]) & 32767;
    if (hh >= 0 && i + 3 <= end) {
      let cand = HEAD[hh];
      let tries = 0;
      while (cand >= 0 && tries < chainLimit) {
        const dist = i - cand;
        if (dist > 32768) break;
        if (data[cand] === data[i] && data[cand + 1] === data[i + 1] && data[cand + 2] === data[i + 2]) {
          let len = 3;
          const maxLen = Math.min(258, end - i);
          while (len < maxLen && data[cand + len] === data[i + len]) len++;
          if (len > bestLen) { bestLen = len; bestDist = dist; }
        }
        if (bestLen >= 64) break;
        cand = PREV[cand];
        tries++;
      }
    }
    if (hh >= 0) {
      PREV[i] = HEAD[hh];
      HEAD[hh] = i;
    }
    BEST_LEN[i - start] = bestLen;
    BEST_DIST[i - start] = bestDist;
  }
}

// Pass B: optimal parse of one block with the given code lengths.
// Costs are in 1/16-bit units. Ops are written into kind/val/dist in
// reverse order (backtrack order); returns the op count.
function runDP(data: Uint8Array, start: number, end: number, litLen: Uint8Array, distLen: Uint8Array, kind: Uint8Array, val: Uint16Array, dist: Uint16Array): number {
  const n = end - start;
  for (let i = 0; i <= n; i++) DP[i] = 0x3FFFFFFF;
  DP[0] = 0;
  for (let i = 0; i < n; i++) {
    const base = DP[i];
    if (base === 0x3FFFFFFF) continue;
    const li = start + i;
    const nc = base + litLen[data[li]] * 16;
    if (nc < DP[i + 1]) {
      DP[i + 1] = nc;
      DP_PREV[i + 1] = i;
      DP_OLEN[i + 1] = 0;
    }
    const ml = BEST_LEN[i];
    if (ml >= 3) {
      const d = BEST_DIST[i];
      const mc = base + (litLen[257 + LEN_CODE[ml]] + LEN_EXT[ml] + distLen[DIST_CODE[d]] + DIST_EXT[d]) * 16;
      const j = i + ml;
      if (mc < DP[j]) {
        DP[j] = mc;
        DP_PREV[j] = i;
        DP_OLEN[j] = ml;
        DP_ODIST[j] = d;
      }
    }
  }
  let count = 0;
  let i = n;
  while (i > 0) {
    const p = DP_PREV[i];
    const l = DP_OLEN[i];
    if (l === 0) {
      kind[count] = 0;
      val[count] = data[start + p];
      dist[count] = 0;
    } else {
      kind[count] = 1;
      val[count] = l;
      dist[count] = DP_ODIST[i];
    }
    count++;
    i = p;
  }
  return count;
}

function countFreq(kind: Uint8Array, val: Uint16Array, dist: Uint16Array, count: number, litFreq: Uint32Array, distFreq: Uint32Array): void {
  litFreq.fill(0);
  distFreq.fill(0);
  for (let k = 0; k < count; k++) {
    if (kind[k] === 0) {
      litFreq[val[k]]++;
    } else {
      const len = val[k];
      litFreq[257 + LEN_CODE[len]]++;
      distFreq[DIST_CODE[dist[k]]]++;
    }
  }
  litFreq[256] = 1;
}

function bodyBits(litFreq: Uint32Array, distFreq: Uint32Array, litLens: Uint8Array, distLens: Uint8Array): number {
  let b = 0;
  for (let s = 0; s < 286; s++) if (litFreq[s] !== 0) b += litFreq[s] * litLens[s];
  for (let d = 0; d < 30; d++) if (distFreq[d] !== 0) b += distFreq[d] * distLens[d];
  return b;
}

function emitBlock(w: Writer, kind: Uint8Array, val: Uint16Array, dist: Uint16Array, count: number, litLens: Uint8Array, distLens: Uint8Array, isLast: boolean, hdr: DynHeader | null): void {
  wPutBits(w, isLast ? 1 : 0, 1);
  let litCodes;
  let distCodes;
  if (hdr) {
    wPutBits(w, 2, 2);
    wPutBits(w, hdr.litCount - 257, 5);
    wPutBits(w, hdr.distCount - 1, 5);
    wPutBits(w, hdr.hclen - 4, 4);
    for (let k = 0; k < hdr.hclen; k++) wPutBits(w, hdr.clLens[CL_ORDER[k]], 3);
    const cl = canonicalCodes(hdr.clLens);
    for (const op of hdr.ops) {
      wPutBits(w, cl.rev[op.sym], hdr.clLens[op.sym]);
      if (op.extraBits > 0) wPutBits(w, op.extra, op.extraBits);
    }
    litCodes = canonicalCodes(litLens);
    distCodes = canonicalCodes(distLens);
  } else {
    wPutBits(w, 1, 2);
    litCodes = FIXED_CODES;
    distCodes = FIXED_DIST_CODES;
  }
  for (let k = count - 1; k >= 0; k--) {
    if (kind[k] === 0) {
      const b = val[k];
      wPutBits(w, litCodes.rev[b], litLens[b]);
    } else {
      const len = val[k];
      const lc = LEN_CODE[len];
      wPutBits(w, litCodes.rev[257 + lc], litLens[257 + lc]);
      wPutBits(w, len - LEN_BASE[lc], LEN_EXT[len]);
      const d = dist[k];
      const dc = DIST_CODE[d];
      wPutBits(w, distCodes.rev[dc], distLens[dc]);
      wPutBits(w, d - DIST_BASE[dc], DIST_EXT[d]);
    }
  }
  wPutBits(w, litCodes.rev[256], litLens[256]);
}

// [C2] v2 round 2: build a DP cost array from Huffman lengths: a
// symbol with length 0 (absent from the parse) costs its
// fixed-Huffman length, never 0. `lens` itself is never patched —
// it still feeds dynamicHeader's Kraft check.
function dpLens(lens: Uint8Array, fixed: Uint8Array, out: Uint8Array): void {
  for (let s = 0; s < lens.length; s++) out[s] = lens[s] === 0 ? fixed[s] : lens[s];
}

function compressBlock(data: Uint8Array, start: number, end: number, chainLimit: number, isLast: boolean, w: Writer): void {
  if (PREV.length < data.length) PREV = new Int32Array(data.length);
  scanBlock(data, start, end, chainLimit);
  const c1 = runDP(data, start, end, FIXED_LIT, FIXED_DIST, OP1K, OP1V, OP1D);
  countFreq(OP1K, OP1V, OP1D, c1, F1L, F1D);
  const litLens1 = huffLengths(F1L, 15);
  const distLens1 = huffLengths(F1D, 15);
  // [C2] v2 round 2: parse 2 runs on DP cost arrays, not on the raw
  // lengths: a symbol absent from parse 1 costs its fixed-Huffman
  // length, never 0.
  dpLens(litLens1, FIXED_LIT, DPL);
  dpLens(distLens1, FIXED_DIST, DPD);
  const c2 = runDP(data, start, end, DPL, DPD, OP2K, OP2V, OP2D);
  countFreq(OP2K, OP2V, OP2D, c2, F2L, F2D);
  const litLens2 = huffLengths(F2L, 15);
  const distLens2 = huffLengths(F2D, 15);
  // [C2] v2 round 2: a 3rd iteration (parse 2's frequencies ->
  // lengths -> parse 3); the best of 6 combos (3 parses x
  // {fixed, dynamic}) is emitted.
  dpLens(litLens2, FIXED_LIT, DPL);
  dpLens(distLens2, FIXED_DIST, DPD);
  const c3 = runDP(data, start, end, DPL, DPD, OP3K, OP3V, OP3D);
  countFreq(OP3K, OP3V, OP3D, c3, F3L, F3D);
  const litLens3 = huffLengths(F3L, 15);
  const distLens3 = huffLengths(F3D, 15);
  const b1f = 3 + bodyBits(F1L, F1D, FIXED_LIT, FIXED_DIST);
  const h1 = dynamicHeader(litLens1, distLens1);
  const b1d = h1 ? 3 + h1.bits + bodyBits(F1L, F1D, litLens1, distLens1) : Infinity;
  const b2f = 3 + bodyBits(F2L, F2D, FIXED_LIT, FIXED_DIST);
  const h2 = dynamicHeader(litLens2, distLens2);
  const b2d = h2 ? 3 + h2.bits + bodyBits(F2L, F2D, litLens2, distLens2) : Infinity;
  const b3f = 3 + bodyBits(F3L, F3D, FIXED_LIT, FIXED_DIST);
  const h3 = dynamicHeader(litLens3, distLens3);
  const b3d = h3 ? 3 + h3.bits + bodyBits(F3L, F3D, litLens3, distLens3) : Infinity;
  // Later parses first on ties (strict < keeps the earliest, best
  // parse); dynamic before fixed within a parse.
  let best = b3d;
  let pick = 0;
  if (b3f < best) { best = b3f; pick = 1; }
  if (b2d < best) { best = b2d; pick = 2; }
  if (b2f < best) { best = b2f; pick = 3; }
  if (b1d < best) { best = b1d; pick = 4; }
  if (b1f < best) { best = b1f; pick = 5; }
  if (pick === 0) emitBlock(w, OP3K, OP3V, OP3D, c3, litLens3, distLens3, isLast, h3);
  else if (pick === 1) emitBlock(w, OP3K, OP3V, OP3D, c3, FIXED_LIT, FIXED_DIST, isLast, null);
  else if (pick === 2) emitBlock(w, OP2K, OP2V, OP2D, c2, litLens2, distLens2, isLast, h2);
  else if (pick === 3) emitBlock(w, OP2K, OP2V, OP2D, c2, FIXED_LIT, FIXED_DIST, isLast, null);
  else if (pick === 4) emitBlock(w, OP1K, OP1V, OP1D, c1, litLens1, distLens1, isLast, h1);
  else emitBlock(w, OP1K, OP1V, OP1D, c1, FIXED_LIT, FIXED_DIST, isLast, null);
}

function optimalDeflate(filtered: Uint8Array, chainLimit: number): Uint8Array {
  // Zlib header 0x78 0x9C: deflate, 32 KiB window, default compression.
  // The bit stream that follows starts byte-aligned, so the header is
  // written as plain bytes ahead of the bit writer's output.
  HEAD.fill(-1);
  const w = newWriter(filtered.length + 64);
  let start = 0;
  while (start < filtered.length) {
    const end = Math.min(start + BLOCK_SIZE, filtered.length);
    compressBlock(filtered, start, end, chainLimit, end === filtered.length, w);
    start = end;
  }
  wAlign(w);
  const body = w.buf.subarray(0, w.pos);
  const out = new Uint8Array(2 + body.length + 4);
  out[0] = 0x78;
  out[1] = 0x9C;
  out.set(body, 2);
  const ad = adler32(filtered);
  out[2 + body.length] = (ad >>> 24) & 0xFF;
  out[3 + body.length] = (ad >>> 16) & 0xFF;
  out[4 + body.length] = (ad >>> 8) & 0xFF;
  out[5 + body.length] = ad & 0xFF;
  return out;
}

// ---------------------------------------------------------------------------
// Per-instance encoder: forms, screening, optimal deflate, zlib-9 pick
// ---------------------------------------------------------------------------

interface ScreenEntry { form: Form; filtered: Uint8Array; score: number; }

function pngTotalSize(form: Form, streamLen: number): number {
  let t = 8 + 25 + 12 + streamLen + 12;
  if (form.plte) t += 12 + form.plte.length;
  if (form.trns) t += 12 + form.trns.length;
  return t;
}

function encodeImage(rgba: Uint8Array, width: number, height: number): Uint8Array {
  const a = analyse(rgba);
  const key = a.opaque ? null : transparentKey(rgba);
  const screens: ScreenEntry[] = [];
  const addScreen = (form: Form, filtered: Uint8Array): void => {
    const z = deflateSync(filtered, { level: 6, memLevel: 8 });
    let extra = 0;
    if (form.plte) extra += 12 + form.plte.length;
    if (form.trns) extra += 12 + form.trns.length;
    screens.push({ form, filtered, score: z.length + extra });
  };
  // Screen every filter choice a form offers. Channel forms (grey, RGB,
  // grey+alpha, RGBA) try fixed 0/1/2/4, minsum, pairs and brute; a
  // palette by luminance adds pairs and brute to its minsum and fixed-0;
  // a palette by count keeps minsum and fixed-0. The screen's zlib-6
  // score decides and the first on a tie wins, so extra candidates can
  // only help, never hurt, the choice.
  const addChannelScreens = (form: Form, samples: Uint8Array): void => {
    for (const f of [0, 1, 2, 4]) addScreen(form, filterImage(samples, width, height, form.bpp, f));
    addScreen(form, filterImage(samples, width, height, form.bpp, FILTER_MINSUM));
    addScreen(form, filterImage(samples, width, height, form.bpp, FILTER_PAIRS));
    addScreen(form, filterImage(samples, width, height, form.bpp, FILTER_BRUTE));
  };
  if (a.colours) {
    for (const order of ['count', 'luminance']) {
      const pal = paletteForm(rgba, a.colours, order);
      const form: Form = { colorType: 3, bpp: 1, plte: pal.plte, trns: pal.trns, chainLimit: 64 }; // [C1] v2 round 2: 32 -> 64
      addScreen(form, filterImage(pal.indices, width, height, 1, FILTER_MINSUM));
      addScreen(form, filterImage(pal.indices, width, height, 1, 0));
      if (order === 'luminance') {
        addScreen(form, filterImage(pal.indices, width, height, 1, FILTER_PAIRS));
        addScreen(form, filterImage(pal.indices, width, height, 1, FILTER_BRUTE));
      }
    }
    if (a.grey) {
      const form = greyForm(key, a.opaque);
      addChannelScreens(form, samplesFor(form.colorType, rgba, null));
    }
  } else if (a.grey) {
    const form = greyForm(key, a.opaque);
    addChannelScreens(form, samplesFor(form.colorType, rgba, null));
  } else {
    const form = rgbForm(key, a.opaque);
    addChannelScreens(form, samplesFor(form.colorType, rgba, null));
  }
  // [D] reverted in v2 round 3 (wall trim): the top-3 rule cost 1-2
  // extra optimalDeflate runs per instance and pushed the wall to
  // 83 s. Restored the v1 rule: the screening winner plus the best
  // runner-up, and only if the runner-up's screen score is within
  // 2% of the winner's. The first wins on a tie (strict <).
  let wi = 0;
  for (let i = 1; i < screens.length; i++) if (screens[i].score < screens[wi].score) wi = i;
  let ri = -1;
  for (let i = 0; i < screens.length; i++) {
    if (i === wi) continue;
    if (ri < 0 || screens[i].score < screens[ri].score) ri = i;
  }
  const tryStream = (entry: ScreenEntry): { entry: ScreenEntry; stream: Uint8Array; total: number } => {
    let stream: Uint8Array;
    try {
      stream = optimalDeflate(entry.filtered, entry.form.chainLimit);
    } catch {
      stream = deflateSync(entry.filtered, { level: 9 });
    }
    return { entry, stream, total: pngTotalSize(entry.form, stream.length) };
  };
  let best = tryStream(screens[wi]);
  if (ri >= 0 && screens[ri].score * 100 <= screens[wi].score * 102) {
    const alt = tryStream(screens[ri]);
    if (alt.total < best.total) best = alt;
  }
  const z9 = deflateSync(best.entry.filtered, { level: 9 });
  let stream = best.stream;
  if (z9.length < stream.length) stream = z9;
  return pngOf(width, height, best.entry.form.colorType, best.entry.form.plte, best.entry.form.trns, stream);
}

// House baseline shape: RGBA, Paeth on every row, zlib level 9.
function fallbackEncode(rgba: Uint8Array, width: number, height: number): Uint8Array {
  const filtered = filterImage(rgba, width, height, 4, 4);
  const stream = deflateSync(filtered, { level: 9 });
  return pngOf(width, height, 6, null, null, stream);
}

// ---------------------------------------------------------------------------
// Driver: one run over the whole set, per-instance fail-safe
// ---------------------------------------------------------------------------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const inPath = join(I, id, 'image.png');
  const outDir = join(O, id);
  let inputBytes: Uint8Array | null = null;
  try {
    inputBytes = readFileSync(inPath);
  } catch {
    continue;
  }
  let out: Uint8Array | null = null;
  try {
    const dec = decodePng(inputBytes);
    const png = encodeImage(dec.rgba, dec.width, dec.height);
    const back = decodePng(png);
    if (back.width !== dec.width || back.height !== dec.height || png.length > MAX_OUTPUT || !bytesEqual(back.rgba, dec.rgba)) {
      throw new Error('self-check failed');
    }
    out = png;
  } catch {
    try {
      const dec = decodePng(inputBytes);
      const fb = fallbackEncode(dec.rgba, dec.width, dec.height);
      const back = decodePng(fb);
      if (back.width !== dec.width || back.height !== dec.height || !bytesEqual(back.rgba, dec.rgba)) {
        throw new Error('fallback self-check failed');
      }
      out = fb;
    } catch {
      out = inputBytes;
    }
  }
  mkdirSync(outDir, { recursive: true });
  writeFileSync(join(outDir, 'image.png'), out);
}
