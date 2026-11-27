// deflate.mjs
//
// A from-scratch DEFLATE encoder (RFC 1951) wrapped as a zlib stream
// (RFC 1950), written for the png-squeeze bounty. It parses the input
// twice: a cheap greedy pass with fixed-Huffman costs to estimate symbol
// frequencies, then an optimal-parsing dynamic-programming pass scored
// with the real code lengths from the first pass. The parsed symbols are
// emitted in blocks of at most 100000 symbols, each block choosing the
// cheaper of a dynamic-Huffman and a fixed-Huffman encoding by exact bit
// count. Everything is deterministic: no clock, no randomness, and every
// search bound is a fixed constant.
//
// The encoder never trusts its own output blindly: the caller (main.ts)
// inflates the stream it returns and falls back to zlib when the bytes
// do not round-trip, so an encoder bug costs score, never correctness.

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];

// Length symbol, extra value and distance symbol, extra value lookups.
const LEN_SYM = new Int32Array(259);
const LEN_VAL = new Int32Array(259);
for (let i = 0; i < 29; i++) {
  const top = Math.min(258, LEN_BASE[i] + (1 << LEN_EXTRA[i]) - 1);
  for (let l = LEN_BASE[i]; l <= top; l++) {
    LEN_SYM[l] = 257 + i;
    LEN_VAL[l] = l - LEN_BASE[i];
  }
}
LEN_SYM[258] = 285;
LEN_VAL[258] = 0;

const DIST_SYM = new Int32Array(32769);
const DIST_VAL = new Int32Array(32769);
for (let i = 0; i < 30; i++) {
  const top = Math.min(32768, DIST_BASE[i] + (1 << DIST_EXTRA[i]) - 1);
  for (let d = DIST_BASE[i]; d <= top; d++) {
    DIST_SYM[d] = i;
    DIST_VAL[d] = d - DIST_BASE[i];
  }
}

// The bucket-end lengths a match of length L may be shortened to: the
// largest eight length-code boundaries at or below L (plus L itself, so
// a match can always be taken whole). Shortening a match only pays when
// a better match starts a few bytes later, so the small boundaries are
// the ones worth dropping; capping the fan-out keeps the DP fast.
const LEN_BUCKET_ENDS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LENGTH_ENDS = new Array(259);
for (let l = 3; l <= 258; l++) {
  let ends = LEN_BUCKET_ENDS.filter((b) => b <= l);
  if (ends.length > 8) ends = ends.slice(ends.length - 8);
  if (ends[ends.length - 1] !== l) ends.push(l);
  LENGTH_ENDS[l] = ends;
}

// Fixed-Huffman code lengths (RFC 1951 section 3.2.6).
const FIXED_LIT_LEN = new Int32Array(288);
for (let i = 0; i < 288; i++) FIXED_LIT_LEN[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
const FIXED_DIST_LEN = new Int32Array(30).fill(5);

// The order the code-length alphabet is written in a dynamic header.
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/** Adler-32 of data, in 5552-byte chunks so the sums never overflow. */
function adler32(data) {
  let a = 1;
  let b = 0;
  for (let i = 0; i < data.length;) {
    const end = Math.min(data.length, i + 5552);
    for (; i < end; i++) {
      a += data[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

/** A bit writer that emits bits least-significant-bit first, as DEFLATE does. */
class BitWriter {
  constructor(capacity) {
    this.buf = new Uint8Array(Math.max(1024, capacity));
    this.pos = 0;
    this.acc = 0;
    this.bit = 0;
  }
  putByte(b) {
    if (this.pos >= this.buf.length) {
      const grown = new Uint8Array(this.buf.length * 2);
      grown.set(this.buf);
      this.buf = grown;
    }
    this.buf[this.pos++] = b;
  }
  write(value, count) {
    this.acc |= (value & ((1 << count) - 1)) << this.bit;
    this.bit += count;
    while (this.bit >= 8) {
      this.putByte(this.acc & 0xff);
      this.acc >>>= 8;
      this.bit -= 8;
    }
  }
  writeByte(b) {
    this.write(b, 8);
  }
  alignByte() {
    if (this.bit > 0) {
      this.putByte(this.acc & 0xff);
      this.acc = 0;
      this.bit = 0;
    }
  }
  bytes() {
    return this.buf.subarray(0, this.pos);
  }
}

function reverseBits(value, count) {
  let out = 0;
  for (let i = 0; i < count; i++) {
    out = (out << 1) | ((value >> i) & 1);
  }
  return out;
}

/**
 * Length-limited Huffman code lengths for `freq` (Int32Array), capped at
 * `maxBits`. A heap builds the optimal unlimited tree; when its deepest
 * code is too long, the lengths are clamped and then repaired: the Kraft
 * sum is brought back to exactly 2^maxBits by lengthening the currently
 * longest (and, among those, least frequent) symbols one step at a time,
 * which always lands exactly because every step removes a power of two
 * that divides the remaining excess. The result is a complete prefix
 * code, so canonical assignment always works.
 */
function huffmanLengths(freq, maxBits) {
  const n = freq.length;
  const lengths = new Int32Array(n);
  const symbols = [];
  for (let s = 0; s < n; s++) if (freq[s] > 0) symbols.push(s);
  if (symbols.length === 0) return lengths;
  if (symbols.length === 1) {
    lengths[symbols[0]] = 1;
    return lengths;
  }

  // Heap nodes: leaves first (order = symbol), then internal nodes.
  const nodeFreq = [];
  const nodeSym = [];
  const nodeLeft = [];
  const nodeRight = [];
  const nodeOrder = [];
  const heap = [];
  const less = (a, b) => nodeFreq[a] !== nodeFreq[b] ? nodeFreq[a] < nodeFreq[b] : nodeOrder[a] < nodeOrder[b];
  const heapPush = (v) => {
    heap.push(v);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!less(heap[i], heap[p])) break;
      const t = heap[i]; heap[i] = heap[p]; heap[p] = t;
      i = p;
    }
  };
  const heapPop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length > 0) {
      heap[0] = last;
      let i = 0;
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
    }
    return top;
  };
  for (const s of symbols) {
    nodeFreq.push(freq[s]);
    nodeSym.push(s);
    nodeLeft.push(-1);
    nodeRight.push(-1);
    nodeOrder.push(s);
    heapPush(nodeFreq.length - 1);
  }
  let nextOrder = n;
  while (heap.length > 1) {
    const a = heapPop();
    const b = heapPop();
    nodeFreq.push(nodeFreq[a] + nodeFreq[b]);
    nodeSym.push(-1);
    nodeLeft.push(a);
    nodeRight.push(b);
    nodeOrder.push(nextOrder++);
    heapPush(nodeFreq.length - 1);
  }
  const root = heapPop();

  // Depths of every leaf, by walking the tree.
  const stack = [[root, 0]];
  while (stack.length > 0) {
    const [node, depth] = stack.pop();
    if (nodeSym[node] >= 0) {
      lengths[nodeSym[node]] = depth;
    } else {
      stack.push([nodeLeft[node], depth + 1]);
      stack.push([nodeRight[node], depth + 1]);
    }
  }

  // Cap over-long codes and repair the Kraft sum.
  let maxDepth = 0;
  for (const s of symbols) if (lengths[s] > maxDepth) maxDepth = lengths[s];
  if (maxDepth > maxBits) {
    for (const s of symbols) if (lengths[s] > maxBits) lengths[s] = maxBits;
    const target = 1 << maxBits;
    let kraft = 0;
    for (const s of symbols) kraft += 1 << (maxBits - lengths[s]);
    while (kraft > target) {
      // Lengthen one least-frequent symbol among those at the longest length below the cap.
      let longest = 0;
      for (const s of symbols) if (lengths[s] < maxBits && lengths[s] > longest) longest = lengths[s];
      let pick = -1;
      for (const s of symbols) {
        if (lengths[s] !== longest) continue;
        if (pick === -1 || freq[s] < freq[pick] || (freq[s] === freq[pick] && s < pick)) pick = s;
      }
      lengths[pick]++;
      kraft -= 1 << (maxBits - lengths[pick]);
    }
  }
  return lengths;
}

/** Canonical Huffman codes for `lengths`, bit-reversed for LSB-first emission. */
function canonicalCodes(lengths) {
  const n = lengths.length;
  const codes = new Int32Array(n);
  const blCount = new Int32Array(16);
  for (let i = 0; i < n; i++) if (lengths[i] > 0) blCount[lengths[i]]++;
  const nextCode = new Int32Array(16);
  let code = 0;
  for (let b = 1; b <= 15; b++) {
    code = (code + blCount[b - 1]) << 1;
    nextCode[b] = code;
  }
  for (let i = 0; i < n; i++) {
    const len = lengths[i];
    if (len > 0) codes[i] = reverseBits(nextCode[len]++, len);
  }
  return codes;
}

/** Fixed-Huffman codes, built once. */
const FIXED_LIT_CODE = canonicalCodes(FIXED_LIT_LEN);
const FIXED_DIST_CODE = canonicalCodes(FIXED_DIST_LEN);

// ---- LZ77 matching -------------------------------------------------------

const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;
const MAX_MATCH = 258;
const MIN_MATCH = 3;
const WINDOW = 32768;

function hash3(data, pos) {
  return ((data[pos] << 10) ^ (data[pos + 1] << 5) ^ data[pos + 2]) & HASH_MASK;
}

/** Length of the match between data[a..] and data[b..], capped at maxLen. */
function matchLength(data, a, b, maxLen) {
  let l = 0;
  while (l + 4 <= maxLen) {
    if (data[a + l] !== data[b + l] || data[a + l + 1] !== data[b + l + 1] || data[a + l + 2] !== data[b + l + 2] || data[a + l + 3] !== data[b + l + 3]) break;
    l += 4;
  }
  while (l < maxLen && data[a + l] === data[b + l]) l++;
  return l;
}

/**
 * Symbol stream encoding, one Int32 per symbol: a literal is its byte
 * (0..255); a match has bit 30 set, its length in bits 16..24 and its
 * distance in bits 0..15.
 */
const MATCH_FLAG = 0x40000000;
function literalSym(byte) {
  return byte;
}
function matchSym(len, dist) {
  return MATCH_FLAG | (len << 16) | dist;
}
function isMatchSym(v) {
  return (v & MATCH_FLAG) !== 0;
}
function symLen(v) {
  return (v >> 16) & 0x1ff;
}
function symDist(v) {
  return v & 0xffff;
}

/**
 * Pass A: a greedy parse scored with fixed-Huffman costs, using only the
 * most recent occurrence of each 3-byte hash. It only has to estimate
 * symbol frequencies, so it is deliberately cheap.
 */
function greedyFrequencies(data) {
  const n = data.length;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const freqLit = new Int32Array(286);
  const freqDist = new Int32Array(30);
  let pos = 0;
  while (pos < n) {
    let len = 0;
    let dist = 0;
    if (pos + MIN_MATCH <= n) {
      const h = hash3(data, pos);
      const c = head[h];
      if (c >= 0 && pos - c <= WINDOW) {
        const l = matchLength(data, pos, c, Math.min(MAX_MATCH, n - pos));
        if (l >= MIN_MATCH) {
          len = l;
          dist = pos - c;
        }
      }
      head[h] = pos;
    }
    if (len >= MIN_MATCH) {
      const matchCost = FIXED_LIT_LEN[LEN_SYM[len]] + LEN_EXTRA[LEN_SYM[len] - 257] + 5 + DIST_EXTRA[DIST_SYM[dist]];
      let litCost = 0;
      for (let k = 0; k < len; k++) litCost += FIXED_LIT_LEN[data[pos + k]];
      if (matchCost < litCost) {
        freqLit[LEN_SYM[len]]++;
        freqDist[DIST_SYM[dist]]++;
        for (let k = 1; k < len; k++) {
          const p = pos + k;
          if (p + MIN_MATCH <= n) head[hash3(data, p)] = p;
        }
        pos += len;
        continue;
      }
    }
    freqLit[data[pos]]++;
    pos++;
  }
  freqLit[256]++;
  return { freqLit, freqDist };
}

/**
 * Walk the hash chain at `pos` and collect record-breaking matches
 * (strictly longer than every nearer candidate seen), most-recent first,
 * into recLen/recDist. Returns the record count. Stops early on a very
 * long match, as further candidates cannot change the decision much.
 */
function collectMatches(data, pos, prev, maxChain, recLen, recDist) {
  const n = data.length;
  const maxLen = Math.min(MAX_MATCH, n - pos);
  if (maxLen < MIN_MATCH) return 0;
  let count = 0;
  let best = MIN_MATCH - 1;
  let c = prev[pos];
  let tries = 0;
  while (c >= 0 && tries < maxChain) {
    tries++;
    const l = matchLength(data, pos, c, maxLen);
    if (l > best) {
      best = l;
      recLen[count] = l;
      recDist[count] = pos - c;
      count++;
      if (l >= MAX_MATCH) break;
      if (l >= 64 && tries >= 8) break;
      if (l >= 32 && tries >= 16) break;
    }
    c = prev[c];
  }
  return count;
}

/** Bit cost of emitting a match of `len` at `dist` with the given code lengths. */
function matchCost(len, dist, litLen, distLen) {
  const ls = LEN_SYM[len];
  const ds = DIST_SYM[dist];
  return litLen[ls] + LEN_EXTRA[ls - 257] + distLen[ds] + DIST_EXTRA[ds];
}

/**
 * Pass B (lazy): one step of lookahead with the real code lengths.
 * At each position the best match is compared with the literals it
 * covers and with the best match one byte later; the cheaper action
 * wins. Used for large streams where the full DP is too slow.
 */
function lazyParse(data, litLen, distLen, maxChain = 16) {
  const n = data.length;
  const syms = new Int32Array(n + 1);
  let nsym = 0;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const recLen = new Int32Array(32);
  const recDist = new Int32Array(32);
  // Positions are inserted into the hash chains in increasing order,
  // exactly once each, even when the lazy step looks one byte ahead.
  let nextInsert = 0;
  const insertUpTo = (p) => {
    while (nextInsert <= p) {
      const q = nextInsert++;
      if (q + MIN_MATCH <= n) {
        const h = hash3(data, q);
        prev[q] = head[h];
        head[h] = q;
      }
    }
  };
  const bestAt = (p) => {
    const count = collectMatches(data, p, prev, maxChain, recLen, recDist);
    if (count === 0) return null;
    // The longest record is the best; ties keep the nearer distance,
    // and records arrive nearest-first, so the last record wins.
    return { len: recLen[count - 1], dist: recDist[count - 1] };
  };
  let pos = 0;
  while (pos < n) {
    insertUpTo(pos);
    const m = pos + MIN_MATCH <= n ? bestAt(pos) : null;
    if (m !== null) {
      const now = matchCost(m.len, m.dist, litLen, distLen);
      let litSum = 0;
      for (let k = 0; k < m.len; k++) litSum += litLen[data[pos + k]];
      if (now < litSum) {
        // Lazy step: a longer match starting one byte later wins a literal.
        insertUpTo(pos + 1);
        const next = pos + 1 + MIN_MATCH <= n ? bestAt(pos + 1) : null;
        if (next !== null && next.len > m.len) {
          syms[nsym++] = literalSym(data[pos]);
          pos++;
          continue;
        }
        syms[nsym++] = matchSym(m.len, m.dist);
        insertUpTo(pos + m.len - 1);
        pos += m.len;
        continue;
      }
    }
    syms[nsym++] = literalSym(data[pos]);
    pos++;
  }
  return { syms, nsym };
}

/**
 * Pass B (optimal parsing): a forward dynamic program over the whole
 * stream. At each position the literal and every Pareto match (at most
 * the four longest records) are relaxed at every length-code boundary
 * the match may be shortened to; the cheapest path is recovered by
 * backtracking. Costs are the real code lengths from pass A.
 */
function optimalParse(data, litLen, distLen, maxChain = 32) {
  const n = data.length;
  const cost = new Float64Array(n + 1).fill(Infinity);
  const choiceLen = new Uint16Array(n + 1);
  const choiceDist = new Uint16Array(n + 1);
  cost[0] = 0;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const recLen = new Int32Array(32);
  const recDist = new Int32Array(32);
  for (let pos = 0; pos < n; pos++) {
    if (pos + MIN_MATCH <= n) {
      const h = hash3(data, pos);
      prev[pos] = head[h];
      head[h] = pos;
    }
    const base = cost[pos];
    if (base === Infinity) continue;
    const litCost = base + litLen[data[pos]];
    if (litCost < cost[pos + 1]) {
      cost[pos + 1] = litCost;
      choiceLen[pos + 1] = 0;
    }
    if (pos + MIN_MATCH > n) continue;
    const count = collectMatches(data, pos, prev, maxChain, recLen, recDist);
    const first = Math.max(0, count - 4);
    for (let m = first; m < count; m++) {
      const maxL = recLen[m];
      const d = recDist[m];
      const ds = DIST_SYM[d];
      const dc = distLen[ds] + DIST_EXTRA[ds];
      const ends = LENGTH_ENDS[maxL];
      for (let e = 0; e < ends.length; e++) {
        const l = ends[e];
        const ls = LEN_SYM[l];
        const nc = base + litLen[ls] + LEN_EXTRA[ls - 257] + dc;
        if (nc < cost[pos + l]) {
          cost[pos + l] = nc;
          choiceLen[pos + l] = l;
          choiceDist[pos + l] = d;
        }
      }
    }
  }
  // Backtrack into a symbol stream, then reverse it into order.
  const syms = new Int32Array(n + 1);
  let nsym = 0;
  let pos = n;
  while (pos > 0) {
    const l = choiceLen[pos];
    if (l === 0) {
      syms[nsym++] = literalSym(data[pos - 1]);
      pos--;
    } else {
      syms[nsym++] = matchSym(l, choiceDist[pos]);
      pos -= l;
    }
  }
  for (let i = 0, j = nsym - 1; i < j; i++, j--) {
    const t = syms[i];
    syms[i] = syms[j];
    syms[j] = t;
  }
  return { syms, nsym };
}

// ---- Block emission ------------------------------------------------------

/**
 * Run-length encoding of a code-length sequence into code-length-alphabet
 * symbols: 16 repeats the previous length 3..6 times, 17 repeats zero
 * 3..10 times, 18 repeats zero 11..138 times. Each entry is
 * [symbol, extra value, extra bits].
 */
function rleLengths(lengths) {
  const out = [];
  let i = 0;
  const n = lengths.length;
  while (i < n) {
    const v = lengths[i];
    let run = 1;
    while (i + run < n && lengths[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) {
        const take = Math.min(r, 138);
        out.push([18, take - 11, 7]);
        r -= take;
      }
      if (r >= 3) {
        out.push([17, r - 3, 3]);
        r = 0;
      }
      while (r > 0) {
        out.push([0, 0, 0]);
        r--;
      }
    } else {
      out.push([v, 0, 0]);
      let r = run - 1;
      while (r >= 3) {
        const take = Math.min(r, 6);
        out.push([16, take - 3, 2]);
        r -= take;
      }
      while (r > 0) {
        out.push([v, 0, 0]);
        r--;
      }
    }
    i += run;
  }
  return out;
}

/** Emit one block of symbols syms[from..to) into the bit writer. */
function emitBlock(bw, syms, from, to, isLast) {
  const freqLit = new Int32Array(286);
  const freqDist = new Int32Array(30);
  let extraBits = 0;
  for (let i = from; i < to; i++) {
    const v = syms[i];
    if (isMatchSym(v)) {
      const l = symLen(v);
      const d = symDist(v);
      const ls = LEN_SYM[l];
      const ds = DIST_SYM[d];
      freqLit[ls]++;
      freqDist[ds]++;
      extraBits += LEN_EXTRA[ls - 257] + DIST_EXTRA[ds];
    } else {
      freqLit[v]++;
    }
  }
  freqLit[256]++;

  // A distance tree needs at least two codes, or some decoders refuse it.
  let distUsed = 0;
  for (let s = 0; s < 30; s++) if (freqDist[s] > 0) distUsed++;
  if (distUsed < 2) {
    if (freqDist[0] === 0) freqDist[0] = 1;
    if (freqDist[1] === 0) freqDist[1] = 1;
  }

  const litLen = huffmanLengths(freqLit, 15);
  const distLen = huffmanLengths(freqDist, 15);

  // Trim the literal/length and distance alphabets to their last used code.
  let hlitCount = 257;
  for (let s = 285; s >= 257; s--) if (litLen[s] > 0) { hlitCount = s + 1; break; }
  let hdistCount = 1;
  for (let s = 29; s >= 0; s--) if (distLen[s] > 0) { hdistCount = s + 1; break; }

  const allLengths = new Int32Array(hlitCount + hdistCount);
  allLengths.set(litLen.subarray(0, hlitCount), 0);
  allLengths.set(distLen.subarray(0, hdistCount), hlitCount);
  const rle = rleLengths(allLengths);
  const freqCl = new Int32Array(19);
  for (const [s] of rle) freqCl[s]++;
  let clUsed = 0;
  for (let s = 0; s < 19; s++) if (freqCl[s] > 0) clUsed++;
  if (clUsed < 2) {
    if (freqCl[0] === 0) freqCl[0] = 1;
    else freqCl[1] = 1;
  }
  const clLen = huffmanLengths(freqCl, 7);
  const clCode = canonicalCodes(clLen);
  let hclen = 4;
  for (let k = 18; k >= 0; k--) if (clLen[CL_ORDER[k]] > 0) { hclen = Math.max(4, k + 1); break; }

  // Exact bit cost of the dynamic form.
  let dynamicBits = 17 + hclen * 3;
  for (const [s, , eb] of rle) dynamicBits += clLen[s] + eb;
  let payloadBits = extraBits;
  for (let s = 0; s < 286; s++) payloadBits += freqLit[s] * litLen[s];
  for (let s = 0; s < 30; s++) payloadBits += freqDist[s] * distLen[s];
  dynamicBits += payloadBits;

  // Exact bit cost of the fixed form.
  let fixedBits = 3 + extraBits;
  for (let s = 0; s < 286; s++) fixedBits += freqLit[s] * FIXED_LIT_LEN[s];
  for (let s = 0; s < 30; s++) fixedBits += freqDist[s] * 5;

  const writeSymbol = (litCode, distCode, v) => {
    if (isMatchSym(v)) {
      const l = symLen(v);
      const d = symDist(v);
      const ls = LEN_SYM[l];
      const ds = DIST_SYM[d];
      bw.write(litCode[ls], litLen[ls]);
      if (LEN_EXTRA[ls - 257] > 0) bw.write(LEN_VAL[l], LEN_EXTRA[ls - 257]);
      bw.write(distCode[ds], distLen[ds]);
      if (DIST_EXTRA[ds] > 0) bw.write(DIST_VAL[d], DIST_EXTRA[ds]);
    } else {
      bw.write(litCode[v], litLen[v]);
    }
  };

  if (dynamicBits < fixedBits) {
    const litCode = canonicalCodes(litLen);
    const distCode = canonicalCodes(distLen);
    bw.write(isLast ? 1 : 0, 1);
    bw.write(2, 2);
    bw.write(hlitCount - 257, 5);
    bw.write(hdistCount - 1, 5);
    bw.write(hclen - 4, 4);
    for (let k = 0; k < hclen; k++) bw.write(clLen[CL_ORDER[k]], 3);
    for (const [s, ev, eb] of rle) {
      bw.write(clCode[s], clLen[s]);
      if (eb > 0) bw.write(ev, eb);
    }
    for (let i = from; i < to; i++) writeSymbol(litCode, distCode, syms[i]);
    bw.write(litCode[256], litLen[256]);
  } else {
    bw.write(isLast ? 1 : 0, 1);
    bw.write(1, 2);
    for (let i = from; i < to; i++) {
      const v = syms[i];
      if (isMatchSym(v)) {
        const l = symLen(v);
        const d = symDist(v);
        const ls = LEN_SYM[l];
        const ds = DIST_SYM[d];
        bw.write(FIXED_LIT_CODE[ls], FIXED_LIT_LEN[ls]);
        if (LEN_EXTRA[ls - 257] > 0) bw.write(LEN_VAL[l], LEN_EXTRA[ls - 257]);
        bw.write(FIXED_DIST_CODE[ds], 5);
        if (DIST_EXTRA[ds] > 0) bw.write(DIST_VAL[d], DIST_EXTRA[ds]);
      } else {
        bw.write(FIXED_LIT_CODE[v], FIXED_LIT_LEN[v]);
      }
    }
    bw.write(FIXED_LIT_CODE[256], FIXED_LIT_LEN[256]);
  }
}

/** Emit the whole symbol stream in blocks of at most 100000 symbols. */
function emitSymbols(bw, syms, nsym) {
  if (nsym === 0) {
    bw.write(1, 1);
    bw.write(1, 2);
    bw.write(FIXED_LIT_CODE[256], FIXED_LIT_LEN[256]);
    return;
  }
  let at = 0;
  while (at < nsym) {
    const end = Math.min(nsym, at + 100000);
    emitBlock(bw, syms, at, end, end === nsym);
    at = end;
  }
}

/** A zlib stream of `data` in stored (uncompressed) deflate blocks. */
function storedZlib(data) {
  const n = data.length;
  const blocks = Math.max(1, Math.ceil(n / 65535));
  const out = new Uint8Array(2 + n + 5 * blocks + 4);
  out[0] = 0x78;
  out[1] = 0x01;
  let at = 2;
  for (let k = 0; k < blocks; k++) {
    const from = k * 65535;
    const len = Math.min(65535, n - from);
    out[at] = k === blocks - 1 ? 1 : 0;
    out[at + 1] = len & 0xff;
    out[at + 2] = len >>> 8;
    out[at + 3] = ~len & 0xff;
    out[at + 4] = (~len >>> 8) & 0xff;
    out.set(data.subarray(from, from + len), at + 5);
    at += 5 + len;
  }
  const a = adler32(data);
  out[at] = (a >>> 24) & 0xff;
  out[at + 1] = (a >>> 16) & 0xff;
  out[at + 2] = (a >>> 8) & 0xff;
  out[at + 3] = a & 0xff;
  return out;
}

/**
 * Compress `raw` into a zlib stream. `mode` picks the second-pass parser:
 * 'dp' (optimal parsing), 'lazy' (one-step lookahead), or 'auto' (DP up
 * to 1.5 MB, lazy above that, where the DP's update fan-out stops paying).
 * `iterations` re-estimates the code lengths from the previous parse and
 * re-parses, which sharpens the cost model; `maxChain` bounds the LZ77
 * chain walk. Falls back to stored blocks when compression would not shrink the data.
 */
/**
 * Symbol frequencies of a parsed stream, for re-estimating code lengths
 * from the parse itself (zopfli-style iteration).
 */
function symbolFrequencies(syms, nsym) {
  const freqLit = new Int32Array(286);
  const freqDist = new Int32Array(30);
  for (let i = 0; i < nsym; i++) {
    const v = syms[i];
    if (isMatchSym(v)) {
      freqLit[LEN_SYM[symLen(v)]]++;
      freqDist[DIST_SYM[symDist(v)]]++;
    } else {
      freqLit[v]++;
    }
  }
  freqLit[256]++;
  return { freqLit, freqDist };
}

export function compressZlib(raw, mode = 'auto', iterations = 1, maxChain = 32) {
  const data = raw instanceof Uint8Array ? raw : new Uint8Array(raw);
  const n = data.length;
  const bw = new BitWriter(n + 8192);
  bw.write(0x78, 8);
  bw.write(0xda, 8);
  if (n === 0) {
    bw.write(1, 1);
    bw.write(1, 2);
    bw.write(FIXED_LIT_CODE[256], FIXED_LIT_LEN[256]);
  } else {
    const { freqLit, freqDist } = greedyFrequencies(data);
    // Smooth the pass-A frequencies: every symbol gets a pseudo-count
    // of one, so no symbol looks free to the second pass. Without this
    // a length or distance the greedy pass never used would cost zero
    // bits in the DP's model, and the DP would overuse it even though
    // the emitted tree charges real bits for it.
    for (let s = 0; s < 286; s++) freqLit[s]++;
    for (let s = 0; s < 30; s++) freqDist[s]++;
    let litLen = huffmanLengths(freqLit, 15);
    let distLen = huffmanLengths(freqDist, 15);
    const useLazy = mode === 'lazy' || (mode === 'auto' && n > 1500000);
    let parsed = useLazy ? lazyParse(data, litLen, distLen, maxChain) : optimalParse(data, litLen, distLen, maxChain);
    for (let it = 1; it < iterations; it++) {
      const f2 = symbolFrequencies(parsed.syms, parsed.nsym);
      for (let s = 0; s < 286; s++) f2.freqLit[s]++;
      for (let s = 0; s < 30; s++) f2.freqDist[s]++;
      litLen = huffmanLengths(f2.freqLit, 15);
      distLen = huffmanLengths(f2.freqDist, 15);
      parsed = useLazy ? lazyParse(data, litLen, distLen, maxChain) : optimalParse(data, litLen, distLen, maxChain);
    }
    emitSymbols(bw, parsed.syms, parsed.nsym);
  }
  bw.alignByte();
  const a = adler32(data);
  bw.writeByte((a >>> 24) & 0xff);
  bw.writeByte((a >>> 16) & 0xff);
  bw.writeByte((a >>> 8) & 0xff);
  bw.writeByte(a & 0xff);
  const out = bw.bytes();
  const storedLen = 2 + 5 * Math.max(1, Math.ceil(n / 65535)) + n + 4;
  if (out.length >= storedLen) return storedZlib(data);
  return Uint8Array.from(out);
}

// Diagnostics for local tuning: the two second-pass parsers and the
// length builder, exposed so a test script can compare their symbol
// streams without going through the whole compressor.
export const _debug = { greedyFrequencies, lazyParse, optimalParse, huffmanLengths };
