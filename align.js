// Align optional Chinese transcript characters to PinyinASR pinyin tokens.
// Dictionary entries come from mozillazg/pinyin-data (toneless readings,
// restricted to the PinyinASR vocabulary), loaded lazily by app.js.

export function extractHanzi(text) {
  const out = [];
  for (const ch of String(text || "")) {
    if (/\p{Script=Han}/u.test(ch)) out.push(ch);
  }
  return out;
}

// Sequence alignment with edit distance:
//   exact reading match = 0, paired but different pinyin = 9,
//   unmatched char or token = 10.
// Pairing a mismatched char/token (9) is cheaper than skipping both (20), so
// ASR mistakes stay attached to the right character while the DP still prefers
// exact polyphonic reading matches and handles missing/extra characters.
export function alignTranscript(chars, tokens, dict) {
  const M = chars.length;
  const N = tokens.length;
  const readings = chars.map((ch) => {
    const raw = dict && dict[ch];
    if (!raw) return [];
    return raw.split(",").filter(Boolean);
  });
  const readingSets = readings.map((r) => new Set(r));
  const SUB = 9;
  const SKIP = 10;
  const W = N + 1;
  const dp = new Int32Array((M + 1) * W);
  const moves = new Uint8Array((M + 1) * W);
  for (let i = 0; i <= M; i++) dp[i * W] = i * SKIP;
  for (let j = 0; j <= N; j++) dp[j] = j * SKIP;
  for (let i = 1; i <= M; i++) {
    const set = readingSets[i - 1];
    for (let j = 1; j <= N; j++) {
      const diag = dp[(i - 1) * W + (j - 1)] + (set.has(tokens[j - 1]) ? 0 : SUB);
      const del = dp[(i - 1) * W + j] + SKIP;
      const ins = dp[i * W + (j - 1)] + SKIP;
      let best = diag;
      let mv = 0;
      if (del < best) { best = del; mv = 1; }
      if (ins < best) { best = ins; mv = 2; }
      dp[i * W + j] = best;
      moves[i * W + j] = mv;
    }
  }
  const byToken = new Array(N).fill(null);
  const unmatchedChars = [];
  let matched = 0;
  let exact = 0;
  let mismatches = 0;
  let unmatchedTokens = 0;
  let i = M;
  let j = N;
  while (i > 0 || j > 0) {
    if (i > 0 && j > 0) {
      const mv = moves[i * W + j];
      if (mv === 0) {
        const ch = chars[i - 1];
        const pinyin = tokens[j - 1];
        const isMatch = readingSets[i - 1].has(pinyin);
        byToken[j - 1] = {
          char: ch,
          charIndex: i - 1,
          readings: readings[i - 1],
          expected: readings[i - 1][0] || null,
          isMatch,
        };
        matched++;
        if (isMatch) exact++;
        else mismatches++;
        i--;
        j--;
        continue;
      }
      if (mv === 1) {
        unmatchedChars.push(chars[i - 1]);
        i--;
        continue;
      }
      unmatchedTokens++;
      j--;
      continue;
    }
    if (i > 0) {
      unmatchedChars.push(chars[i - 1]);
      i--;
    } else {
      unmatchedTokens++;
      j--;
    }
  }
  unmatchedChars.reverse();
  return {
    byToken,
    totalChars: M,
    totalTokens: N,
    matched,
    exact,
    mismatches,
    unmatchedChars,
    unmatchedTokens,
  };
}
