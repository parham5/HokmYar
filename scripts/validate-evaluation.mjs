// Validate the invariants of an evaluate-independent JSON report.
// Usage: node scripts/validate-evaluation.mjs docs/eval-independent-smoke.json
import { readFileSync } from 'node:fs';

const file = process.argv[2];
if (!file) throw new Error('usage: node scripts/validate-evaluation.mjs REPORT.json');
const report = JSON.parse(readFileSync(file, 'utf8'));
const assert = (condition, message) => { if (!condition) throw new Error(`${file}: ${message}`); };
const valid = (r) => !r.error && r.policyErrors.length === 0 && r.illegalMoves === 0;
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
assert(report.matches && Array.isArray(report.matches), 'missing matches array');
assert(report.protocols && typeof report.protocols === 'object', 'missing protocols summary');
const nPlayers = Number(report.args.config.split('x')[0]);
const nDecks = Number(report.args.config.split('x')[1]);
const cfgHash = (nPlayers * 131 + nDecks * 17) | 0;
const plansBySeed = new Map();

for (const protocol of Object.keys(report.protocols)) {
  const rows = report.matches.filter((r) => r.protocol === protocol);
  const summary = report.protocols[protocol];
  assert(rows.length === summary.matches, `${protocol}: match count mismatch`);
  const pairs = new Map();
  for (const r of rows) {
    assert(Number.isInteger(r.matchSeed), `${protocol}: missing match seed`);
    const expectedSeed = (report.args.seedBase + r.seedIdx * 1009 + cfgHash * 7919) | 0;
    assert(r.matchSeed === expectedSeed, `${protocol}: match seed includes swap or uses the wrong formula`);
    assert(r.initialHakimSeat === r.seedIdx % nPlayers, `${protocol}: initial hakim must be independent of swap`);
    const seedKey = String(r.seedIdx);
    const priorPlan = plansBySeed.get(seedKey);
    if (priorPlan) {
      assert(priorPlan.matchSeed === r.matchSeed && priorPlan.planHash === r.planHash && priorPlan.initialHakimSeat === r.initialHakimSeat,
        `${protocol}: swap changed the deal plan; swap must change seats only`);
    } else plansBySeed.set(seedKey, { matchSeed: r.matchSeed, planHash: r.planHash, initialHakimSeat: r.initialHakimSeat });
    assert(/^[a-f0-9]{64}$/.test(r.planHash), `${protocol}: invalid plan hash`);
    assert(r.plannedRounds > 0, `${protocol}: empty round plan`);
    assert(r.policyErrors && Array.isArray(r.policyErrors), `${protocol}: missing policy error list`);
    assert(r.illegalMoves >= 0, `${protocol}: negative illegal move count`);
    if (!r.error) assert(r.winnerTeam >= 0, `${protocol}: invalid winner without error`);
    const key = `${r.seedIdx}|${r.swap}`;
    const pair = pairs.get(key) ?? {};
    pair[r.run] = r; pairs.set(key, pair);
  }
  let b = 0; let c = 0; let paired = 0;
  for (const [key, pair] of pairs) {
    assert(pair.X && pair.Y, `${protocol} ${key}: missing X/Y role run`);
    for (const field of ['matchSeed', 'planHash', 'plannedRounds', 'initialHakimSeat']) {
      assert(pair.X[field] === pair.Y[field], `${protocol} ${key}: paired ${field} differs`);
    }
    if (protocol === 'A') {
      assert(pair.X.candidateTeam === pair.X.swap, `${protocol} ${key}: X candidate team not rotated`);
      assert(pair.Y.candidateTeam === 1 - pair.Y.swap, `${protocol} ${key}: Y candidate team not reversed`);
      assert(same(pair.X.candidateSeats, pair.Y.baselineSeats), `${protocol} ${key}: X candidate/Y baseline seats differ`);
      assert(same(pair.X.baselineSeats, pair.Y.candidateSeats), `${protocol} ${key}: X baseline/Y candidate seats differ`);
      assert(pair.X.partnerSeat === null && pair.Y.partnerSeat === null, `${protocol} ${key}: unexpected partner`);
      for (const r of [pair.X, pair.Y]) {
        assert(same([...r.candidateSeats, ...r.baselineSeats].sort((x, y) => x - y), Array.from({ length: nPlayers }, (_, i) => i)), `${protocol} ${key}: seats do not partition players`);
        assert(r.candidateWin === (r.winnerTeam === r.candidateTeam), `${protocol} ${key}: candidate win mismatch`);
        assert(r.baselineWin === (r.winnerTeam === r.baselineTeam), `${protocol} ${key}: baseline win mismatch`);
      }
    } else {
      assert(pair.X.candidateTeam === pair.X.swap && pair.Y.candidateTeam === pair.Y.swap, `${protocol} ${key}: team rotation mismatch`);
      assert(pair.X.baselineTeam === pair.X.candidateTeam && pair.Y.baselineTeam === pair.Y.candidateTeam, `${protocol} ${key}: baseline team mismatch`);
      assert(pair.X.candidateSeats.length === 1 && pair.Y.baselineSeats.length === 1, `${protocol} ${key}: missing replacement seat`);
      assert(same(pair.X.candidateSeats, pair.Y.baselineSeats), `${protocol} ${key}: candidate/baseline seats differ`);
      assert(pair.X.baselineSeats.length === 0 && pair.Y.candidateSeats.length === 0, `${protocol} ${key}: wrong active policy seats`);
      assert(pair.X.partnerSeat === pair.Y.partnerSeat, `${protocol} ${key}: fixed partner changed`);
      assert(same(pair.X.opponentSeats, pair.Y.opponentSeats), `${protocol} ${key}: opponents changed`);
      const seat = pair.X.candidateSeats[0];
      assert(pair.X.partnerSeat === (seat + nPlayers / 2) % nPlayers, `${protocol} ${key}: wrong partner seat`);
      assert(!pair.X.opponentSeats.includes(seat) && !pair.X.opponentSeats.includes(pair.X.partnerSeat), `${protocol} ${key}: opponent overlap`);
      assert(pair.X.candidateWin === (pair.X.winnerTeam === pair.X.candidateTeam), `${protocol} ${key}: X candidate win mismatch`);
      assert(pair.X.baselineWin === null && pair.Y.candidateWin === null, `${protocol} ${key}: inactive win field should be null`);
      assert(pair.Y.baselineWin === (pair.Y.winnerTeam === pair.Y.baselineTeam), `${protocol} ${key}: Y baseline win mismatch`);
    }
    if (valid(pair.X) && valid(pair.Y)) {
      paired++;
      if (pair.X.candidateWin && !pair.Y.baselineWin) b++;
      if (!pair.X.candidateWin && pair.Y.baselineWin) c++;
    }
  }
  assert(summary.pairedObservations === paired, `${protocol}: paired observation count mismatch`);
  assert(summary.paired.candidateWinsDiscordant === b, `${protocol}: candidate discordant count mismatch`);
  assert(summary.paired.baselineWinsDiscordant === c, `${protocol}: baseline discordant count mismatch`);
  assert(summary.validMatches === rows.filter(valid).length, `${protocol}: valid match count mismatch`);
  assert(summary.illegalMoves === rows.reduce((n, r) => n + r.illegalMoves, 0), `${protocol}: illegal move total mismatch`);
  assert(summary.failures === rows.filter((r) => r.error || r.policyErrors.length > 0).length, `${protocol}: failure count mismatch`);
  assert(summary.invalidMatches === rows.filter((r) => r.illegalMoves > 0).length, `${protocol}: invalid match count mismatch`);
  for (const engine of ['candidate', 'baseline']) {
    const field = engine === 'candidate' ? 'candidateWin' : 'baselineWin';
    const run = engine === 'candidate' ? 'X' : 'Y';
    const primary = rows.filter((r) => valid(r) && r.run === run && r[field] !== null);
    const all = rows.filter((r) => valid(r) && r[field] !== null);
    const countWins = (rows) => rows.filter((r) => r[field]).length;
    for (const [label, rows2] of [['primary', primary], ['allRuns', all]]) {
      const got = summary[engine][label]; const wins = countWins(rows2);
      assert(got.played === rows2.length && got.wins === wins && got.losses === rows2.length - wins, `${protocol} ${engine} ${label}: win/loss mismatch`);
      assert(got.ci95[0] <= got.winRate && got.winRate <= got.ci95[1], `${protocol} ${engine} ${label}: CI does not contain win rate`);
    }
  }
  const candidateSeats = [...new Set(rows.flatMap((r) => r.candidateSeats))].sort((x, y) => x - y);
  const partnerSeats = [...new Set(rows.map((r) => r.partnerSeat).filter((s) => s !== null))].sort((x, y) => x - y);
  assert(same(candidateSeats, summary.candidateSeats), `${protocol}: candidate seat summary mismatch`);
  assert(same(partnerSeats, summary.partnerSeats), `${protocol}: partner seat summary mismatch`);
  if (protocol === 'B' && pairs.size > 1) assert(partnerSeats.length > 1, 'Protocol B: partner diversity was not rotated');
}
console.log(`OK ${file}: common plans, role reversal, seats, partners, wins, losses, and paired counts are consistent`);
