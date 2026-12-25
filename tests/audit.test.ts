// ─── تست‌های ممیزی فاز ۳: بازیابی داده، اعتبارسنجی ورود، escape، لبه‌ها ──
import { describe, expect, it } from 'vitest';
import { DEFAULT_RULES, validateTableConfig, type TableConfig } from '../src/core/rules';
import { RuleError, beginDeal, createMatch, type MatchState } from '../src/core/engine';
import { sanitizeMatchState, validateImport, type ExportFile } from '../src/core/storage';
import { mulberry32 } from '../src/core/ai-helpers';
import { esc } from '../src/ui-common';

function validState(seed = 7): MatchState {
  const cfg: TableConfig = { nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES } };
  const s = createMatch({ config: cfg, players: [0, 1, 2, 3].map((i) => ({ name: `نفر ${i + 1}` })), userSeat: 0, hakimSeat: 1 });
  beginDeal(s);
  s.trump = 2;
  s.phase = 'playing';
  void seed;
  return s;
}

function corrupt(raw: unknown, rng: () => number): unknown {
  const obj = JSON.parse(JSON.stringify(raw)) as Record<string, unknown>;
  const mutations: (() => void)[] = [
    () => { obj.scores = [999999, -5, 'x', null]; },
    () => { obj.trump = 99; },
    () => { obj.trump = 'spade'; },
    () => { delete obj.config; },
    () => { (obj.config as Record<string, unknown>).nPlayers = 99999; },
    () => { (obj.config as Record<string, unknown>).nPlayers = 2; },
    () => { (obj.config as Record<string, unknown>).rules = null; },
    () => { obj.players = 'broken'; },
    () => { obj.players = [{ name: 42 }]; },
    () => { obj.userSeat = 12345; },
    () => { obj.hakimSeat = -3; },
    () => { obj.discardsKnown = new Array(52).fill(7); },
    () => { obj.discardsKnown = [1, 2]; },
    () => { obj.events = null; },
    () => { obj.version = 999; },
    () => { obj.knownOthers = [[999], 'x', null]; },
    () => { obj.tricksByTeam = [Infinity]; },
  ];
  const m = mutations[Math.floor(rng() * mutations.length)];
  m();
  return obj;
}

describe('sanitizeMatchState: هرگز پرتاب نمی‌کند و خروجی سالم می‌دهد', () => {
  it('ورودی‌های خراب تصادفی یا null برمی‌گردانند یا state با ثابت‌های معتبر', () => {
    const rng = mulberry32(31337);
    const base = validState();
    for (let i = 0; i < 300; i++) {
      const raw = corrupt(base, rng);
      let out: MatchState | null = null;
      expect(() => { out = sanitizeMatchState(raw); }).not.toThrow();
      if (out === null) continue;
      const st = out as MatchState;
      expect(st.config.nPlayers).toBeGreaterThanOrEqual(3);
      expect(st.players).toHaveLength(st.config.nPlayers);
      const teamCount = st.config.nPlayers % 2 === 0 ? st.config.nPlayers / 2 : st.config.nPlayers;
      expect(st.scores).toHaveLength(teamCount);
      expect(st.scores.every((x) => Number.isFinite(x) && x >= 0)).toBe(true);
      expect(st.trump === null || [0, 1, 2, 3].includes(st.trump)).toBe(true);
      expect(st.userSeat).toBeGreaterThanOrEqual(0);
      expect(st.userSeat).toBeLessThan(st.config.nPlayers);
      expect(validateTableConfig(st.config)).toBeNull();
    }
  });

  it('state سالم دست‌نخورده (از نظر ساختار) برمی‌گردد', () => {
    const base = validState();
    const out = sanitizeMatchState(JSON.parse(JSON.stringify(base)));
    expect(out).not.toBeNull();
    expect(out!.config.nPlayers).toBe(4);
    expect(out!.players.map((p) => p.name)).toEqual(['نفر ۱', 'نفر ۲', 'نفر ۳', 'نفر ۴'].map((n) => n.replace(/[۰-۹]/g, (d) => String('۰۱۲۳۴۵۶۷۸۹'.indexOf(d)))));
  });

  it('ورودی‌های غیرشیء null هستند', () => {
    for (const raw of [null, undefined, 42, 'x', [], true]) {
      expect(sanitizeMatchState(raw)).toBeNull();
    }
  });
});

describe('validateImport: فایل‌های خراب رد می‌شوند', () => {
  function wrap(data: unknown, patch: Partial<ExportFile> = {}): ExportFile {
    return { app: 'hokmyar', version: 1, exportedAt: new Date().toISOString(), kind: 'match', data, ...patch } as ExportFile;
  }

  it('فایل معتبر پذیرفته می‌شود', () => {
    const res = validateImport(wrap(validState()));
    expect(res.ok).toBe(true);
  });

  it('برنامه/نسخهٔ ناسازگار رد می‌شود', () => {
    expect(validateImport(wrap(validState(), { app: 'other' as never })).ok).toBe(false);
    expect(validateImport(wrap(validState(), { version: 2 as never })).ok).toBe(false);
    expect(validateImport(null).ok).toBe(false);
    expect(validateImport('text').ok).toBe(false);
  });

  it('دادهٔ خراب درون فایل رد می‌شود', () => {
    const good = validState();
    const badScores = { ...good, scores: [1] };
    expect(validateImport(wrap(badScores)).ok).toBe(false);
    const badTrump = { ...good, trump: 7 };
    expect(validateImport(wrap(badTrump)).ok).toBe(false);
    const badDiscards = { ...good, discardsKnown: new Array(51).fill(0) };
    expect(validateImport(wrap(badDiscards)).ok).toBe(false);
    const badPlayers = { ...good, players: good.players.slice(0, 2) };
    expect(validateImport(wrap(badPlayers)).ok).toBe(false);
    const badSeat = { ...good, userSeat: 99 };
    expect(validateImport(wrap(badSeat)).ok).toBe(false);
  });
});

describe('esc: نام‌های کاربر هرگز به HTML خام تبدیل نمی‌شوند', () => {
  it('همهٔ نشانه‌های خطرناک را خنثی می‌کند', () => {
    expect(esc('<script>alert(1)</script>')).toBe('&lt;script&gt;alert(1)&lt;/script&gt;');
    expect(esc('" onerror="x')).not.toContain('"');
    expect(esc("a'b&c")).toBe('a&#39;b&amp;c');
    expect(esc('نام ساده')).toBe('نام ساده');
  });
});

describe('پیکربندی‌های حدی موتور', () => {
  it('تعداد نفر کمتر از ۳ و بیشتر از ظرفیت دسته رد می‌شود', () => {
    expect(() => createMatch({
      config: { nPlayers: 2, nDecks: 1, rules: { ...DEFAULT_RULES } },
      players: [{ name: 'a' }, { name: 'b' }], userSeat: 0, hakimSeat: 0,
    })).toThrow(RuleError);
    expect(() => createMatch({
      config: { nPlayers: 53, nDecks: 1, rules: { ...DEFAULT_RULES } },
      players: Array.from({ length: 53 }, (_, i) => ({ name: `p${i}` })), userSeat: 0, hakimSeat: 0,
    })).toThrow(RuleError);
  });

  it('امتیاز هدف نامعتبر در اعتبارسنجی جدول رد می‌شود', () => {
    const bad: TableConfig = { nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES, targetScore: 0 } };
    expect(validateTableConfig(bad)).not.toBeNull();
    const bad2: TableConfig = { nPlayers: 4, nDecks: 1, rules: { ...DEFAULT_RULES, initialCount: 99 } };
    expect(validateTableConfig(bad2)).not.toBeNull();
  });
});
