// Bridge: dump TS ground-truth cases (deals + tactical decisions) for Python parity tests.
import { mulberry32 } from '../../src/core/ai-helpers';
import { dealRound, playRoundWithHands, zooPolicy } from '../../src/core/simulate';
import { DEFAULT_RULES } from '../../src/core/rules';
import { tacticalMove, tacticalMoveV3, type PolicyCtx } from '../../src/core/ai';
import { writeFileSync } from 'node:fs';

const cfg = [[4,1,12345,0],[4,1,777,2],[4,2,999,1],[5,1,31337,3],[6,1,555,4],[3,2,808,1]] as const;
const deals = cfg.map(([n,d,s,h]) => { const deal = dealRound(n,d,{...DEFAULT_RULES},s,h); return {n,d,s,h,hands:deal.hands,f:deal.fCards,disc:deal.discardsCount}; });
const r42 = mulberry32(42); const rng42=[r42(),r42(),r42()];
const r1 = mulberry32(12345); const rng12345=[r1(),r1(),r1(),r1()];

// Random-playout decision cases for tactical parity
interface Case { hand:number[]; ctx:any; v2:number; v3:number }
const cases: Case[] = [];
const rng = mulberry32(20260001);
function rand<T>(arr:T[]):T{ return arr[Math.floor(rng()*arr.length)]; }
let made=0;
while (made<400) {
  const n = rand([[4,1],[4,2],[5,1],[6,1],[3,1],[8,2]] as any);
  const [np, nd] = n as [number, number];
  const rules = {...DEFAULT_RULES};
  const hakimSeat = Math.floor(rng()*np);
  const seed = (rng()*1e9)|0;
  const deal = dealRound(np, nd, rules, seed, hakimSeat);
  const trump = Math.floor(rng()*4);
  const decisions: any[] = [];
  const policies = Array.from({length:np}, () => (info:any) => {
    const hand=[...info.hand];
    const ctx=info.ctx;
    if (Math.random()<0.4 && decisions.length<300) {
      const v2 = tacticalMove(hand, ctx); const v3 = tacticalMoveV3(hand, ctx);
      decisions.push({hand, ctx:{...ctx, plays:ctx.plays.map((p:any)=>({...p})), tricksByTeam:[...ctx.tricksByTeam], scores:[...ctx.scores], voidSuits:(ctx.voidSuits??[]).map((v:number[])=>[...v])}, v2, v3});
    }
    return tacticalMoveV3(hand, ctx);
  });
  playRoundWithHands({nPlayers:np,nDecks:nd,rules,trump,hakimSeat,scores:new Array(np%2?np:np/2).fill(0),hands:deal.hands,policies,matchSeed:seed,roundAttempt:0});
  cases.push(...decisions); made++;
}
writeFileSync('training/bridge/cases.json', JSON.stringify({rng42,rng12345,deals,cases}));
console.log('cases', cases.length);
