// nonogram-solver-01: Soft Divide-and-Concur (Gibbs line projections, annealed)
// + hard-DnC polish + threshold/DFS backup. Deterministic: fixed work budgets,
// seeded hash perturbations only; no clock, no randomness, no network.
// Own implementation; standard algorithms (counting-DP line solve, Douglas-Rachford
// divide-and-concur, Gibbs/Boltzmann line marginals). No kit code copied.
import { readFileSync, writeFileSync, mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

// Prototype nonogram solver: exact counting-DP line solve (forced cells + per-cell
// fill marginals in one DP) + dirty propagation + DFS with marginal-guided branching.
// Own implementation; standard algorithms, no kit code copied.
// Optimized (2026-12-04): all per-call scratch hoisted onto S (no allocation in
// propagate/pickBranch/lineInfo hot paths).
const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { width, height, rows: lines.slice(1, 1 + height).map(clue), cols: lines.slice(1 + height, 1 + height + width).map(clue) };
}

function verify(p, grid) {
  const clueOf = (cells) => { const o=[]; let r=0; for (const c of cells){ if(c===FILLED) r++; else if(r>0){o.push(r); r=0;} } if(r>0)o.push(r); return o; };
  const same=(a,b)=>a.length===b.length&&a.every((v,i)=>v===b[i]);
  for(let y=0;y<p.height;y++) if(!same(clueOf(grid.subarray(y*p.width,(y+1)*p.width)),p.rows[y])) return false;
  for(let x=0;x<p.width;x++) if(!same(clueOf(Array.from({length:p.height},(_,y)=>grid[y*p.width+x])),p.cols[x])) return false;
  return true;
}

// One line solved by counting DP. line: Int8Array of 0/1/2. Writes forced[] (0 unk,1 fill,2 empty)
// and pFill[] (probability the cell is filled over all consistent placements).
// Returns false on contradiction. Scratch F,B are Float64Array((k+1)*(L+1)) and ((k+1)*(L+2)).
// ef (optional): {emp, fil} Int32Array(L+1) prefix-count scratch; allocated if omitted.
function lineInfo(line, clue, F, B, forced, pFill, ef) {
  const L = line.length, k = clue.length, W = L + 1, W2 = L + 2;
  const emp = ef ? ef.emp : new Int32Array(L + 1), fil = ef ? ef.fil : new Int32Array(L + 1);
  for (let i = 0; i < L; i++) { emp[i+1]=emp[i]+(line[i]===EMPTY?1:0); fil[i+1]=fil[i]+(line[i]===FILLED?1:0); }
  const noEmpty=(a,b)=>emp[b]-emp[a]===0, noFilled=(a,b)=>fil[b]-fil[a]===0;
  F[0]=1;
  for(let i=0;i<L;i++) F[i+1]=noFilled(0,i+1)?1:0;
  for(let j=1;j<=k;j++){
    const len=clue[j-1];
    F[j*W]=0;
    for(let i=1;i<=L;i++){
      let v=0;
      if(line[i-1]!==FILLED) v+=F[j*W+i-1];
      const s=i-len;
      if(s>=0 && noEmpty(s,i)){
        if(j===1) v+=F[s];
        else if(s>=1 && line[s-1]!==FILLED) v+=F[(j-1)*W+s-1];
      }
      F[j*W+i]=v;
    }
  }
  const total=F[k*W+L];
  if(total===0) return false;
  B[k*W2+L]=1;
  for(let i=L-1;i>=0;i--) B[k*W2+i]=noFilled(i,L)?1:0;
  for(let j=k-1;j>=0;j--){
    const len=clue[j];
    B[j*W2+L]=0;
    for(let i=L-1;i>=0;i--){
      let v=0;
      if(line[i]!==FILLED) v+=B[j*W2+i+1];
      const e=i+len;
      if(e<=L && noEmpty(i,e)){
        if(j===k-1) v+=B[k*W2+e];
        else if(e<L && line[e]!==FILLED) v+=B[(j+1)*W2+e+1];
      }
      B[j*W2+i]=v;
    }
  }
  for(let c=0;c<L;c++){
    if(line[c]!==UNKNOWN){ forced[c]=line[c]; pFill[c]=line[c]===FILLED?1:0; continue; }
    let pe=0;
    for(let j=0;j<=k;j++) pe+=F[j*W+c]*B[j*W2+c+1];
    pe/=total;
    const pf=1-pe;
    pFill[c]=pf;
    forced[c]= pf===1?FILLED : pf===0?EMPTY : UNKNOWN;
  }
  return true;
}

// Propagate to a fixed point on grid (in place). Returns 'solved'|'stuck'|'contradiction'.
// stats.work counts line solves. Scratch lives on S.prop (allocated once, reused).
function propagate(p, grid, S) {
  const { width:W, height:H } = p;
  if (!S.prop) {
    const maxL = Math.max(W, H);
    S.prop = {
      rowDirty: new Uint8Array(H), colDirty: new Uint8Array(W),
      line: new Int8Array(maxL), forced: new Int8Array(maxL), pf: new Float64Array(maxL),
      F: new Float64Array((S.maxK+1)*(maxL+1)), B: new Float64Array((S.maxK+1)*(maxL+2)),
      emp: new Int32Array(maxL+1), fil: new Int32Array(maxL+1),
    };
  }
  const P = S.prop;
  const rowDirty=P.rowDirty, colDirty=P.colDirty, line=P.line, forced=P.forced, pf=P.pf, F=P.F, B=P.B;
  rowDirty.fill(1); colDirty.fill(1);
  let changed=true;
  while(changed){
    changed=false;
    for(let y=0;y<H;y++){
      if(!rowDirty[y]) continue; rowDirty[y]=0;
      let unk=0; for(let x=0;x<W;x++){ line[x]=grid[y*W+x]; if(line[x]===UNKNOWN) unk++; }
      if(unk===0) continue;
      S.work++;
      if(!lineInfo(line.subarray(0,W), p.rows[y], F, B, forced, pf, P)) return 'contradiction';
      for(let x=0;x<W;x++) if(forced[x]!==UNKNOWN && forced[x]!==line[x]){ grid[y*W+x]=forced[x]; colDirty[x]=1; changed=true; }
    }
    for(let x=0;x<W;x++){
      if(!colDirty[x]) continue; colDirty[x]=0;
      let unk=0; for(let y=0;y<H;y++){ line[y]=grid[y*W+x]; if(line[y]===UNKNOWN) unk++; }
      if(unk===0) continue;
      S.work++;
      if(!lineInfo(line.subarray(0,H), p.cols[x], F, B, forced, pf, P)) return 'contradiction';
      for(let y=0;y<H;y++) if(forced[y]!==UNKNOWN && forced[y]!==line[y]){ grid[y*W+x]=forced[y]; rowDirty[y]=1; changed=true; }
    }
  }
  for(let i=0;i<grid.length;i++) if(grid[i]===UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

// Pick branch cell: line (row or col) with fewest unknowns; within it the cell whose
// row/col combined marginal is most extreme. Returns {cell, p} (p = combined P(filled)).
// Scratch lives on S.pick (allocated once, reused).
function pickBranch(p, grid, S) {
  const { width:W, height:H } = p;
  let bestLine=null, bestN=Infinity, isRow=true;
  for(let y=0;y<H;y++){ let n=0; for(let x=0;x<W;x++) if(grid[y*W+x]===UNKNOWN) n++; if(n>0&&n<bestN){bestN=n;bestLine=y;isRow=true;} }
  for(let x=0;x<W;x++){ let n=0; for(let y=0;y<H;y++) if(grid[y*W+x]===UNKNOWN) n++; if(n>0&&n<bestN){bestN=n;bestLine=x;isRow=false;} }
  const L=isRow?W:H, clue=isRow?p.rows[bestLine]:p.cols[bestLine];
  if (!S.pick) {
    const maxL = Math.max(W, H);
    S.pick = {
      line: new Int8Array(maxL), forced: new Int8Array(maxL), pf: new Float64Array(maxL),
      F: new Float64Array((S.maxK+1)*(maxL+1)), B: new Float64Array((S.maxK+1)*(maxL+2)),
      emp: new Int32Array(maxL+1), fil: new Int32Array(maxL+1),
      cl: new Int8Array(maxL), cf: new Int8Array(maxL), cp: new Float64Array(maxL),
    };
  }
  const P = S.pick;
  const line=P.line, forced=P.forced, pf=P.pf, F=P.F, B=P.B;
  if(isRow){ for(let x=0;x<W;x++) line[x]=grid[bestLine*W+x]; } else { for(let y=0;y<H;y++) line[y]=grid[y*W+bestLine]; }
  lineInfo(line.subarray(0,L), clue, F, B, forced, pf, P);
  // candidate cells: most extreme row marginals first (top 4), combine with column marginal
  const cands=[];
  for(let i=0;i<L;i++) if(line[i]===UNKNOWN) cands.push([Math.abs(pf[i]-0.5), i, pf[i]]);
  cands.sort((a,b)=>b[0]-a[0]||a[1]-b[1]);
  let best=null;
  for(const [, i, pr] of cands.slice(0,4)){
    let pc;
    if(isRow){
      const cl=P.cl, cf=P.cf, cp=P.cp;
      for(let y=0;y<H;y++) cl[y]=grid[y*W+i];
      lineInfo(cl.subarray(0,H), p.cols[i], F, B, cf, cp, P);
      pc=cp[bestLine];
    } else {
      const cl=P.cl, cf=P.cf, cp=P.cp;
      for(let x=0;x<W;x++) cl[x]=grid[i*W+x];
      lineInfo(cl.subarray(0,W), p.rows[i], F, B, cf, cp, P);
      pc=cp[bestLine];
    }
    const comb=(pr*pc)/((pr*pc)+((1-pr)*(1-pc)));
    const cell=isRow?bestLine*W+i:i*W+bestLine;
    if(!best || Math.abs(comb-0.5)>Math.abs(best.p-0.5)) best={cell, p:comb};
  }
  return best;
}

function solve(p, budget={nodes:100000}) {
  const S={ work:0, nodes:0, maxL:Math.max(p.width,p.height), maxK:0 };
  for(const c of [...p.rows, ...p.cols]) S.maxK=Math.max(S.maxK, c.length);
  const grid=budget.startGrid?budget.startGrid.slice():new Int8Array(p.width*p.height);
  const dfs=(g,depth=0)=>{
    if(S.nodes>budget.nodes) return null;

    const st=propagate(p, g, S);
    if(st==='contradiction') return null;
    if(st==='solved') return g;
    const b=pickBranch(p, g, S);
    if(!b) return null;
    S.nodes++;
    const order=b.p>=0.5?[FILLED,EMPTY]:[EMPTY,FILLED];
    for(const v of order){
      const g2=g.slice(); g2[b.cell]=v;
      const sol=dfs(g2,depth+1);
      if(sol) return sol;
      if(S.nodes>budget.nodes) return null;
    }
    return null;
  };
  const sol=dfs(grid);
  return { sol, work:S.work, nodes:S.nodes };
}

// Range-skipped soft line projection (2026-12-04 opt6).
// Same Gibbs marginals as the original weightedLine/softLine, bit-identical
// (validated: 3000 random lines, 0 mismatches, worst diff 0), but the F/B/
// marginal loops only iterate the structurally-nonzero ranges:
//   F[j][i] nonzero only for i >= loF[j] = pref[j]+(j-1)  (j blocks need that many cells)
//   B[j][i] nonzero only for i <= hiB[j] = L-((pref[k]-pref[j])+(k-j-1)) (rest must fit)
//   marginal term for (j,c) nonzero only for c in [loF[j], hiB[j]-1].
// All other cells are exactly 0, so skipping them (and not adding 0.0 terms)
// leaves every computed value bit-identical. The sliding-window value is
// path-dependent (repeated multiply/divide rounding), so the window is
// initialized by replicating the old advance path exactly (warm-up loops),
// not by a direct product — a direct product differs in the last bits.
// Stale values outside the computed ranges are never read, except by the
// rare extreme-prior fallback, which zero-fills those regions first.
// Sweep: 5.18 -> 4.08 ms/iter (-21%) on set-1 i008.
function makeSoft2Scratch(maxL, maxK) {
  return {
    F: new Float64Array((maxK+1)*(maxL+1)),
    B: new Float64Array((maxK+1)*(maxL+2)),
    logSF: new Float64Array(maxK+1),
    logSB: new Float64Array(maxK+1),
    w0: new Float64Array(maxL), w1: new Float64Array(maxL),
    post: new Float64Array(maxL),
    wj: new Float64Array(maxK+1),
    lt: new Float64Array(maxK+1),
    acc: new Float64Array(maxL),
    loF: new Int32Array(maxK+1),
    hiB: new Int32Array(maxK+1),
    pref: new Int32Array(maxK+1),
  };
}

function softLine2(prior, L, clue, S) {
  const k = clue.length;
  const { F, B, logSF, logSB, w0, w1, post, wj, lt, acc, loF, hiB, pref } = S;
  const W = L + 1, W2 = L + 2;
  for (let i = 0; i < L; i++) {
    const p = prior[i] < 1e-6 ? 1e-6 : prior[i] > 0.999999 ? 0.999999 : prior[i];
    w1[i] = p; w0[i] = 1 - p;
  }
  if (k === 0) { for (let i=0;i<L;i++) post[i]=0; return post; }
  pref[0] = 0;
  for (let j = 0; j < k; j++) pref[j+1] = pref[j] + clue[j];
  // loF[j]: min cells for first j blocks. hiB[j]: max start index for blocks j..k-1.
  for (let j = 0; j <= k; j++) loF[j] = j === 0 ? 0 : pref[j] + j - 1;
  for (let j = 0; j <= k; j++) hiB[j] = j === k ? L : L - ((pref[k] - pref[j]) + (k - j - 1));
  // ---- forward ----
  F[0] = 1;
  for (let i = 1; i <= L; i++) F[i] = F[i-1]*w0[i-1];
  logSF[0]=0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j-1];
    const base = j*W, prev = (j-1)*W;
    const lo = loF[j];
    if (lo > L) return null; // cannot fit j blocks: line unsatisfiable
    // sliding window: win = prod w1 over [i-len, i). The value is path-dependent
    // (repeated multiply/divide rounding), so replicate the old code's path
    // exactly: start from prod[0,len) and advance for k=len..lo-1, instead of
    // computing the window at lo directly (that differs in the last bits).
    let win = 1;
    if (len <= L) {
      for (let t = 0; t < len; t++) win *= w1[t];
      for (let k = len; k < lo && k < L; k++) win = win*w1[k]/w1[k-len];
    }
    let mx = 0;
    let prevV = 0; // F[j][lo-1] is structurally 0
    for (let i = lo; i <= L; i++) {
      let v = prevV*w0[i-1];
      const s = i - len;
      if (s >= 0) {
        if (j === 1) v += F[s]*win;
        else if (s >= 1) v += F[prev+s-1]*w0[s-1]*win;
      }
      F[base+i] = v;
      prevV = v;
      if (v>mx) mx=v;
      if (i >= len && i < L) win = win*w1[i]/w1[i-len];
    }
    if (mx===0) return null;
    for (let i=lo;i<=L;i++) F[base+i]/=mx;
    logSF[j]=logSF[j-1]+Math.log(mx);
  }
  const Zstored = F[k*W+L];
  if (Zstored===0) return null;
  // ---- backward ----
  const bk = k*W2;
  B[bk+L] = 1;
  for (let i = L-1; i >= 0; i--) B[bk+i] = B[bk+i+1]*w0[i];
  logSB[k]=0;
  for (let j = k-1; j >= 0; j--) {
    const len = clue[j];
    const base = j*W2, nxt = (j+1)*W2;
    const hi = hiB[j];
    if (hi < 0) return null; // remaining blocks cannot fit: line unsatisfiable
    // sliding window: win = prod w1 over [i, i+len). Replicate the old code's
    // path exactly: start from prod[L-len, L) and advance downward for
    // k=L-len..hi+1, instead of computing the window at hi directly.
    let win = 1;
    if (len <= L) {
      for (let t = L - len; t < L; t++) win *= w1[t];
      for (let k = L - len; k > hi; k--) win = win*w1[k-1]/w1[k+len-1];
    }
    let mx = 0;
    let nextV = 0; // B[j][hi+1] is structurally 0
    for (let i = hi; i >= 0; i--) {
      let v = nextV*w0[i];
      const e = i + len;
      if (e <= L) {
        if (j === k-1) v += B[bk+e]*win;
        else if (e < L) v += B[nxt+e+1]*w0[e]*win;
      }
      B[base+i] = v;
      nextV = v;
      if (v>mx) mx=v;
      if (i >= 1 && i <= L-len) win = win*w1[i-1]/w1[i+len-1];
    }
    if (mx===0) return null;
    for (let i=0;i<=hi;i++) B[base+i]/=mx;
    logSB[j]=logSB[j+1]+Math.log(mx);
  }
  // ---- marginals: P(empty at c) = w0[c] * sum_j F[j][c]*B[j][c+1]*fj ----
  const logZ = logSF[k];
  const logZs = Math.log(Zstored);
  let m2 = -Infinity;
  for (let j = 0; j <= k; j++) {
    const e = logSF[j]+logSB[j]-logZ-logZs;
    wj[j] = e;
    if (e > m2) m2 = e;
  }
  if (m2 > 700) {
    // Extreme scale range: zero-fill the uncomputed F/B regions so the
    // per-cell log computation below reads true zeros there, then fall back.
    for (let j = 0; j <= k; j++) {
      if (loF[j] > 0) F.fill(0, j*W, j*W + loF[j]);
      if (hiB[j] < L) B.fill(0, j*W2 + hiB[j] + 1, j*W2 + L + 1);
    }
    for (let c = 0; c < L; c++) {
      let mxT = -Infinity;
      for (let j = 0; j <= k; j++) {
        const f = F[j*W+c], b = B[j*W2+c+1];
        if (f===0 || b===0) { lt[j]=-Infinity; continue; }
        lt[j] = Math.log(f) + Math.log(w0[c]) + Math.log(b) + (logSF[j]+logSB[j]-logZ) - logZs;
        if (lt[j]>mxT) mxT=lt[j];
      }
      if (mxT===-Infinity) { post[c]=1; continue; }
      let s=0; for (let j=0;j<=k;j++) if (lt[j]>-Infinity) s+=Math.exp(lt[j]-mxT);
      const pe=Math.exp(mxT)*s;
      post[c]= pe>=1?0 : (pe<=0?1:1-pe);
    }
    return post;
  }
  const c0 = Math.exp(m2);
  for (let j = 0; j <= k; j++) wj[j] = Math.exp(wj[j]-m2);
  for (let c = 0; c < L; c++) acc[c] = 0;
  for (let j = 0; j <= k; j++) {
    const fj = wj[j], fb = j*W, bb = j*W2;
    const cLo = loF[j] < 0 ? 0 : loF[j];
    const cHi = hiB[j] - 1 > L - 1 ? L - 1 : hiB[j] - 1;
    for (let c = cLo; c <= cHi; c++) acc[c] += F[fb+c]*B[bb+c+1]*fj;
  }
  for (let c = 0; c < L; c++) {
    const pe = w0[c]*c0*acc[c];
    post[c] = pe>=1?0 : (pe<=0?1:1-pe);
  }
  return post;
}

// Soft (Gibbs) Divide-and-Concur: soft line projections via weightedLine,
// DR update, temperature annealing. prior = sigmoid((2v-1)/T).



const sig = (z)=> z>=0 ? 1/(1+Math.exp(-z)) : Math.exp(z)/(1+Math.exp(z));

// Allocation-free verification of a thresholded grid against the clues.
// Same semantics as verify() in solver.mjs, no per-line allocation.
function verifyGrid(p, grid) {
  const W=p.width, H=p.height;
  for (let y=0;y<H;y++){
    const cl=p.rows[y]; let bi=0, run=0;
    const base=y*W;
    for (let x=0;x<W;x++){
      if (grid[base+x]===FILLED) run++;
      else if (run>0) { if (bi>=cl.length||cl[bi]!==run) return false; bi++; run=0; }
    }
    if (run>0) { if (bi>=cl.length||cl[bi]!==run) return false; bi++; }
    if (bi!==cl.length) return false;
  }
  for (let x=0;x<W;x++){
    const cl=p.cols[x]; let bi=0, run=0;
    for (let y=0;y<H;y++){
      if (grid[y*W+x]===FILLED) run++;
      else if (run>0) { if (bi>=cl.length||cl[bi]!==run) return false; bi++; run=0; }
    }
    if (run>0) { if (bi>=cl.length||cl[bi]!==run) return false; bi++; }
    if (bi!==cl.length) return false;
  }
  return true;
}

function solveSoftDNC(p, opts={}) {
  const { iters=1000, beta=0.7, T0=0.5, T1=0.05, init=0.5, logEvery=0, seed=0, onLowDis=null } = opts;
  const W=p.width, H=p.height, N=W*H;
  const maxL=Math.max(W,H); let maxK=0; for (const c of [...p.rows,...p.cols]) maxK=Math.max(maxK,c.length);
  const S=makeSoft2Scratch(maxL, maxK);
  const x=new Float64Array(N);
  // deterministic seeded initialization perturbation (hash noise in [-0.15,0.15])
  for (let i=0;i<N;i++){ let h=(i*2654435761 ^ (seed+1)*40503 ^ 0x9e3779b9)>>>0; h=(h^(h>>>13))>>>0; h=(h*0x5bd1e995)>>>0; h=(h^(h>>>15))>>>0; x[i]=init+(((h%1000)/1000)-0.5)*0.3; }
  const a=new Float64Array(N), b=new Float64Array(N);
  const line=new Int8Array(maxL).fill(UNKNOWN), prior=new Float64Array(maxL), v=new Float64Array(maxL);
  const gScratch=new Int8Array(N);
  const checkSolved=(arr)=>{
    for(let i=0;i<N;i++) gScratch[i]=arr[i]>=0.5?FILLED:EMPTY;
    return verifyGrid(p,gScratch)?gScratch:null;
  };
  let bestDis=N;
  let bestBelief=null;
  let lastProbeIter=-1000000;
  let nProbes=0;
  for (let it=0; it<iters; it++) {
    const T = T0*Math.pow(T1/T0, it/Math.max(1,iters-1));
    // soft row projection of x
    for (let y=0;y<H;y++){
      for(let xx=0;xx<W;xx++) prior[xx]=sig((2*x[y*W+xx]-1)/T);
      const post=softLine2(prior, W, p.rows[y], S);
      if(!post) return { sol:null, iters:it+1, why:'row-contradiction', bestBelief };
      for(let xx=0;xx<W;xx++) a[y*W+xx]=post[xx];
    }
    const g=checkSolved(a);
    if (g) return { sol:g, iters:it+1, bestBelief };
    // soft column projection of r=2a-x
    for (let xx=0;xx<W;xx++){
      for(let y=0;y<H;y++) prior[y]=sig((2*(2*a[y*W+xx]-x[y*W+xx])-1)/T);
      const post=softLine2(prior, H, p.cols[xx], S);
      if(!post) return { sol:null, iters:it+1, why:'col-contradiction', bestBelief };
      for(let y=0;y<H;y++) b[y*W+xx]=post[y];
    }
    let dis=0; for(let i=0;i<N;i++) if((a[i]>=0.5)!==(b[i]>=0.5)) dis++;
    let improved=false;
    if (dis<bestDis) { bestDis=dis; bestBelief=new Float64Array(N); for(let i=0;i<N;i++) bestBelief[i]=(a[i]+b[i])/2; improved=true; }
    if (dis===0){ const g2=checkSolved(b); if(g2) return { sol:g2, iters:it+1, bestBelief }; }
    // NOTE: no early stops (low-dis / stagnation) — exp2/exp3 2026-12-04: stopping
    // early freezes restarts into spurious attractors; running the full 2000-iter
    // anneal lets the cold dynamics resolve the last disagreements into the true
    // solution. Both stops on (any combination) failed all 5 resistant puzzles.
    // Interleaved polish probe (exp4/exp5 2026-12-04): once the belief is nearly
    // consistent (bestDis<=5), try the hard-DnC polish from it — it often snaps
    // to a solution hundreds of iterations before the anneal finishes (e.g.
    // set3-i007 won at iter 332 of 2000, set5-i010 at iter 110). The probe is
    // read-only on bestBelief so it never affects the soft-DnC trajectory; it
    // only adds early exits. Probed on improvement (>=100 iters apart) or every
    // 400 iters. Betas [0.7,0.5] only (0.9 never won a probe); the final polish
    // below still tries all three. Capped at 2 probes per restart: every observed
    // probe win came on probe #1 or #2, while failures would otherwise burn 5-8
    // probes (~0.5s each) for nothing.
    if (onLowDis && bestDis<=5 && bestBelief && nProbes<2 && ((improved && it-lastProbeIter>=100) || it-lastProbeIter>=400)) {
      lastProbeIter=it; nProbes++;
      const hit=onLowDis(bestBelief, bestDis, it);
      if (hit) return { sol:hit.sol, iters:it+1, via:'polish-early', polishBeta:hit.beta, bestDis, bestBelief };
    }
    for (let i=0;i<N;i++) x[i]+=beta*(b[i]-a[i]);
  }
  return { sol:null, iters, why:'no-converge', bestDis, bestBelief };
}

// Divide-and-Concur (Douglas-Rachford / RRR) nonogram solver.
// State x: real-valued grid. P_A: per-row closest valid line (L2, DP).
// P_B: per-column closest valid line. Iterate x += beta*(P_B(2*P_A(x)-x) - P_A(x)).


// Closest valid placement (L2) for one line.
// v: Float64Array length L (real values). clue: number[] (empty => all zero).
// out: Int8Array length L, filled=1/empty=0. Returns total cost.
// DP: g[j][i] = min cost, first j blocks within [0,i), block j ends exactly at i (cell i-1 filled).
// costEmpty(a,b)=Q[b]-Q[a]; costFilled(a,b)=(Q[b]-Q[a])-2*(P[b]-P[a])+(b-a).
function projectLine(v, L, clue, out, scratch) {
  const P = scratch.P, Q = scratch.Q;
  P[0]=0; Q[0]=0;
  for (let i=0;i<L;i++){ P[i+1]=P[i]+v[i]; Q[i+1]=Q[i]+v[i]*v[i]; }
  const k = clue.length;
  const costEmpty = (a,b)=>Q[b]-Q[a];
  const costFilled = (a,b)=>(Q[b]-Q[a])-2*(P[b]-P[a])+(b-a);
  if (k===0) { for (let i=0;i<L;i++) out[i]=0; return Q[L]; }
  // g[j][i] stored as Float64Array (k+1)*(L+1); backpointer bp[j][i] = s (end of prev block).
  const g = scratch.g, bp = scratch.bp;
  const W = L+1;
  g.fill(Infinity); // native fill; entries are (re)written below before any read
  // j=1
  const c1 = clue[0];
  for (let i=c1;i<=L;i++) { g[1*W+i]=costEmpty(0,i-c1)+costFilled(i-c1,i); bp[1*W+i]=0; }
  for (let j=2;j<=k;j++) {
    const cj = clue[j-1];
    // running min of (g[j-1][s] - Q[s]) over s, with constraint s <= i-cj-1
    let best = Infinity, bestS = -1;
    for (let i=cj;i<=L;i++) {
      const sMax = i-cj-1; // block j starts at i-cj, need >=1 empty gap: prev block ends at s <= sMax
      // extend running min to include s = sMax (if sMax valid and >= needed)
      // We add s values incrementally: at iteration i, the new candidate s is sMax.
      // But s must be >= min position for j-1 blocks. g[j-1][s] is Infinity if invalid.
      if (sMax>=0) {
        const val = g[(j-1)*W+sMax]-Q[sMax];
        if (val<best){ best=val; bestS=sMax; }
      }
      if (best===Infinity) continue;
      g[j*W+i]=best+Q[i-cj]+costFilled(i-cj,i);
      bp[j*W+i]=bestS;
    }
  }
  // final: min over end i of g[k][i] + costEmpty(i, L)
  let bestCost=Infinity, bestI=-1;
  for (let i=0;i<=L;i++){ const c=g[k*W+i]+costEmpty(i,L); if(c<bestCost){bestCost=c;bestI=i;} }
  // reconstruct
  for (let i=0;i<L;i++) out[i]=0;
  let i=bestI;
  for (let j=k;j>=1;j--){
    const cj=clue[j-1];
    for (let t=i-cj;t<i;t++) out[t]=1;
    i=bp[j*W+i];
  }
  return bestCost;
}

function solveDNC(p, opts={}) {
  const { iters=2000, beta=0.7, init=0.5, seed=0, initX=null } = opts;
  const W=p.width, H=p.height, N=W*H;
  const maxL=Math.max(W,H);
  let maxK=0; for (const c of [...p.rows,...p.cols]) maxK=Math.max(maxK,c.length);
  const x=initX?Float64Array.from(initX):new Float64Array(N).fill(init);
  const a=new Int8Array(N), b=new Int8Array(N);
  const v=new Float64Array(maxL), out=new Int8Array(maxL);
  const scratch={ P:new Float64Array(maxL+1), Q:new Float64Array(maxL+1),
    g:new Float64Array((maxK+1)*(maxL+1)), bp:new Int32Array((maxK+1)*(maxL+1)) };
  for (let it=0; it<iters; it++) {
    // P_A: row projections of x
    for (let y=0;y<H;y++){
      for (let xx=0;xx<W;xx++) v[xx]=x[y*W+xx];
      projectLine(v, W, p.rows[y], out, scratch);
      for (let xx=0;xx<W;xx++) a[y*W+xx]=out[xx];
    }
    // check a against columns
    let ok=true;
    for (let xx=0;xx<W;xx++){
      // verify column xx of a against p.cols[xx]
      let run=0, bi=0; const cl=p.cols[xx];
      for (let y=0;y<H;y++){
        if (a[y*W+xx]===1) run++;
        else { if (run>0){ if (bi>=cl.length||cl[bi]!==run){ok=false;break;} bi++; run=0; } }
      }
      if (!ok) break;
      if (run>0){ if (bi>=cl.length||cl[bi]!==run) ok=false; else bi++; }
      if (!ok) break;
      if (bi!==cl.length) { ok=false; break; }
    }
    if (ok) {
      const sol=new Int8Array(N);
      for (let i=0;i<N;i++) sol[i]=a[i]===1?FILLED:EMPTY;
      return { sol, iters:it+1 };
    }
    // r = 2a - x ; P_B(r)
    for (let xx=0;xx<W;xx++){
      for (let y=0;y<H;y++) v[y]=2*a[y*W+xx]-x[y*W+xx];
      projectLine(v, H, p.cols[xx], out, scratch);
      for (let y=0;y<H;y++) b[y*W+xx]=out[y];
    }
    // x += beta*(b - a)
    for (let i=0;i<N;i++) x[i]+=beta*(b[i]-a[i]);
  }
  return { sol:null, iters };
}

// Full pipeline: soft-DnC (seeded restarts) -> hard-DnC polish from belief
// -> (backup) threshold-fix + propagate + DFS.




function solveFull(p, opts={}) {
  const maxSide=Math.max(p.width, p.height);
  const defaultRestarts = maxSide>50 ? 2 : 3;
  const { iters=2000, iters2=null, beta=0.7, T0=0.5, T1=0.05, thresholds=[0.9999,0.999,0.99,0.95,0.9], dfsNodes=100, restarts=defaultRestarts } = opts;
  const itersLate = iters2===null ? iters : iters2;
  const N=p.width*p.height;
  const S={ work:0, nodes:0, maxL:Math.max(p.width,p.height), maxK:0 };
  for (const c of [...p.rows,...p.cols]) S.maxK=Math.max(S.maxK,c.length);
  let bestDis=Infinity;
  for (let seed=0; seed<restarts; seed++) {
    // Seed gate (exp7 2026-12-04): a second/third restart only helps when the
    // first restart got close. Every observed seed>=1 win had seed-0 bestDis<=1;
    // hopeless first beliefs (bestDis 22/38/115) never recovered in a later
    // restart. Skipping the remaining restarts then saves ~11-15s per puzzle.
    // (bestDis stays Infinity after a contradiction return, which carries no
    // bestDis — that must NOT gate: a contradicted restart says nothing about
    // the next seed, so only a finite bestDis>10 blocks.)
    if (seed>0 && Number.isFinite(bestDis) && bestDis>10) break;
    const dnc=solveSoftDNC(p,{iters: seed===0?iters:itersLate,beta,T0,T1,seed,onLowDis:(belief)=>{
      for (const b2 of [0.7, 0.5]) {
        const pol=solveDNC(p,{iters:150,beta:b2,initX:belief});
        if (pol.sol) return { sol:pol.sol, beta:b2 };
      }
      return null;
    }});
    if (dnc.sol) {
      if (dnc.via==='polish-early') return { sol:dnc.sol, via:'dnc+polish-early', seed, dncIters:dnc.iters, polishBeta:dnc.polishBeta, bestDis:dnc.bestDis };
      return { sol:dnc.sol, via:'dnc-direct', seed, dncIters:dnc.iters };
    }
    if (dnc.bestDis<bestDis) bestDis=dnc.bestDis;
    const belief=dnc.bestBelief;
    if (!belief) continue;
    // hard-DnC polish from the belief (cheap, often snaps to a solution)
    for (const b2 of [0.7, 0.5, 0.9]) {
      const pol=solveDNC(p,{iters:150,beta:b2,initX:belief});
      if (pol.sol) return { sol:pol.sol, via:'dnc+polish', seed, polishBeta:b2, polishIters:pol.iters, bestDis:dnc.bestDis };
    }
    // backup: threshold-fix + propagate + DFS.
    // DFS is gated on bestDis<=10: with a far-off belief (bestDis 22/38/98) the
    // search tree is hopeless and burns ~4-6s per puzzle; every observed DFS
    // rescue had bestDis<=2. Propagate itself stays ungated (cheap, can solve).
    for (const th of thresholds) {
      const g=new Int8Array(N);
      let nFixed=0;
      for (let i=0;i<N;i++){ if (belief[i]>th){g[i]=FILLED;nFixed++;} else if (belief[i]<1-th){g[i]=EMPTY;nFixed++;} else g[i]=UNKNOWN; }
      const st=propagate(p, g, S);
      if (st==='contradiction') break;
      if (st==='solved') return { sol:g, via:'dnc+propagate', seed, th, nFixed, bestDis:dnc.bestDis };
      // DFS skipped when bestDis==0 as well: a fully "consistent-looking" belief
      // (dis 0) that polish couldn't crack has never been rescued by DFS in this
      // suite (0 rescues in 3 cases; the only DFS rescue had bestDis 2), while
      // each futile DFS run burns ~1-2s across the thresholds.
      if (dnc.bestDis===0 || dnc.bestDis>10) continue;
      const r=solve(p,{nodes:dfsNodes, startGrid:g});
      if (r.sol) return { sol:r.sol, via:'dnc+dfs', seed, th, nFixed, bestDis:dnc.bestDis, dfsNodes:r.nodes };
    }
  }
  return { sol:null, via:'extraction-failed', bestDis };
}


// ---- driver: /input/<id>/puzzle.txt -> /output/<id>/solution.txt ----
// Paths follow the kit starter: MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override
// the container defaults, so local runs and the grader use the same code.
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function gridText(p, grid) {
  const lines = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
  const p = parsePuzzle(text);
  const r = solveFull(p, { iters: 2000, iters2: 1500 });
  let grid = r.sol;
  if (!grid) {
    // best-effort fallback: all-empty grid (valid format, 0 points, keeps the gate).
    grid = new Int8Array(p.width * p.height).fill(EMPTY);
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(p, grid), 'utf8');
}
