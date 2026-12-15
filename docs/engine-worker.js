"use strict";

const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const isWhite = p => p && p === p.toUpperCase();
const colorOf = p => (!p ? null : isWhite(p) ? "w" : "b");
const sqName = i => "abcdefgh"[i & 7] + (8 - (i >> 3));
const parseSq = s => (8 - parseInt(s[1], 10)) * 8 + "abcdefgh".indexOf(s[0]);

function parseFEN(fen) {
  const parts = fen.trim().split(/\s+/);
  if (parts.length < 4) return null;
  const rows = parts[0].split("/");
  if (rows.length !== 8) return null;
  const board = new Array(64).fill(null);
  for (let r = 0; r < 8; r++) {
    let c = 0;
    for (const ch of rows[r]) {
      if (ch >= "1" && ch <= "8") c += parseInt(ch, 10);
      else if ("PNBRQKpnbrqk".includes(ch)) {
        if (c >= 8) return null;
        board[r * 8 + c++] = ch;
      } else return null;
    }
    if (c !== 8) return null;
  }
  const turn = parts[1] === "b" ? "b" : "w";
  const cr = parts[2];
  const castling = { K: cr.includes("K"), Q: cr.includes("Q"), k: cr.includes("k"), q: cr.includes("q") };
  const ep = parts[3] !== "-" && parts[3].length === 2 ? parseSq(parts[3]) : -1;
  const halfmove = parseInt(parts[4] || "0", 10) || 0;
  const fullmove = parseInt(parts[5] || "1", 10) || 1;
  return { board, turn, castling, ep, halfmove, fullmove };
}

function posKey(s) {
  return (
    s.board.map(p => p || ".").join("") + "|" + s.turn + "|" +
    (s.castling.K ? 1 : 0) + (s.castling.Q ? 1 : 0) +
    (s.castling.k ? 1 : 0) + (s.castling.q ? 1 : 0) + "|" + s.ep
  );
}

function cloneState(s) {
  return {
    board: s.board.slice(),
    turn: s.turn,
    castling: { K: s.castling.K, Q: s.castling.Q, k: s.castling.k, q: s.castling.q },
    ep: s.ep,
    halfmove: s.halfmove,
    fullmove: s.fullmove
  };
}

function kingSq(board, color) {
  return board.indexOf(color === "w" ? "K" : "k");
}

function isAttacked(board, sq, by) {
  if (sq < 0) return false;
  const r = sq >> 3, c = sq & 7;
  const pDir = by === "w" ? 1 : -1;
  const pCh = by === "w" ? "P" : "p";
  for (const dc of [-1, 1]) {
    const nr = r + pDir, nc = c + dc;
    if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && board[nr * 8 + nc] === pCh) return true;
  }
  const nCh = by === "w" ? "N" : "n";
  for (const [dr, dc] of [[-2,-1],[-2,1],[-1,-2],[-1,2],[1,-2],[1,2],[2,-1],[2,1]]) {
    const nr = r + dr, nc = c + dc;
    if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && board[nr * 8 + nc] === nCh) return true;
  }
  const kCh = by === "w" ? "K" : "k";
  for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) {
    if (!dr && !dc) continue;
    const nr = r + dr, nc = c + dc;
    if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && board[nr * 8 + nc] === kCh) return true;
  }
  const bCh = by === "w" ? "B" : "b", qCh = by === "w" ? "Q" : "q", rCh = by === "w" ? "R" : "r";
  for (const [dr, dc] of [[-1,-1],[-1,1],[1,-1],[1,1]]) {
    let nr = r + dr, nc = c + dc;
    while (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
      const p = board[nr * 8 + nc];
      if (p) { if (p === bCh || p === qCh) return true; break; }
      nr += dr; nc += dc;
    }
  }
  for (const [dr, dc] of [[-1,0],[1,0],[0,-1],[0,1]]) {
    let nr = r + dr, nc = c + dc;
    while (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
      const p = board[nr * 8 + nc];
      if (p) { if (p === rCh || p === qCh) return true; break; }
      nr += dr; nc += dc;
    }
  }
  return false;
}

function applyMove(s, m) {
  const ns = cloneState(s);
  const b = ns.board;
  const p = b[m.from];
  const target = b[m.to];
  ns.ep = -1;
  ns.halfmove = (p.toLowerCase() === "p" || target || m.ep) ? 0 : ns.halfmove + 1;
  b[m.from] = null;
  if (m.ep) b[s.turn === "w" ? m.to + 8 : m.to - 8] = null;
  b[m.to] = m.promo ? (s.turn === "w" ? m.promo.toUpperCase() : m.promo) : p;
  if (m.castle === "K") { b[63] = null; b[61] = "R"; }
  if (m.castle === "Q") { b[56] = null; b[59] = "R"; }
  if (m.castle === "k") { b[7]  = null; b[5]  = "r"; }
  if (m.castle === "q") { b[0]  = null; b[3]  = "r"; }
  if (m.doublePush) ns.ep = (m.from + m.to) >> 1;
  if (m.from === 60 || m.to === 60) { ns.castling.K = false; ns.castling.Q = false; }
  if (m.from === 4  || m.to === 4 ) { ns.castling.k = false; ns.castling.q = false; }
  if (m.from === 63 || m.to === 63) ns.castling.K = false;
  if (m.from === 56 || m.to === 56) ns.castling.Q = false;
  if (m.from === 7  || m.to === 7 ) ns.castling.k = false;
  if (m.from === 0  || m.to === 0 ) ns.castling.q = false;
  if (s.turn === "b") ns.fullmove++;
  ns.turn = s.turn === "w" ? "b" : "w";
  return ns;
}

function generateMoves(s, capturesOnly) {
  const moves = [];
  const us = s.turn, them = us === "w" ? "b" : "w";
  const b = s.board;
  for (let i = 0; i < 64; i++) {
    const p = b[i];
    if (!p || colorOf(p) !== us) continue;
    const r = i >> 3, c = i & 7, pt = p.toLowerCase();
    if (pt === "p") {
      const dir = us === "w" ? -1 : 1;
      const startRank = us === "w" ? 6 : 1;
      const promoRank = us === "w" ? 0 : 7;
      const one = (r + dir) * 8 + c;
      if (!b[one]) {
        if (r + dir === promoRank) {
          if (capturesOnly) moves.push({ from: i, to: one, promo: "q" });
          else for (const pr of ["q","r","b","n"]) moves.push({ from: i, to: one, promo: pr });
        } else if (!capturesOnly) {
          moves.push({ from: i, to: one });
          const two = (r + 2 * dir) * 8 + c;
          if (r === startRank && !b[two]) moves.push({ from: i, to: two, doublePush: true });
        }
      }
      for (const dc of [-1, 1]) {
        const nc = c + dc;
        if (nc < 0 || nc > 7) continue;
        const to = (r + dir) * 8 + nc;
        if (b[to] && colorOf(b[to]) === them) {
          if (r + dir === promoRank) {
            for (const pr of (capturesOnly ? ["q"] : ["q","r","b","n"]))
              moves.push({ from: i, to, promo: pr, cap: true });
          } else moves.push({ from: i, to, cap: true });
        } else if (to === s.ep) {
          moves.push({ from: i, to, ep: true, cap: true });
        }
      }
    } else if (pt === "n") {
      for (const [dr, dc] of [[-2,-1],[-2,1],[-1,-2],[-1,2],[1,-2],[1,2],[2,-1],[2,1]]) {
        const nr = r + dr, nc = c + dc;
        if (nr < 0 || nr > 7 || nc < 0 || nc > 7) continue;
        const to = nr * 8 + nc;
        if (!b[to] && !capturesOnly) moves.push({ from: i, to });
        else if (b[to] && colorOf(b[to]) === them) moves.push({ from: i, to, cap: true });
      }
    } else if (pt === "k") {
      for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) {
        if (!dr && !dc) continue;
        const nr = r + dr, nc = c + dc;
        if (nr < 0 || nr > 7 || nc < 0 || nc > 7) continue;
        const to = nr * 8 + nc;
        if (!b[to] && !capturesOnly) moves.push({ from: i, to });
        else if (b[to] && colorOf(b[to]) === them) moves.push({ from: i, to, cap: true });
      }
      if (!capturesOnly) {
        if (us === "w") {
          if (s.castling.K && !b[61] && !b[62] && !isAttacked(b,60,"b") && !isAttacked(b,61,"b") && !isAttacked(b,62,"b"))
            moves.push({ from: 60, to: 62, castle: "K" });
          if (s.castling.Q && !b[59] && !b[58] && !b[57] && !isAttacked(b,60,"b") && !isAttacked(b,59,"b") && !isAttacked(b,58,"b"))
            moves.push({ from: 60, to: 58, castle: "Q" });
        } else {
          if (s.castling.k && !b[5] && !b[6] && !isAttacked(b,4,"w") && !isAttacked(b,5,"w") && !isAttacked(b,6,"w"))
            moves.push({ from: 4, to: 6, castle: "k" });
          if (s.castling.q && !b[3] && !b[2] && !b[1] && !isAttacked(b,4,"w") && !isAttacked(b,3,"w") && !isAttacked(b,2,"w"))
            moves.push({ from: 4, to: 2, castle: "q" });
        }
      }
    } else {
      const dirs = pt === "b" ? [[-1,-1],[-1,1],[1,-1],[1,1]]
                 : pt === "r" ? [[-1,0],[1,0],[0,-1],[0,1]]
                 : [[-1,-1],[-1,1],[1,-1],[1,1],[-1,0],[1,0],[0,-1],[0,1]];
      for (const [dr, dc] of dirs) {
        let nr = r + dr, nc = c + dc;
        while (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
          const to = nr * 8 + nc;
          if (!b[to]) { if (!capturesOnly) moves.push({ from: i, to }); }
          else { if (colorOf(b[to]) === them) moves.push({ from: i, to, cap: true }); break; }
          nr += dr; nc += dc;
        }
      }
    }
  }
  return moves.filter(m => {
    const ns = applyMove(s, m);
    return !isAttacked(ns.board, kingSq(ns.board, us), them);
  });
}

function isInsufficientMaterial(s) {
  let minors = 0;
  for (let i = 0; i < 64; i++) {
    const p = s.board[i];
    if (!p) continue;
    const pt = p.toLowerCase();
    if (pt === "p" || pt === "r" || pt === "q") return false;
    if (pt === "n" || pt === "b") minors++;
  }
  return minors <= 1;
}

function hasNonPawnMaterial(s, color) {
  for (let i = 0; i < 64; i++) {
    const p = s.board[i];
    if (!p || colorOf(p) !== color) continue;
    const pt = p.toLowerCase();
    if (pt !== "p" && pt !== "k") return true;
  }
  return false;
}

// ---- Exact Retrograde-Analyzed KPK Bitbase + 3/4-Piece Endgame TB ----
// Coordinates inside bitbase use standard a1=0..h8=63 (rank 0..7, file 0..7)
const TB_SCORE_WIN = 20000;
const KPK_SIZE = 2 * 64 * 64 * 24;
let KPK_TABLE = null;

function kpkIdx(stm, wk, bk, psq) {
  const pf = psq & 7;
  const pr = (psq >> 3) - 1; // 0..5
  return (((stm * 64 + wk) * 64 + bk) * 24) + (pr * 4 + pf);
}

function kAdj(a, b) {
  return Math.abs((a & 7) - (b & 7)) <= 1 && Math.abs((a >> 3) - (b >> 3)) <= 1;
}

function pAtt(psq, t) {
  return ((t >> 3) === (psq >> 3) + 1) && (Math.abs((t & 7) - (psq & 7)) === 1);
}

function initKPK() {
  if (KPK_TABLE) return;
  KPK_TABLE = new Uint8Array(KPK_SIZE); // 0=UNK, 1=INV, 2=DRAW, 3=WIN
  const kingMoves = new Array(64);
  for (let sq = 0; sq < 64; sq++) {
    const r = sq >> 3, f = sq & 7, arr = [];
    for (let dr = -1; dr <= 1; dr++) for (let df = -1; df <= 1; df++) {
      if (!dr && !df) continue;
      const nr = r + dr, nf = f + df;
      if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) arr.push((nr << 3) | nf);
    }
    kingMoves[sq] = arr;
  }

  for (let stm = 0; stm < 2; stm++) {
    for (let wk = 0; wk < 64; wk++) {
      for (let bk = 0; bk < 64; bk++) {
        const adj = kAdj(wk, bk);
        for (let pr = 1; pr <= 6; pr++) {
          for (let pf = 0; pf < 4; pf++) {
            const psq = (pr << 3) | pf;
            const idx = kpkIdx(stm, wk, bk, psq);
            if (wk === bk || wk === psq || bk === psq || adj) { KPK_TABLE[idx] = 1; continue; }
            if (stm === 0 && pAtt(psq, bk)) { KPK_TABLE[idx] = 1; continue; }
            if (stm === 0) {
              if (pr === 6) {
                const promo = psq + 8;
                if (promo !== wk && promo !== bk && (!kAdj(bk, promo) || kAdj(wk, promo))) {
                  KPK_TABLE[idx] = 3;
                }
              }
            } else {
              let hasLegal = false, canCap = false;
              const km = kingMoves[bk];
              for (let i = 0; i < km.length; i++) {
                const to = km[i];
                if (kAdj(wk, to) || pAtt(psq, to)) continue;
                hasLegal = true;
                if (to === psq) canCap = true;
              }
              if (!hasLegal || canCap) KPK_TABLE[idx] = 2;
            }
          }
        }
      }
    }
  }

  let changed = true;
  while (changed) {
    changed = false;
    for (let stm = 0; stm < 2; stm++) {
      for (let wk = 0; wk < 64; wk++) {
        for (let bk = 0; bk < 64; bk++) {
          for (let pr = 1; pr <= 6; pr++) {
            for (let pf = 0; pf < 4; pf++) {
              const psq = (pr << 3) | pf;
              const idx = kpkIdx(stm, wk, bk, psq);
              if (KPK_TABLE[idx] !== 0) continue;
              if (stm === 0) {
                let anyWin = false, allDraw = true;
                const km = kingMoves[wk];
                for (let i = 0; i < km.length; i++) {
                  const to = km[i];
                  if (to === psq || kAdj(to, bk)) continue;
                  const ch = KPK_TABLE[kpkIdx(1, to, bk, psq)];
                  if (ch === 3) { anyWin = true; break; }
                  if (ch !== 2) allDraw = false;
                }
                if (!anyWin && pr < 6) {
                  const p1 = psq + 8;
                  if (p1 !== wk && p1 !== bk) {
                    const ch = KPK_TABLE[kpkIdx(1, wk, bk, p1)];
                    if (ch === 3) anyWin = true;
                    else if (ch !== 2) allDraw = false;
                    if (!anyWin && pr === 1) {
                      const p2 = psq + 16;
                      if (p2 !== wk && p2 !== bk) {
                        const ch2 = KPK_TABLE[kpkIdx(1, wk, bk, p2)];
                        if (ch2 === 3) anyWin = true;
                        else if (ch2 !== 2) allDraw = false;
                      }
                    }
                  }
                }
                if (anyWin) { KPK_TABLE[idx] = 3; changed = true; }
                else if (allDraw) { KPK_TABLE[idx] = 2; changed = true; }
              } else {
                let anyDraw = false, allWin = true;
                const km = kingMoves[bk];
                for (let i = 0; i < km.length; i++) {
                  const to = km[i];
                  if (kAdj(wk, to) || pAtt(psq, to)) continue;
                  if (to === psq) { anyDraw = true; break; }
                  const ch = KPK_TABLE[kpkIdx(0, wk, to, psq)];
                  if (ch === 2) { anyDraw = true; break; }
                  if (ch !== 3) allWin = false;
                }
                if (anyDraw) { KPK_TABLE[idx] = 2; changed = true; }
                else if (allWin) { KPK_TABLE[idx] = 3; changed = true; }
              }
            }
          }
        }
      }
    }
  }
  for (let i = 0; i < KPK_SIZE; i++) if (KPK_TABLE[i] === 0) KPK_TABLE[i] = 2;
}

function probeTB(s, ply) {
  const b = s.board;
  let count = 0, wk = -1, bk = -1, wp = -1, bp = -1, wb = -1, bb = -1;
  let wn = 0, bn = 0, wB = 0, bB = 0, majors = 0, pawns = 0;
  for (let i = 0; i < 64; i++) {
    const p = b[i];
    if (!p) continue;
    count++;
    if (count > 4) return null;
    if (p === "K") wk = i;
    else if (p === "k") bk = i;
    else if (p === "P") { wp = i; pawns++; }
    else if (p === "p") { bp = i; pawns++; }
    else if (p === "B") { wb = i; wB++; }
    else if (p === "b") { bb = i; bB++; }
    else if (p === "N") wn++;
    else if (p === "n") bn++;
    else majors++;
  }
  if (count <= 2) return { wdl: "DRAW", score: 0 };

  if (count === 3) {
    if (wp >= 0 || bp >= 0) {
      initKPK();
      // Convert JS board index (0=a8..63=h1) to a1=0..h8=63 via sq ^ 56
      let cwk = wk ^ 56, cbk = bk ^ 56, cpsq, stm;
      const whiteOwns = wp >= 0;
      if (whiteOwns) {
        cpsq = wp ^ 56;
        stm = s.turn === "w" ? 0 : 1;
      } else {
        const tmp = cwk;
        cwk = cbk ^ 56;
        cbk = tmp ^ 56;
        cpsq = (bp ^ 56) ^ 56; // = bp!
        stm = s.turn === "b" ? 0 : 1;
      }
      if ((cpsq & 7) >= 4) { cwk ^= 7; cbk ^= 7; cpsq ^= 7; }
      const wins = KPK_TABLE[kpkIdx(stm, cwk, cbk, cpsq)] === 3;
      if (!wins) return { wdl: "DRAW", score: 0 };
      const stmWins = (whiteOwns && s.turn === "w") || (!whiteOwns && s.turn === "b");
      const pr = cpsq >> 3;
      const dist = Math.max(Math.abs((cwk & 7) - (cpsq & 7)), Math.abs((cwk >> 3) - pr));
      const bdist = Math.max(Math.abs((cbk & 7) - (cpsq & 7)), Math.abs((cbk >> 3) - pr));
      const sc = TB_SCORE_WIN - ply + pr * 40 - dist * 8 + bdist * 4;
      return stmWins ? { wdl: "WIN", score: sc } : { wdl: "LOSS", score: -sc };
    }
    if (wn + bn + wB + bB === 1) return { wdl: "DRAW", score: 0 };
  }

  if (count === 4) {
    if (wn === 2 || bn === 2) return { wdl: "DRAW", score: 0 };
    if (majors === 0 && pawns === 0 && (wn + wB) === 1 && (bn + bB) === 1) {
      return { wdl: "DRAW", score: 0 };
    }
    // Wrong-colored bishop + rook pawn draw
    if (wp >= 0 && wb >= 0 && pawns === 1 && wB === 1) {
      const pf = wp & 7;
      if (pf === 0 || pf === 7) {
        const promo = pf === 0 ? 0 : 7; // a8=0, h8=7 in JS coords
        const promoLight = (((promo >> 3) + (promo & 7)) & 1) === 0;
        const bLight = (((wb >> 3) + (wb & 7)) & 1) === 0;
        if (promoLight !== bLight) {
          const dist = Math.max(Math.abs((bk & 7) - (promo & 7)), Math.abs((bk >> 3) - (promo >> 3)));
          if (dist <= 1) return { wdl: "DRAW", score: 0 };
        }
      }
    }
    if (bp >= 0 && bb >= 0 && pawns === 1 && bB === 1) {
      const pf = bp & 7;
      if (pf === 0 || pf === 7) {
        const promo = pf === 0 ? 56 : 63; // a1=56, h1=63 in JS coords
        const promoLight = (((promo >> 3) + (promo & 7)) & 1) === 0;
        const bLight = (((bb >> 3) + (bb & 7)) & 1) === 0;
        if (promoLight !== bLight) {
          const dist = Math.max(Math.abs((wk & 7) - (promo & 7)), Math.abs((wk >> 3) - (promo >> 3)));
          if (dist <= 1) return { wdl: "DRAW", score: 0 };
        }
      }
    }
  }
  return null;
}

// ---- Engine-Grade Web Opening Book (46 Deep Modern Lines) ----
const BOOK = new Map();
(function buildBook() {
  const lines = [
    // Ruy Lopez (Berlin, Marshall, Anti-Marshall, Closed, Archangel, Open)
    ["e2e4","e7e5","g1f3","b8c6","f1b5","g8f6","e1g1","f6e4","d2d4","f8e7","d1e2","e4d6","b5c6","b7c6"],
    ["e2e4","e7e5","g1f3","b8c6","f1b5","g8f6","d2d3","f8c5","c2c3","e8g8","e1g1","d7d6"],
    ["e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5a4","g8f6","e1g1","f8e7","f1e1","b7b5","a4b3","e8g8","c2c3","d7d5"],
    ["e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5a4","g8f6","e1g1","f8e7","f1e1","b7b5","a4b3","e8g8","a2a4","c8b7"],
    ["e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5a4","g8f6","e1g1","f8e7","f1e1","b7b5","a4b3","d7d6","c2c3","e8g8","h2h3"],
    ["e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5a4","g8f6","e1g1","b7b5","a4b3","f8c5","c2c3","d7d6"],
    ["e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5a4","g8f6","e1g1","f6e4","d2d4","b7b5","a4b3","d7d5"],
    // Italian Game, Scotch, Petrov
    ["e2e4","e7e5","g1f3","b8c6","f1c4","f8c5","c2c3","g8f6","d2d3","d7d6","e1g1","a7a6","a2a4","e8g8"],
    ["e2e4","e7e5","g1f3","b8c6","f1c4","g8f6","d2d3","f8c5","c2c3","d7d6","e1g1","a7a5"],
    ["e2e4","e7e5","g1f3","b8c6","f1c4","g8f6","f3g5","d7d5","e4d5","c6a5","c4b5","c7c6"],
    ["e2e4","e7e5","g1f3","b8c6","d2d4","e5d4","f3d4","g8f6","d4c6","b7c6","e4e5","d8e7"],
    ["e2e4","e7e5","g1f3","g8f6","f3e5","d7d6","e5f3","f6e4","d2d4","d6d5","f1d3","f8d6"],
    // Sicilian Defense (Najdorf, Sveshnikov, Rossolimo, Moscow, Dragon, Classical, Taimanov, Alapin)
    ["e2e4","c7c5","g1f3","d7d6","d2d4","c5d4","f3d4","g8f6","b1c3","a7a6","c1e3","e7e5","d4b3","c8e6","f2f3"],
    ["e2e4","c7c5","g1f3","d7d6","d2d4","c5d4","f3d4","g8f6","b1c3","a7a6","c1g5","e7e6","f2f4","d8b6"],
    ["e2e4","c7c5","g1f3","d7d6","d2d4","c5d4","f3d4","g8f6","b1c3","a7a6","f1e2","e7e5","d4b3","f8e7"],
    ["e2e4","c7c5","g1f3","d7d6","d2d4","c5d4","f3d4","g8f6","b1c3","a7a6","h2h3","e7e5","d4e2"],
    ["e2e4","c7c5","g1f3","b8c6","d2d4","c5d4","f3d4","g8f6","b1c3","e7e5","d4b5","d7d6","c1g5","a7a6","b5a3","b7b5"],
    ["e2e4","c7c5","g1f3","b8c6","f1b5","g7g6","e1g1","f8g7","f1e1","g8f6","c2c3","e8g8"],
    ["e2e4","c7c5","g1f3","d7d6","f1b5","c8d7","b5d7","d8d7","e1g1","g8f6","d1e2","b8c6"],
    ["e2e4","c7c5","g1f3","d7d6","d2d4","c5d4","f3d4","g8f6","b1c3","g7g6","c1e3","f8g7","f2f3","e8g8","d1d2","b8c6"],
    ["e2e4","c7c5","g1f3","d7d6","d2d4","c5d4","f3d4","g8f6","b1c3","b8c6","c1g5","e7e6","d1d2","a7a6"],
    ["e2e4","c7c5","g1f3","e7e6","d2d4","c5d4","f3d4","b8c6","b1c3","d8c7","f1e2","a7a6"],
    ["e2e4","c7c5","c2c3","g8f6","e4e5","f6d5","d2d4","c5d4","g1f3","b8c6"],
    // French & Caro-Kann
    ["e2e4","e7e6","d2d4","d7d5","b1c3","g8f6","e4e5","f6d7","f2f4","c7c5","g1f3","b8c6","c1e3"],
    ["e2e4","e7e6","d2d4","d7d5","b1c3","f8b4","e4e5","c7c5","a2a3","b4c3","b2c3","g8e7"],
    ["e2e4","e7e6","d2d4","d7d5","b1d2","c7c5","e4d5","d8d5","g1f3","c5d4","f1c4","d5d6"],
    ["e2e4","c7c6","d2d4","d7d5","e4e5","c8f5","g1f3","e7e6","f1e2","c6c5","c1e3"],
    ["e2e4","c7c6","d2d4","d7d5","b1c3","d5e4","c3e4","c8f5","e4g3","f5g6","h2h4","h7h6","g1f3"],
    ["e2e4","c7c6","b1c3","d7d5","g1f3","c8g4","h2h3","g4f3","d1f3","e7e6","d2d3"],
    // QGD, Ragozin, Slav, Semi-Slav, Catalan
    ["d2d4","d7d5","c2c4","e7e6","b1c3","g8f6","c4d5","e6d5","c1g5","c7c6","e2e3","f8e7","f1d3"],
    ["d2d4","d7d5","c2c4","e7e6","g1f3","g8f6","b1c3","f8b4","c4d5","e6d5","c1g5","h7h6","g5h4"],
    ["d2d4","d7d5","c2c4","e7e6","g1f3","g8f6","b1c3","d5c4","e2e4","f8b4","f1c4","f6e4"],
    ["d2d4","d7d5","c2c4","c7c6","g1f3","g8f6","b1c3","d5c4","a2a4","c8f5","e2e3","e7e6","f1c4"],
    ["d2d4","d7d5","c2c4","c7c6","g1f3","g8f6","b1c3","e7e6","e2e3","b8d7","f1d3","d5c4","d3c4","b7b5"],
    ["d2d4","g8f6","c2c4","e7e6","g1f3","d7d5","g2g3","f8e7","f1g2","e8g8","e1g1","d5c4","d1c2"],
    ["d2d4","g8f6","c2c4","e7e6","g2g3","d7d5","f1g2","d5c4","g1f3","b8c6","d1a4","f8b4"],
    // Nimzo-Indian, QID, Grunfeld, KID, Benoni, London
    ["d2d4","g8f6","c2c4","e7e6","b1c3","f8b4","e2e3","e8g8","f1d3","d7d5","g1f3","c7c5","e1g1"],
    ["d2d4","g8f6","c2c4","e7e6","b1c3","f8b4","d1c2","e8g8","a2a3","b4c3","c2c3","d7d5"],
    ["d2d4","g8f6","c2c4","e7e6","g1f3","b7b6","g2g3","c8a6","b2b3","f8b4","c1d2","b4e7"],
    ["d2d4","g8f6","c2c4","g7g6","b1c3","d7d5","c4d5","f6d5","e2e4","d5c3","b2c3","f8g7","g1f3","c7c5"],
    ["d2d4","g8f6","c2c4","g7g6","b1c3","f8g7","e2e4","d7d6","g1f3","e8g8","f1e2","e7e5","e1g1","b8c6"],
    ["d2d4","g8f6","c2c4","c7c5","d4d5","e7e6","b1c3","e6d5","c4d5","d7d6","e2e4","g7g6"],
    ["d2d4","d7d5","c1f4","g8f6","e2e3","c7c5","c2c3","b8c6","b1d2","e7e6","g1f3"],
    // English & Reti
    ["c2c4","e7e5","b1c3","g8f6","g1f3","b8c6","g2g3","d7d5","c4d5","f6d5","f1g2","d5b6"],
    ["c2c4","c7c5","g1f3","g8f6","b1c3","b8c6","d2d4","c5d4","f3d4","e7e6","g2g3"],
    ["g1f3","d7d5","g2g3","g8f6","f1g2","e7e6","e1g1","f8e7","d2d3","e8g8","b1d2"]
  ];
  for (const line of lines) {
    let s = parseFEN(START_FEN);
    for (const uci of line) {
      const legal = generateMoves(s, false);
      const from = parseSq(uci.slice(0, 2));
      const to = parseSq(uci.slice(2, 4));
      const m = legal.find(x => x.from === from && x.to === to);
      if (!m) break;
      const k = posKey(s);
      if (!BOOK.has(k)) BOOK.set(k, []);
      const arr = BOOK.get(k);
      if (!arr.some(x => x.from === m.from && x.to === m.to)) arr.push(m);
      s = applyMove(s, m);
    }
  }
})();

const MG_V = { p: 82, n: 337, b: 365, r: 477, q: 1025, k: 0 };
const EG_V = { p: 94, n: 281, b: 297, r: 512, q: 936, k: 0 };
const PHASE_W = { p: 0, n: 1, b: 1, r: 2, q: 4, k: 0 };
const MG_PST = {
  p:[0,0,0,0,0,0,0,0,98,134,61,95,68,126,34,-11,-6,7,26,31,65,56,25,-20,-14,13,6,21,23,12,17,-23,-27,-2,-5,12,17,6,10,-25,-26,-4,-4,-10,3,3,33,-12,-35,-1,-20,-23,-15,24,38,-22,0,0,0,0,0,0,0,0],
  n:[-167,-89,-34,-49,61,-97,-15,-107,-73,-41,72,36,23,62,7,-17,-47,60,37,65,84,129,73,44,-9,17,19,53,37,69,18,22,-13,4,16,13,28,19,21,-8,-23,-9,12,10,19,17,25,-16,-29,-53,-12,-3,-1,18,-14,-19,-105,-21,-58,-33,-17,-28,-19,-23],
  b:[-29,4,-82,-37,-25,-42,7,-8,-26,16,-18,-13,30,59,18,-47,-16,37,43,40,35,50,37,-2,-4,5,19,50,37,37,7,-2,-6,13,13,26,34,12,10,4,0,15,15,15,14,27,18,10,4,15,16,0,7,21,33,1,-33,-3,-14,-21,-13,-12,-39,-21],
  r:[32,42,32,51,63,9,31,43,27,32,58,62,80,67,26,44,-5,19,26,36,17,45,61,16,-24,-11,7,26,24,35,-8,-20,-36,-26,-12,-1,9,-7,6,-23,-45,-25,-16,-17,3,0,-5,-33,-44,-16,-20,-9,-1,11,-6,-71,-19,-13,1,17,16,7,-37,-26],
  q:[-28,0,29,12,59,44,43,45,-24,-39,-5,1,-16,57,28,54,-13,-17,7,8,29,56,47,57,-27,-27,-16,-16,-1,17,-2,1,-9,-26,-9,-10,-2,-4,3,-3,-14,2,-11,-2,-5,2,14,5,-35,-8,11,2,8,15,-3,1,-1,-18,-9,10,-15,-25,-31,-50],
  k:[-65,23,16,-15,-56,-34,2,13,29,-1,-20,-7,-8,-4,-38,-29,-9,24,2,-16,-20,6,22,-22,-17,-20,-12,-27,-30,-25,-14,-36,-49,-1,-27,-39,-46,-44,-33,-51,-14,-14,-22,-46,-44,-30,-15,-27,1,7,-8,-64,-43,-16,9,8,-15,36,12,-54,8,-28,24,14]
};
const EG_PST = {
  p:[0,0,0,0,0,0,0,0,178,173,158,134,147,132,165,187,94,100,85,67,56,53,82,84,32,24,13,5,-2,4,17,17,13,9,-3,-7,-7,-8,3,-1,4,7,-6,1,0,-5,-1,-8,13,8,8,10,13,0,2,-7,0,0,0,0,0,0,0,0],
  n:[-58,-38,-13,-28,-31,-27,-63,-99,-25,-8,-25,-2,-9,-25,-24,-52,-24,-20,10,9,-1,-9,-19,-41,-17,3,22,22,22,11,8,-18,-18,-6,16,25,16,17,4,-18,-23,-3,-1,15,10,-3,-20,-22,-42,-20,-10,-5,-2,-20,-23,-44,-29,-51,-23,-15,-22,-18,-50,-64],
  b:[-14,-21,-11,-8,-7,-9,-17,-24,-8,-4,7,-12,-3,-13,-4,-14,2,-8,0,-1,-2,6,0,4,-3,9,12,9,14,10,3,2,-6,3,13,19,7,10,-3,-9,-12,-3,8,10,13,3,-7,-15,-14,-18,-7,-1,4,-9,-15,-27,-23,-9,-23,-5,-9,-16,-5,-17],
  r:[13,10,18,15,12,12,8,5,11,13,13,11,-3,3,8,3,7,7,7,5,4,-3,-5,-3,4,3,13,1,2,1,-1,2,3,5,8,4,-5,-6,-8,-11,-4,0,-5,-1,-7,-12,-8,-16,-6,-6,0,2,-9,-9,-11,-3,-9,2,3,-1,-5,-13,4,-20],
  q:[-9,22,22,27,27,19,10,20,-17,20,32,41,58,25,30,0,-20,6,9,49,47,35,19,9,3,22,24,45,57,40,57,36,-18,28,19,47,31,34,39,23,-16,-27,15,6,9,17,10,5,-22,-23,-30,-16,-16,-23,-36,-32,-33,-28,-22,-43,-5,-32,-20,-41],
  k:[-74,-35,-18,-18,-11,15,4,-17,-12,17,14,17,17,38,23,11,10,17,23,15,20,45,44,13,-8,22,24,27,26,33,26,3,-18,-4,21,24,27,23,9,-11,-19,-3,11,21,23,16,7,-9,-27,-11,4,13,14,4,-5,-17,-53,-34,-21,-11,-28,-14,-24,-43]
};
const PASSED_EG = [0, 12, 22, 38, 65, 105, 160, 0];

function evaluate(s) {
  let mgW = 0, mgB = 0, egW = 0, egB = 0, phase = 0, wB = 0, bB = 0;
  const b = s.board;
  const wPawnFiles = [0,0,0,0,0,0,0,0];
  const bPawnFiles = [0,0,0,0,0,0,0,0];
  const wPawns = [];
  const bPawns = [];

  for (let i = 0; i < 64; i++) {
    const p = b[i];
    if (!p) continue;
    const pt = p.toLowerCase();
    phase += PHASE_W[pt];
    if (isWhite(p)) {
      mgW += MG_V[pt] + MG_PST[pt][i];
      egW += EG_V[pt] + EG_PST[pt][i];
      if (pt === "b") wB++;
      else if (pt === "p") { wPawnFiles[i & 7]++; wPawns.push(i); }
    } else {
      const mi = i ^ 56;
      mgB += MG_V[pt] + MG_PST[pt][mi];
      egB += EG_V[pt] + EG_PST[pt][mi];
      if (pt === "b") bB++;
      else if (pt === "p") { bPawnFiles[i & 7]++; bPawns.push(i); }
    }
  }
  if (wB >= 2) { mgW += 30; egW += 45; }
  if (bB >= 2) { mgB += 30; egB += 45; }

  for (const sq of wPawns) {
    const r = sq >> 3, c = sq & 7;
    let passed = true;
    for (const bp of bPawns) {
      if ((bp >> 3) < r && Math.abs((bp & 7) - c) <= 1) { passed = false; break; }
    }
    if (passed) { mgW += PASSED_EG[7 - r] >> 1; egW += PASSED_EG[7 - r]; }
  }
  for (const sq of bPawns) {
    const r = sq >> 3, c = sq & 7;
    let passed = true;
    for (const wp of wPawns) {
      if ((wp >> 3) > r && Math.abs((wp & 7) - c) <= 1) { passed = false; break; }
    }
    if (passed) { mgB += PASSED_EG[r] >> 1; egB += PASSED_EG[r]; }
  }

  for (let i = 0; i < 64; i++) {
    const p = b[i];
    if (p === "R") {
      const f = i & 7;
      if (!wPawnFiles[f]) { mgW += bPawnFiles[f] ? 12 : 24; egW += bPawnFiles[f] ? 8 : 16; }
    } else if (p === "r") {
      const f = i & 7;
      if (!bPawnFiles[f]) { mgB += wPawnFiles[f] ? 12 : 24; egB += wPawnFiles[f] ? 8 : 16; }
    }
  }

  const mgP = Math.min(phase, 24), egP = 24 - mgP;
  const score = Math.trunc(((mgW - mgB) * mgP + (egW - egB) * egP) / 24);
  let ev = (s.turn === "w" ? score : -score) + 12;
  if (respect50MoveRule && s.halfmove >= 14) {
    ev = Math.trunc((ev * (200 - Math.min(s.halfmove, 100))) / 200);
  }
  return ev;
}

const TT = new Map();
const KILLERS = Array.from({ length: 64 }, () => [0, 0]);
const HISTORY = [new Int32Array(4096), new Int32Array(4096)];
const ROOT_NODES = new Float64Array(4096);
let nodes = 0, stopTime = 0, aborted = false, respect50MoveRule = true;

function moveCode(m) {
  return (m.from << 7) | m.to | (m.promo ? m.promo.charCodeAt(0) << 14 : 0);
}

function orderMoves(s, moves, ttCode, ply) {
  const sideIdx = s.turn === "w" ? 0 : 1;
  const k0 = ply < 64 ? KILLERS[ply][0] : 0;
  const k1 = ply < 64 ? KILLERS[ply][1] : 0;
  const hist = HISTORY[sideIdx];
  const scored = moves.map(m => {
    const c = moveCode(m);
    let sc = 0;
    if (c === ttCode) sc = 2000000;
    else if (m.cap) sc = 1000000 + 100 * MG_V[(s.board[m.to] || "p").toLowerCase()] - MG_V[s.board[m.from].toLowerCase()];
    else if (m.promo) sc = 900000;
    else if (c === k0) sc = 800000;
    else if (c === k1) sc = 700000;
    else sc = hist[(m.from << 6) | m.to];
    return { m, sc };
  });
  scored.sort((a, b) => b.sc - a.sc);
  return scored.map(x => x.m);
}

function quiesce(s, alpha, beta, ply) {
  nodes++;
  if ((nodes & 2047) === 0 && performance.now() >= stopTime) { aborted = true; return 0; }
  const tb = probeTB(s, ply);
  if (tb) return tb.score;

  const stand = evaluate(s);
  if (stand >= beta) return beta;
  if (stand > alpha) alpha = stand;
  if (stand + 1050 < alpha && hasNonPawnMaterial(s, s.turn)) return alpha;

  const caps = orderMoves(s, generateMoves(s, true), 0, ply);
  for (const m of caps) {
    const score = -quiesce(applyMove(s, m), -beta, -alpha, ply + 1);
    if (aborted) return 0;
    if (score >= beta) return beta;
    if (score > alpha) alpha = score;
  }
  return alpha;
}

function negamax(s, depth, alpha, beta, ply, pvOut, allowNull) {
  nodes++;
  if ((nodes & 2047) === 0 && performance.now() >= stopTime) { aborted = true; return 0; }
  const isRoot = ply === 0;
  if (!isRoot && ((respect50MoveRule && s.halfmove >= 100) || isInsufficientMaterial(s))) return 0;

  if (!isRoot) {
    const tb = probeTB(s, ply);
    if (tb) return tb.score;
  }

  const inChk = isAttacked(s.board, kingSq(s.board, s.turn), s.turn === "w" ? "b" : "w");
  if (inChk) depth++;
  if (depth <= 0 || ply >= 60) return quiesce(s, alpha, beta, ply);

  const key = posKey(s);
  const tt = TT.get(key);
  const isPv = (beta - alpha) > 1;
  let ttCode = 0;
  if (tt) {
    ttCode = tt.moveCode;
    if (!isPv && tt.depth >= depth) {
      if (tt.flag === 0) return tt.score;
      if (tt.flag === 1 && tt.score >= beta) return tt.score;
      if (tt.flag === 2 && tt.score <= alpha) return tt.score;
    }
  }

  const evalStatic = inChk ? -32000 : evaluate(s);

  // Reverse Futility Pruning
  if (!isPv && !inChk && depth <= 4 && Math.abs(beta) < 19000) {
    if (evalStatic - 85 * depth >= beta) return evalStatic;
  }

  // Null-move pruning
  if (allowNull && !isPv && !inChk && depth >= 3 && evalStatic >= beta && hasNonPawnMaterial(s, s.turn)) {
    const ns = cloneState(s);
    ns.ep = -1;
    ns.turn = s.turn === "w" ? "b" : "w";
    const nullPv = [];
    const R = 2 + (depth >> 2);
    const score = -negamax(ns, depth - 1 - R, -beta, -beta + 1, ply + 1, nullPv, false);
    if (aborted) return 0;
    if (score >= beta && score < 19000) return beta;
  }

  const moves = orderMoves(s, generateMoves(s, false), ttCode, ply);
  if (moves.length === 0) return inChk ? (-30000 + ply) : 0;

  const origAlpha = alpha;
  const sideIdx = s.turn === "w" ? 0 : 1;
  let bestScore = -Infinity, bestMove = moves[0];

  for (let i = 0; i < moves.length; i++) {
    const m = moves[i];
    const childPv = [];
    const ns = applyMove(s, m);
    const nodesBefore = isRoot ? nodes : 0;
    let score;
    if (i === 0) {
      score = -negamax(ns, depth - 1, -beta, -alpha, ply + 1, childPv, true);
    } else {
      let red = 0;
      if (depth >= 3 && i >= 3 && !m.cap && !m.promo && !inChk) {
        red = 1 + (i >= 8 && depth >= 5 ? 1 : 0);
        if (isPv) red = Math.max(0, red - 1);
      }
      score = -negamax(ns, depth - 1 - red, -alpha - 1, -alpha, ply + 1, childPv, true);
      if (score > alpha && red > 0) score = -negamax(ns, depth - 1, -alpha - 1, -alpha, ply + 1, childPv, true);
      if (score > alpha && score < beta) score = -negamax(ns, depth - 1, -beta, -alpha, ply + 1, childPv, true);
    }
    if (isRoot) ROOT_NODES[(m.from << 6) | m.to] += (nodes - nodesBefore);
    if (aborted) return 0;

    if (score > bestScore) {
      bestScore = score;
      bestMove = m;
      if (score > alpha) {
        alpha = score;
        pvOut.length = 0;
        pvOut.push(m, ...childPv);
        if (alpha >= beta) {
          if (!m.cap && !m.promo && ply < 64) {
            const mc = moveCode(m);
            if (KILLERS[ply][0] !== mc) {
              KILLERS[ply][1] = KILLERS[ply][0];
              KILLERS[ply][0] = mc;
            }
            const hIdx = (m.from << 6) | m.to;
            HISTORY[sideIdx][hIdx] = Math.min(30000, HISTORY[sideIdx][hIdx] + depth * depth);
          }
          break;
        }
      }
    }
  }

  if (TT.size > 120000) TT.clear();
  const flag = bestScore <= origAlpha ? 2 : (bestScore >= beta ? 1 : 0);
  TT.set(key, { depth, score: bestScore, flag, moveCode: moveCode(bestMove) });
  return bestScore;
}

let activeSearchId = 0;

// ---- AegisChess v4.11.1 WebAssembly + NNUE v11 Backend ----
const WASM_NETWORK_FILE = "aegis-v11.nnue";
const WASM_CACHE_VER = "4.11.1";

let wasmMod = null;
let wasmApi = null;
let wasmReady = false;
let wasmNnueActive = false;
let wasmVersion = "4.11.1";
let wasmRule50State = true;
let wasmMultiPvState = 1;
let wasmStreamCtx = null;

function uciToJsMove(state, uci) {
  if (!uci || uci.length < 4 || uci === "none" || uci === "0000") return null;
  const from = parseSq(uci.slice(0, 2));
  const to = parseSq(uci.slice(2, 4));
  const promo = uci.length >= 5 ? uci[4].toLowerCase() : "";
  const legal = generateMoves(state, false);
  return legal.find(m => m.from === from && m.to === to && (m.promo || "") === promo) || null;
}

function uciPvToJsMoves(state, uciTokens, maxLen) {
  const out = [];
  let cur = state;
  const limit = Math.min(uciTokens.length, maxLen || 12);
  for (let i = 0; i < limit; i++) {
    const m = uciToJsMove(cur, uciTokens[i]);
    if (!m) break;
    out.push(m);
    cur = applyMove(cur, m);
  }
  return out;
}

function onWasmStdout(line) {
  if (!wasmStreamCtx || typeof line !== "string") return;
  if (!line.startsWith("info ")) return;
  const ctx = wasmStreamCtx;
  if (ctx.id !== activeSearchId) return;

  const tokens = line.trim().split(/\s+/);
  let depth = 0, multipv = 1, score = 0, hasScore = false, nodesVal = 0, npsVal = 0, timeVal = 0;
  let pvStart = -1;

  for (let i = 1; i < tokens.length; i++) {
    const t = tokens[i];
    if (t === "depth" && i + 1 < tokens.length) {
      depth = parseInt(tokens[++i], 10) || 0;
    } else if (t === "multipv" && i + 1 < tokens.length) {
      multipv = parseInt(tokens[++i], 10) || 1;
    } else if (t === "score" && i + 2 < tokens.length) {
      const kind = tokens[++i];
      const val = parseInt(tokens[++i], 10) || 0;
      if (kind === "cp") {
        score = val;
        hasScore = true;
      } else if (kind === "mate") {
        score = val > 0 ? (30000 - Math.max(1, 2 * val - 1)) : -(30000 - Math.max(1, 2 * (-val)));
        hasScore = true;
      }
    } else if (t === "nodes" && i + 1 < tokens.length) {
      nodesVal = parseInt(tokens[++i], 10) || 0;
    } else if (t === "nps" && i + 1 < tokens.length) {
      npsVal = parseInt(tokens[++i], 10) || 0;
    } else if (t === "time" && i + 1 < tokens.length) {
      timeVal = parseInt(tokens[++i], 10) || 0;
    } else if (t === "pv") {
      pvStart = i + 1;
      break;
    }
  }

  if (!hasScore || depth <= 0 || pvStart < 0) return;
  const pvTokens = tokens.slice(pvStart);
  const pvMoves = uciPvToJsMoves(ctx.state, pvTokens, ctx.maxPv);
  if (!pvMoves.length) return;

  const elapsedMs = ctx.isAnalyze ? Math.max(1, Math.round(performance.now() - ctx.t0)) : Math.max(1, timeVal);
  const totalNodes = ctx.isAnalyze ? (ctx.baseNodes + nodesVal) : nodesVal;
  const computedNps = npsVal > 0 ? npsVal : Math.round((totalNodes * 1000) / elapsedMs);

  if (multipv === 1) {
    ctx.lastDepth = depth;
    ctx.lastScore = score;
    ctx.lastNodes = nodesVal;
    ctx.lastPv = pvMoves;
  }

  self.postMessage({
    type: "info",
    id: ctx.id,
    depth,
    multipv,
    score,
    nodes: totalNodes,
    nps: computedNps,
    pv: pvMoves,
    ms: elapsedMs,
    tb: ctx.rootTB ? ctx.rootTB.wdl : null,
    backend: "wasm"
  });
}

async function initWasmEngine() {
  try {
    if (typeof AegisWasm === "undefined") {
      try {
        importScripts("aegis-wasm.js?v=" + WASM_CACHE_VER);
      } catch (_) {
        importScripts("aegis-wasm.js");
      }
    }
    if (typeof AegisWasm !== "function") {
      throw new Error("AegisWasm factory unavailable");
    }

    const mod = await AegisWasm({
      locateFile: (path) => path.endsWith(".wasm") ? (path + "?v=" + WASM_CACHE_VER) : path,
      print: onWasmStdout,
      printErr: () => {}
    });

    const api = {
      init: mod.cwrap("aegis_init", "number", ["number"]),
      loadNnue: mod.cwrap("aegis_load_nnue", "number", ["string"]),
      nnueActive: mod.cwrap("aegis_nnue_active", "number", []),
      version: mod.cwrap("aegis_version", "string", []),
      setRule50: mod.cwrap("aegis_set_rule50", null, ["number"]),
      setMultiPv: mod.cwrap("aegis_set_multipv", null, ["number"]),
      clearTT: mod.cwrap("aegis_clear_tt", null, []),
      search: mod.cwrap("aegis_search", "string", [
        "string", "number", "number", "number", "number", "number", "number"
      ])
    };

    api.init(32);
    wasmVersion = api.version() || WASM_CACHE_VER;

    try {
      let resp = await fetch(WASM_NETWORK_FILE + "?v=" + WASM_CACHE_VER);
      if (!resp.ok) resp = await fetch(WASM_NETWORK_FILE);
      if (resp.ok) {
        const buf = new Uint8Array(await resp.arrayBuffer());
        mod.FS.writeFile("/" + WASM_NETWORK_FILE, buf);
        api.loadNnue("/" + WASM_NETWORK_FILE);
      }
    } catch (_) {
      // HCE fallback inside WASM if NNUE fetch fails
    }

    wasmNnueActive = api.nnueActive() === 1;
    wasmMod = mod;
    wasmApi = api;
    wasmReady = true;

    self.postMessage({
      type: "ready",
      backend: "wasm",
      nnue: wasmNnueActive,
      version: wasmVersion,
      network: wasmNnueActive ? WASM_NETWORK_FILE : null
    });
  } catch (err) {
    wasmReady = false;
    self.postMessage({
      type: "ready",
      backend: "js",
      nnue: false,
      version: WASM_CACHE_VER,
      network: null,
      error: err && err.message ? err.message : String(err)
    });
  }
}

const wasmInitPromise = initWasmEngine();

function runWasmSearch(id, fen, state, legal, rootTB, data) {
  const { movetime, mode, clockMs, incMs } = data;
  const isAuto = mode === "auto";
  const isAnalyze = mode === "analyze";
  const reqMultiPv = isAnalyze ? Math.max(1, Math.min(3, parseInt(data.multiPv || 1, 10) || 1)) : 1;
  const t0 = performance.now();

  if (wasmRule50State !== respect50MoveRule) {
    wasmRule50State = respect50MoveRule;
    wasmApi.setRule50(respect50MoveRule ? 1 : 0);
    wasmApi.clearTT();
  }
  if (wasmMultiPvState !== reqMultiPv) {
    wasmMultiPvState = reqMultiPv;
    wasmApi.setMultiPv(reqMultiPv);
  }

  // Analysis mode: incremental depth-by-depth with persistent TT so stop/position changes remain responsive
  if (isAnalyze) {
    let d = 1;
    let totalNodes = 0;
    let bestMove = legal[0], bestScore = 0, bestPv = [legal[0]], bestDepth = 1;

    function stepWasmAnalyze() {
      if (id !== activeSearchId) return;

      const ctx = {
        id, state, rootTB, t0,
        isAnalyze: true,
        baseNodes: totalNodes,
        maxPv: 12,
        lastDepth: 0, lastScore: 0, lastNodes: 0, lastPv: null
      };
      wasmStreamCtx = ctx;
      const raw = wasmApi.search(fen, d, 0, 0, 0, 0, 0);
      wasmStreamCtx = null;

      if (id !== activeSearchId) return;

      const parts = (raw || "").split("|");
      const bestUci = parts[0] || "none";
      const score = parseInt(parts[1] || "0", 10) || 0;
      const reachedDepth = parseInt(parts[2] || String(d), 10) || d;
      const iterNodes = parseInt(parts[3] || "0", 10) || 0;
      const pvStr = parts[5] || "";
      totalNodes += iterNodes;

      const parsedBest = uciToJsMove(state, bestUci) || (ctx.lastPv && ctx.lastPv[0]) || bestMove;
      const parsedPv = pvStr ? uciPvToJsMoves(state, pvStr.trim().split(/\s+/), 12) : (ctx.lastPv || [parsedBest]);

      bestMove = parsedBest;
      bestScore = score;
      bestDepth = reachedDepth;
      bestPv = parsedPv.length ? parsedPv : [bestMove];

      if (ctx.lastDepth < reachedDepth) {
        const ms = Math.max(1, Math.round(performance.now() - t0));
        self.postMessage({
          type: "info",
          id,
          depth: reachedDepth,
          score: bestScore,
          nodes: totalNodes,
          nps: Math.round((totalNodes * 1000) / ms),
          pv: bestPv,
          ms,
          tb: rootTB ? rootTB.wdl : null,
          backend: "wasm"
        });
      }

      if ((reqMultiPv === 1 && Math.abs(bestScore) > 29000) || d >= 64) {
        self.postMessage({
          type: "done",
          id,
          move: bestMove,
          score: bestScore,
          depth: bestDepth,
          nodes: totalNodes,
          pv: bestPv,
          ms: Math.round(performance.now() - t0),
          tb: rootTB ? rootTB.wdl : null,
          backend: "wasm"
        });
        return;
      }

      d++;
      setTimeout(stepWasmAnalyze, 0);
    }

    stepWasmAnalyze();
    return;
  }

  // Play / Hint mode: delegate directly to AegisChess C++17 search + time manager
  let maxDepth = 64, mt = 0, wtime = 0, btime = 0, winc = 0, binc = 0;
  if (isAuto) {
    if (clockMs && clockMs > 0) {
      const clk = Math.max(50, Math.round(clockMs));
      const inc = Math.max(0, Math.round(incMs || 0));
      wtime = clk;
      btime = clk;
      winc = inc;
      binc = inc;
    } else {
      mt = 1500;
    }
  } else {
    mt = Number.isFinite(movetime) && movetime > 0 ? Math.round(movetime) : 750;
  }

  const ctx = {
    id, state, rootTB, t0,
    isAnalyze: false,
    baseNodes: 0,
    maxPv: 10,
    lastDepth: 0, lastScore: 0, lastNodes: 0, lastPv: null
  };
  wasmStreamCtx = ctx;
  const raw = wasmApi.search(fen, maxDepth, mt, wtime, btime, winc, binc);
  wasmStreamCtx = null;

  if (id !== activeSearchId) return;

  const parts = (raw || "").split("|");
  const bestUci = parts[0] || "none";
  const score = parseInt(parts[1] || "0", 10) || 0;
  const depth = parseInt(parts[2] || "1", 10) || 1;
  const nodesVal = parseInt(parts[3] || "0", 10) || 0;
  const msVal = parseInt(parts[4] || "0", 10) || Math.round(performance.now() - t0);
  const pvStr = parts[5] || "";

  const bestMove = uciToJsMove(state, bestUci) || (ctx.lastPv && ctx.lastPv[0]) || legal[0];
  const pvMoves = pvStr ? uciPvToJsMoves(state, pvStr.trim().split(/\s+/), 10) : (ctx.lastPv || [bestMove]);

  self.postMessage({
    type: "done",
    id,
    move: bestMove,
    score,
    depth,
    nodes: nodesVal,
    pv: pvMoves.length ? pvMoves : [bestMove],
    ms: msVal,
    tb: rootTB ? rootTB.wdl : null,
    backend: "wasm"
  });
}

self.onmessage = async (e) => {
  const data = e.data;
  if (data.type === "stop") {
    activeSearchId++;
    aborted = true;
    return;
  }

  const { id, fen, movetime, mode, clockMs, incMs, useBook } = data;
  const nextRule50 = data.fiftyMoveRule !== false;
  if (nextRule50 !== respect50MoveRule) {
    respect50MoveRule = nextRule50;
    TT.clear();
  }
  activeSearchId = id;

  await wasmInitPromise;
  if (id !== activeSearchId) return;

  const state = parseFEN(fen);
  const legal = generateMoves(state, false);
  if (!legal.length) { self.postMessage({ type: "done", id, move: null }); return; }

  const rootTB = probeTB(state, 0);

  // Instant opening book response in Play mode
  if (useBook) {
    const bookMoves = BOOK.get(posKey(state));
    if (bookMoves && bookMoves.length) {
      const pick = bookMoves[Math.floor(Math.random() * bookMoves.length)];
      const match = legal.find(x => x.from === pick.from && x.to === pick.to && (x.promo || "") === (pick.promo || ""));
      if (match) {
        self.postMessage({
          type: "done", id, move: match, score: evaluate(state),
          depth: 0, nodes: 0, pv: [match], ms: 0, book: true,
          tb: rootTB ? rootTB.wdl : null,
          backend: wasmReady ? "wasm" : "js"
        });
        return;
      }
    }
  }

  // Prefer the real C++17 AegisChess v4.11.1 WASM + NNUE v11 engine
  if (wasmReady && wasmApi) {
    runWasmSearch(id, fen, state, legal, rootTB, data);
    return;
  }

  nodes = 0;
  aborted = false;
  ROOT_NODES.fill(0);
  for (let i = 0; i < 64; i++) { KILLERS[i][0] = 0; KILLERS[i][1] = 0; }
  for (let i = 0; i < 4096; i++) { HISTORY[0][i] >>= 1; HISTORY[1][i] >>= 1; }

  const isAuto = mode === "auto";
  const isAnalyze = mode === "analyze";
  const t0 = performance.now();

  // Analysis mode: continuous infinite iterative deepening (no time management cutoff)
  if (isAnalyze) {
    stopTime = Infinity;
    let bestMove = legal[0], bestScore = 0, bestPv = [legal[0]], bestDepth = 1;
    let prevScore = 0;
    let d = 1;

    function stepAnalyzeDepth() {
      if (id !== activeSearchId) return;
      aborted = false;

      let alpha = -32000, beta = 32000, delta = 35;
      if (d >= 4 && Math.abs(prevScore) < 19000) {
        alpha = prevScore - delta;
        beta  = prevScore + delta;
      }

      let pv = [], score = 0;
      while (true) {
        pv = [];
        score = negamax(state, d, alpha, beta, 0, pv, true);
        if (id !== activeSearchId || aborted) return;
        if (score <= alpha) {
          alpha = Math.max(-32000, score - delta);
          delta *= 2;
          if (delta > 1200) alpha = -32000;
        } else if (score >= beta) {
          beta = Math.min(32000, score + delta);
          delta *= 2;
          if (delta > 1200) beta = -32000;
        } else {
          break;
        }
      }

      if (id !== activeSearchId) return;
      prevScore = score;
      if (pv.length) {
        bestMove = pv[0];
        bestPv = pv;
        bestScore = score;
        bestDepth = d;
        const ms = Math.max(1, performance.now() - t0);
        self.postMessage({
          type: "info", id, depth: d, score, nodes,
          nps: Math.round((nodes * 1000) / ms),
          pv: pv.slice(0, 12),
          ms: Math.round(ms),
          tb: rootTB ? rootTB.wdl : null
        });
      }

      if (Math.abs(score) > 29000 || d >= 64) {
        self.postMessage({
          type: "done", id, move: bestMove, score: bestScore,
          depth: bestDepth, nodes, pv: bestPv.slice(0, 12),
          ms: Math.round(performance.now() - t0),
          tb: rootTB ? rootTB.wdl : null
        });
        return;
      }

      d++;
      setTimeout(stepAnalyzeDepth, 0);
    }

    stepAnalyzeDepth();
    return;
  }

  // Play / Hint mode: smart time management
  let softLimit, hardLimit;
  if (isAuto) {
    if (clockMs && clockMs > 0) {
      const base = clockMs / 28 + (incMs || 0) * 0.75;
      softLimit = Math.max(120, Math.min(base, clockMs * 0.25));
      hardLimit = Math.max(200, Math.min(base * 2.4, clockMs * 0.65));
    } else {
      softLimit = 1400;
      hardLimit = 3600;
    }
  } else {
    const fixed = Number.isFinite(movetime) && movetime > 0 ? movetime : 750;
    softLimit = fixed;
    hardLimit = Math.round(fixed * 1.15);
  }

  stopTime = t0 + hardLimit;

  let bestMove = legal[0], bestScore = 0, bestPv = [legal[0]], bestDepth = 1;
  let prevScore = 0, prevBestCode = 0, bestStability = 0;

  for (let d = 1; d <= 32; d++) {
    let alpha = -32000, beta = 32000, delta = 35;
    if (d >= 4 && Math.abs(prevScore) < 19000) {
      alpha = prevScore - delta;
      beta  = prevScore + delta;
    }

    let pv = [], score = 0;
    while (true) {
      pv = [];
      score = negamax(state, d, alpha, beta, 0, pv, true);
      if (aborted && d > 1) break;
      if (score <= alpha) {
        alpha = Math.max(-32000, score - delta);
        delta *= 2;
        if (delta > 1200) alpha = -32000;
      } else if (score >= beta) {
        beta = Math.min(32000, score + delta);
        delta *= 2;
        if (delta > 1200) beta = 32000;
      } else {
        break;
      }
    }

    if (aborted && d > 1) break;

    const scoreDrop = prevScore - score;
    prevScore = score;
    if (pv.length) {
      bestMove = pv[0];
      bestPv = pv;
      bestScore = score;
      bestDepth = d;
      const mc = moveCode(bestMove);
      if (mc === prevBestCode) bestStability++;
      else { prevBestCode = mc; bestStability = 0; }

      const ms = Math.max(1, performance.now() - t0);
      self.postMessage({
        type: "info", id, depth: d, score, nodes,
        nps: Math.round((nodes * 1000) / ms),
        pv: pv.slice(0, 10),
        ms: Math.round(ms),
        tb: rootTB ? rootTB.wdl : null
      });
    }

    // Immediate exit on forced mate or single legal move in play mode
    if (Math.abs(score) > 29000) break;
    if (legal.length === 1 && d >= 3) break;

    const elapsed = performance.now() - t0;
    if (isAuto) {
      const bestNodes = ROOT_NODES[(bestMove.from << 6) | bestMove.to];
      const bestFrac = nodes > 0 ? bestNodes / nodes : 0.5;
      let factor = 1.0;
      if (scoreDrop >= 25) factor *= 1.4;
      else if (bestStability === 0 && d >= 5) factor *= 1.3;
      else if (bestFrac >= 0.72 && bestStability >= 3 && d >= 6) factor *= 0.45;
      else if (bestStability >= 4 && d >= 6) factor *= 0.60;
      if (bestFrac < 0.40 && d >= 6) factor *= 1.3;
      const dynSoft = Math.min(hardLimit, Math.max(250, softLimit * factor));
      if (elapsed >= dynSoft) break;
    } else {
      if (elapsed >= softLimit * 0.85) break;
    }
  }

  self.postMessage({
    type: "done", id, move: bestMove, score: bestScore,
    depth: bestDepth, nodes, pv: bestPv.slice(0, 10),
    ms: Math.round(performance.now() - t0),
    tb: rootTB ? rootTB.wdl : null
  });
};
