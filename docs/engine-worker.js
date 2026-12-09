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

// ---- Curated Web Opening Book ----
const BOOK = new Map();
(function buildBook() {
  const lines = [
    ["e2e4","e7e5","g1f3","b8c6","f1b5","a7a6","b5a4","g8f6","e1g1","f8e7"],
    ["e2e4","e7e5","g1f3","b8c6","f1c4","f8c5","c2c3","g8f6","d2d3","d7d6"],
    ["e2e4","e7e5","g1f3","b8c6","f1c4","g8f6","d2d3","f8c5","c2c3","d7d6"],
    ["e2e4","c7c5","g1f3","d7d6","d2d4","c5d4","f3d4","g8f6","b1c3","a7a6"],
    ["e2e4","c7c5","g1f3","b8c6","d2d4","c5d4","f3d4","g8f6","b1c3","e7e5"],
    ["e2e4","e7e6","d2d4","d7d5","b1c3","g8f6","e4e5","f6d7"],
    ["e2e4","c7c6","d2d4","d7d5","b1c3","d5e4","c3e4","c8f5"],
    ["d2d4","d7d5","c2c4","e7e6","b1c3","g8f6","c4d5","e6d5","c1g5","f8e7"],
    ["d2d4","d7d5","c2c4","c7c6","g1f3","g8f6","b1c3","d5c4"],
    ["d2d4","g8f6","c2c4","g7g6","b1c3","f8g7","e2e4","d7d6","g1f3","e8g8"],
    ["d2d4","g8f6","c2c4","e7e6","b1c3","f8b4","e2e3","e8g8"],
    ["c2c4","e7e5","b1c3","g8f6","g1f3","b8c6","g2g3","f8b4"],
    ["g1f3","d7d5","g2g3","g8f6","f1g2","e7e6","e1g1","f8e7"]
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

  // Passed pawn bonus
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

  // Open file rook bonus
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
  return (s.turn === "w" ? score : -score) + 12;
}

const TT = new Map();
let nodes = 0, stopTime = 0, aborted = false;

function moveCode(m) {
  return (m.from << 7) | m.to | (m.promo ? m.promo.charCodeAt(0) << 14 : 0);
}

function orderMoves(s, moves, ttCode) {
  return moves.sort((a, b) => {
    const ca = moveCode(a), cb = moveCode(b);
    if (ca === ttCode) return -1;
    if (cb === ttCode) return 1;
    const sa = (a.cap ? 10000 + 10 * MG_V[(s.board[a.to] || "p").toLowerCase()] - MG_V[s.board[a.from].toLowerCase()] : 0) + (a.promo ? 9000 : 0);
    const sb = (b.cap ? 10000 + 10 * MG_V[(s.board[b.to] || "p").toLowerCase()] - MG_V[s.board[b.from].toLowerCase()] : 0) + (b.promo ? 9000 : 0);
    return sb - sa;
  });
}

function quiesce(s, alpha, beta) {
  nodes++;
  if ((nodes & 2047) === 0 && performance.now() >= stopTime) { aborted = true; return 0; }
  const stand = evaluate(s);
  if (stand >= beta) return beta;
  if (stand > alpha) alpha = stand;
  const caps = orderMoves(s, generateMoves(s, true), 0);
  for (const m of caps) {
    const score = -quiesce(applyMove(s, m), -beta, -alpha);
    if (aborted) return 0;
    if (score >= beta) return beta;
    if (score > alpha) alpha = score;
  }
  return alpha;
}

function negamax(s, depth, alpha, beta, ply, pvOut, allowNull) {
  nodes++;
  if ((nodes & 2047) === 0 && performance.now() >= stopTime) { aborted = true; return 0; }
  if (ply > 0 && (s.halfmove >= 100 || isInsufficientMaterial(s))) return 0;

  const inChk = isAttacked(s.board, kingSq(s.board, s.turn), s.turn === "w" ? "b" : "w");
  if (inChk) depth++;
  if (depth <= 0) return quiesce(s, alpha, beta);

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

  // Null-move pruning
  if (allowNull && !isPv && !inChk && depth >= 3 && hasNonPawnMaterial(s, s.turn)) {
    const evalStatic = evaluate(s);
    if (evalStatic >= beta) {
      const ns = cloneState(s);
      ns.ep = -1;
      ns.turn = s.turn === "w" ? "b" : "w";
      const nullPv = [];
      const score = -negamax(ns, depth - 3, -beta, -beta + 1, ply + 1, nullPv, false);
      if (aborted) return 0;
      if (score >= beta && score < 29000) return beta;
    }
  }

  const moves = orderMoves(s, generateMoves(s, false), ttCode);
  if (moves.length === 0) return inChk ? (-30000 + ply) : 0;

  const origAlpha = alpha;
  let bestScore = -Infinity, bestMove = moves[0];

  for (let i = 0; i < moves.length; i++) {
    const m = moves[i];
    const childPv = [];
    const ns = applyMove(s, m);
    let score;
    if (i === 0) {
      score = -negamax(ns, depth - 1, -beta, -alpha, ply + 1, childPv, true);
    } else {
      const red = (depth >= 3 && i >= 4 && !m.cap && !m.promo && !inChk) ? 1 : 0;
      score = -negamax(ns, depth - 1 - red, -alpha - 1, -alpha, ply + 1, childPv, true);
      if (score > alpha && red > 0) score = -negamax(ns, depth - 1, -alpha - 1, -alpha, ply + 1, childPv, true);
      if (score > alpha && score < beta) score = -negamax(ns, depth - 1, -beta, -alpha, ply + 1, childPv, true);
    }
    if (aborted) return 0;

    if (score > bestScore) {
      bestScore = score;
      bestMove = m;
      if (score > alpha) {
        alpha = score;
        pvOut.length = 0;
        pvOut.push(m, ...childPv);
        if (alpha >= beta) break;
      }
    }
  }

  if (TT.size > 80000) TT.clear();
  const flag = bestScore <= origAlpha ? 2 : (bestScore >= beta ? 1 : 0);
  TT.set(key, { depth, score: bestScore, flag, moveCode: moveCode(bestMove) });
  return bestScore;
}

self.onmessage = (e) => {
  const { id, fen, movetime, useBook } = e.data;
  const state = parseFEN(fen);
  const legal = generateMoves(state, false);
  if (!legal.length) { self.postMessage({ type: "done", id, move: null }); return; }

  // Instant opening book response in Play mode
  if (useBook) {
    const bookMoves = BOOK.get(posKey(state));
    if (bookMoves && bookMoves.length) {
      const pick = bookMoves[Math.floor(Math.random() * bookMoves.length)];
      const match = legal.find(x => x.from === pick.from && x.to === pick.to && (x.promo || "") === (pick.promo || ""));
      if (match) {
        self.postMessage({
          type: "done", id, move: match, score: evaluate(state),
          depth: 0, nodes: 0, pv: [match], ms: 0, book: true
        });
        return;
      }
    }
  }

  nodes = 0;
  aborted = false;
  const budget = Number.isFinite(movetime) && movetime > 0 ? movetime : 600;
  const t0 = performance.now();
  stopTime = t0 + budget;

  let bestMove = legal[0], bestScore = 0, bestPv = [legal[0]], bestDepth = 1;

  for (let d = 1; d <= 14; d++) {
    const pv = [];
    const score = negamax(state, d, -32000, 32000, 0, pv, true);
    if (aborted && d > 1) break;
    if (pv.length) {
      bestMove = pv[0];
      bestPv = pv;
      bestScore = score;
      bestDepth = d;
      const ms = Math.max(1, performance.now() - t0);
      self.postMessage({
        type: "info", id, depth: d, score, nodes,
        nps: Math.round((nodes * 1000) / ms),
        pv: pv.slice(0, 8)
      });
    }
    if (Math.abs(score) > 29000 || (performance.now() - t0) > budget * 0.65) break;
  }

  self.postMessage({
    type: "done", id, move: bestMove, score: bestScore,
    depth: bestDepth, nodes, pv: bestPv.slice(0, 8),
    ms: Math.round(performance.now() - t0)
  });
};
