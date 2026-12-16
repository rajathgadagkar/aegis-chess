"use strict";

(() => {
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

  function toFEN(s) {
    let out = "";
    for (let r = 0; r < 8; r++) {
      let empty = 0;
      for (let c = 0; c < 8; c++) {
        const p = s.board[r * 8 + c];
        if (!p) empty++;
        else { if (empty) { out += empty; empty = 0; } out += p; }
      }
      if (empty) out += empty;
      if (r < 7) out += "/";
    }
    const cr = (s.castling.K ? "K" : "") + (s.castling.Q ? "Q" : "") +
               (s.castling.k ? "k" : "") + (s.castling.q ? "q" : "") || "-";
    return `${out} ${s.turn} ${cr} ${s.ep >= 0 ? sqName(s.ep) : "-"} ${s.halfmove} ${s.fullmove}`;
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

  function generateMoves(s) {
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
            for (const pr of ["q","r","b","n"]) moves.push({ from: i, to: one, promo: pr });
          } else {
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
              for (const pr of ["q","r","b","n"]) moves.push({ from: i, to, promo: pr, cap: true });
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
          if (!b[to]) moves.push({ from: i, to });
          else if (colorOf(b[to]) === them) moves.push({ from: i, to, cap: true });
        }
      } else if (pt === "k") {
        for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) {
          if (!dr && !dc) continue;
          const nr = r + dr, nc = c + dc;
          if (nr < 0 || nr > 7 || nc < 0 || nc > 7) continue;
          const to = nr * 8 + nc;
          if (!b[to]) moves.push({ from: i, to });
          else if (colorOf(b[to]) === them) moves.push({ from: i, to, cap: true });
        }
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
      } else {
        const dirs = pt === "b" ? [[-1,-1],[-1,1],[1,-1],[1,1]]
                   : pt === "r" ? [[-1,0],[1,0],[0,-1],[0,1]]
                   : [[-1,-1],[-1,1],[1,-1],[1,1],[-1,0],[1,0],[0,-1],[0,1]];
        for (const [dr, dc] of dirs) {
          let nr = r + dr, nc = c + dc;
          while (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
            const to = nr * 8 + nc;
            if (!b[to]) moves.push({ from: i, to });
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

  // ---- ECO Opening Detector ----
  const OPENINGS_DB = [
    ["e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7", "C84 · Ruy Lopez: Closed Defense"],
    ["e4 e5 Nf3 Nc6 Bb5 Nf6", "C65 · Ruy Lopez: Berlin Defense"],
    ["e4 e5 Nf3 Nc6 Bb5 a6", "C70 · Ruy Lopez: Morphy Defense"],
    ["e4 e5 Nf3 Nc6 Bb5", "C60 · Ruy Lopez"],
    ["e4 e5 Nf3 Nc6 Bc4 Bc5 c3 Nf6", "C54 · Italian Game: Giuoco Piano"],
    ["e4 e5 Nf3 Nc6 Bc4 Bc5", "C50 · Italian Game: Giuoco Piano"],
    ["e4 e5 Nf3 Nc6 Bc4 Nf6", "C55 · Italian Game: Two Knights Defense"],
    ["e4 e5 Nf3 Nc6 Bc4", "C50 · Italian Game"],
    ["e4 e5 Nf3 Nc6 d4 exd4 Nxd4", "C45 · Scotch Game"],
    ["e4 e5 Nf3 Nc6 Nc3 Nf6", "C47 · Four Knights Game"],
    ["e4 e5 Nf3 Nf6", "C42 · Petrov's Defense"],
    ["e4 e5 f4", "C30 · King's Gambit"],
    ["e4 e5", "C20 · King's Pawn Game"],
    ["e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 a6", "B90 · Sicilian Defense: Najdorf"],
    ["e4 c5 Nf3 d6 d4 cxd4 Nxd4 Nf6 Nc3 g6", "B70 · Sicilian Defense: Dragon"],
    ["e4 c5 Nf3 Nc6 d4 cxd4 Nxd4 Nf6 Nc3 e5", "B33 · Sicilian Defense: Sveshnikov"],
    ["e4 c5 Nf3 Nc6 Bb5", "B30 · Sicilian Defense: Rossolimo"],
    ["e4 c5 c3", "B22 · Sicilian Defense: Alapin"],
    ["e4 c5 Nf3 d6 d4 cxd4 Nxd4", "B54 · Open Sicilian"],
    ["e4 c5", "B20 · Sicilian Defense"],
    ["e4 e6 d4 d5 Nc3 Bb4", "C15 · French Defense: Winawer"],
    ["e4 e6 d4 d5 Nc3 Nf6", "C11 · French Defense: Classical"],
    ["e4 e6 d4 d5 Nd2", "C03 · French Defense: Tarrasch"],
    ["e4 e6 d4 d5 e5", "C02 · French Defense: Advance"],
    ["e4 e6", "C00 · French Defense"],
    ["e4 c6 d4 d5 Nc3 dxe4 Nxe4 Bf5", "B18 · Caro-Kann: Classical"],
    ["e4 c6 d4 d5 e5", "B12 · Caro-Kann: Advance"],
    ["e4 c6 d4 d5 exd5 cxd5", "B13 · Caro-Kann: Exchange"],
    ["e4 c6", "B10 · Caro-Kann Defense"],
    ["e4 d5 exd5 Qxd5", "B01 · Scandinavian Defense"],
    ["e4 d6 d4 Nf6 Nc3 g6", "B07 · Pirc Defense"],
    ["e4 Nf6", "B02 · Alekhine's Defense"],
    ["d4 d5 c4 e6 Nc3 Nf6 Bg5", "D50 · Queen's Gambit Declined"],
    ["d4 d5 c4 e6", "D30 · Queen's Gambit Declined"],
    ["d4 d5 c4 c6", "D10 · Slav Defense"],
    ["d4 d5 c4 dxc4", "D20 · Queen's Gambit Accepted"],
    ["d4 d5 c4", "D06 · Queen's Gambit"],
    ["d4 d5 Bf4", "D02 · London System"],
    ["d4 Nf6 c4 e6 Nc3 Bb4", "E20 · Nimzo-Indian Defense"],
    ["d4 Nf6 c4 e6 Nf3 b6", "E12 · Queen's Indian Defense"],
    ["d4 Nf6 c4 e6 g3", "E00 · Catalan Opening"],
    ["d4 Nf6 c4 g6 Nc3 Bg7 e4 d6", "E60 · King's Indian Defense"],
    ["d4 Nf6 c4 g6 Nc3 d5", "D80 · Grunfeld Defense"],
    ["d4 Nf6 c4 c5 d5", "A60 · Benoni Defense"],
    ["d4 Nf6", "A45 · Indian Defense"],
    ["d4 d5", "D00 · Queen's Pawn Game"],
    ["c4 e5", "A20 · English Opening: Reversed Sicilian"],
    ["c4 c5", "A30 · English Opening: Symmetrical"],
    ["c4", "A10 · English Opening"],
    ["Nf3 d5 g3", "A07 · King's Indian Attack"],
    ["Nf3", "A04 · Reti Opening"],
    ["e4", "B00 · King's Pawn Opening"],
    ["d4", "A40 · Queen's Pawn Opening"]
  ];

  function detectOpening(plyIdx) {
    if (plyIdx === 0) return "Starting Position";
    const sans = [];
    for (let i = 1; i <= plyIdx; i++) {
      sans.push(timeline[i].san.replace(/[+#]/g, ""));
    }
    const str = sans.join(" ");
    for (const [prefix, name] of OPENINGS_DB) {
      if (str === prefix || str.startsWith(prefix + " ")) return name;
    }
    return "Custom Position";
  }

  const PIECE_SVGS = (() => {
    const svg = (inner) => "data:image/svg+xml;utf8," + encodeURIComponent(
      `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 45 45">${inner}</svg>`
    );
    return {
      P: svg(`<path d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z" fill="#fff" stroke="#111827" stroke-width="1.6" stroke-linecap="round"/>`),
      p: svg(`<path d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z" fill="#1e293b" stroke="#020617" stroke-width="1.6" stroke-linecap="round"/>`),
      R: svg(`<g fill="#fff" stroke="#111827" stroke-width="1.5" stroke-linejoin="round"><path d="M9 39h27v-3H9v3zM12 36v-4h21v4H12zM11 14V9h4v2h5V9h5v2h5V9h4v5"/><path d="M34 14l-3 3H14l-3-3"/><path d="M31 17v12.5H14V17"/><path d="M31 29.5l1.5 2.5h-20l1.5-2.5"/></g>`),
      r: svg(`<g fill="#1e293b" stroke="#020617" stroke-width="1.5" stroke-linejoin="round"><path d="M9 39h27v-3H9v3zM12.5 32l1.5-2.5h17l1.5 2.5h-20zM12 36v-4h21v4H12z"/><path d="M14 29.5v-13h17v13H14zM14 16.5L11 14h23l-3 2.5H14zM11 14V9h4v2h5V9h5v2h5V9h4v5H11z"/><path d="M12 35.5h21M13 31.5h19M14 29.5h17M14 16.5h17M11 14h23" fill="none" stroke="#cbd5e1" stroke-width="1"/></g>`),
      N: svg(`<g fill="#fff" stroke="#111827" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21"/><path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4.003 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.994-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.992 2.5-3c1 0 1 3 1 3"/><circle cx="15" cy="15.5" r="1" fill="#111827"/></g>`),
      n: svg(`<g fill="#1e293b" stroke="#020617" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21"/><path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4.003 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.994-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.992 2.5-3c1 0 1 3 1 3"/><circle cx="15" cy="15.5" r="1" fill="#e2e8f0" stroke="#e2e8f0"/></g>`),
      B: svg(`<g fill="#fff" stroke="#111827" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.354.49-2.323.47-3-.5 1.354-1.94 3-2 3-2z"/><path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/><circle cx="22.5" cy="8" r="2.5"/><path d="M17.5 26h10M15 30h15m-7.5-14.5v5M20 18h5" fill="none"/></g>`),
      b: svg(`<g fill="#1e293b" stroke="#020617" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.354.49-2.323.47-3-.5 1.354-1.94 3-2 3-2z"/><path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/><circle cx="22.5" cy="8" r="2.5"/><path d="M17.5 26h10M15 30h15m-7.5-14.5v5M20 18h5" fill="none" stroke="#cbd5e1" stroke-width="1.3"/></g>`),
      Q: svg(`<g fill="#fff" stroke="#111827" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="6" cy="12" r="2.5"/><circle cx="14" cy="9" r="2.5"/><circle cx="22.5" cy="8" r="2.5"/><circle cx="31" cy="9" r="2.5"/><circle cx="39" cy="12" r="2.5"/><path d="M9 26c8.5-1.5 21-1.5 27 0l2-12-7 11V11l-5.5 13.5-3-15-3 15-5.5-14V25L7 14l2 12z"/><path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/></g>`),
      q: svg(`<g fill="#1e293b" stroke="#020617" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="6" cy="12" r="2.5"/><circle cx="14" cy="9" r="2.5"/><circle cx="22.5" cy="8" r="2.5"/><circle cx="31" cy="9" r="2.5"/><circle cx="39" cy="12" r="2.5"/><path d="M9 26c8.5-1.5 21-1.5 27 0l2.5-12.5L31 25l-.3-14.1-5.2 13.6-3-14.5-3 14.5-5.2-13.6L14 25 6.5 13.5 9 26z"/><path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/><path d="M11 30h23M11.5 34.5h22" fill="none" stroke="#cbd5e1" stroke-width="1"/></g>`),
      K: svg(`<g fill="#fff" stroke="#111827" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22.5 11.63V6M20 8h5" fill="none"/><path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5"/><path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z"/><path d="M11.5 30c5.5-3 15.5-3 21 0M11.5 33.5c5.5-3 15.5-3 21 0M11.5 37c5.5-3 15.5-3 21 0" fill="none"/></g>`),
      k: svg(`<g fill="#1e293b" stroke="#020617" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><path d="M22.5 11.63V6M20 8h5" fill="none"/><path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5"/><path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z"/><path d="M11.5 30c5.5-3 15.5-3 21 0M11.5 33.5c5.5-3 15.5-3 21 0M11.5 37c5.5-3 15.5-3 21 0" fill="none" stroke="#cbd5e1" stroke-width="1.1"/></g>`)
    };
  })();

  let worker = null;
  function spawnWorker() {
    const w = new Worker("./engine-worker.js?v=4.17.0");
    w.onmessage = handleWorkerMessage;
    return w;
  }

  let soundEnabled = localStorage.getItem("aegis_sound") !== "0";
  let audioCtx = null;
  function playSound(kind) {
    if (!soundEnabled) return;
    try {
      if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      const now = audioCtx.currentTime;
      if (kind === "capture") {
        osc.type = "triangle";
        osc.frequency.setValueAtTime(190, now);
        osc.frequency.exponentialRampToValueAtTime(75, now + 0.08);
        gain.gain.setValueAtTime(0.18, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.09);
      } else if (kind === "check") {
        osc.type = "sine";
        osc.frequency.setValueAtTime(520, now);
        osc.frequency.exponentialRampToValueAtTime(320, now + 0.12);
        gain.gain.setValueAtTime(0.14, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.13);
      } else {
        osc.type = "sine";
        osc.frequency.setValueAtTime(240, now);
        osc.frequency.exponentialRampToValueAtTime(110, now + 0.06);
        gain.gain.setValueAtTime(0.12, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.07);
      }
      osc.start(now);
      osc.stop(now + 0.14);
    } catch (_) {}
  }

  function moveToSAN(s, m, allLegal) {
    if (m.castle === "K" || m.castle === "k") return "O-O";
    if (m.castle === "Q" || m.castle === "q") return "O-O-O";
    const p = s.board[m.from];
    const pt = p.toLowerCase();
    let san = "";
    if (pt === "p") {
      if (m.cap) san += "abcdefgh"[m.from & 7] + "x";
      san += sqName(m.to);
      if (m.promo) san += "=" + m.promo.toUpperCase();
    } else {
      san += pt.toUpperCase();
      const amb = allLegal.filter(o => o.from !== m.from && o.to === m.to && s.board[o.from] === p);
      if (amb.length) {
        const sameFile = amb.some(o => (o.from & 7) === (m.from & 7));
        const sameRank = amb.some(o => (o.from >> 3) === (m.from >> 3));
        if (!sameFile) san += "abcdefgh"[m.from & 7];
        else if (!sameRank) san += 8 - (m.from >> 3);
        else san += sqName(m.from);
      }
      if (m.cap) san += "x";
      san += sqName(m.to);
    }
    const ns = applyMove(s, m);
    const inChk = isAttacked(ns.board, kingSq(ns.board, ns.turn), s.turn);
    if (inChk) san += generateMoves(ns).length === 0 ? "#" : "+";
    return san;
  }

  function pvToSAN(baseState, pvMoves) {
    let cur = cloneState(baseState);
    const out = [];
    for (const m of pvMoves) {
      const legal = generateMoves(cur);
      const match = legal.find(x => x.from === m.from && x.to === m.to && (x.promo || "") === (m.promo || ""));
      if (!match) break;
      out.push(moveToSAN(cur, match, legal));
      cur = applyMove(cur, match);
    }
    return out.join(" ");
  }

  // ---- Timeline / Position State ----
  // timeline[i] = { state, lastMove, san, evalCp }
  let timeline = [{ state: parseFEN(START_FEN), lastMove: null, san: null, evalCp: 20 }];
  let viewPly = 0;

  let activeTab = "play";
  let showEvalInPlay = false;
  let analysisRule50 = true;
  let analysisMultiPv = parseInt(localStorage.getItem("aegis_multipv") || "3", 10) || 3;
  let premoveEnabled = localStorage.getItem("aegis_premove") !== "0";
  let playMode = "w";
  let flipped = false;
  let selected = -1;
  let legalForSel = [];
  let premove = null;           // { from, to, promo }
  let premoveSel = -1;
  let premoveTargets = [];
  let arrowMove = null;
  let pvLinesState = new Map(); // rank (1..3) -> { scoreW, pv, san }
  let userArrows = [];          // [{ from, to, color }]
  let userMarks = new Map();    // sq -> 'green' | 'red' | 'amber'
  let searchId = 0;
  let pendingPurpose = null;
  let latestBestMove = null;
  let gameOver = false;
  let timeoutWinner = null;
  let resignedWinner = null;
  let drawClaimedReason = null;
  let dismissedDrawPly = -1;

  // ---- Clocks & Replay State ----
  let clockBaseSec = 0;
  let clockIncSec = 0;
  let whiteMs = 0;
  let blackMs = 0;
  let clockLastTick = 0;
  let clockTimer = null;
  let clockPaused = false;
  let autoPlayTimer = null;
  let reviewActive = false;
  let reviewPly = 0;
  const REVIEW_MOVETIME_MS = 180;

  const curEntry = () => timeline[viewPly];
  const curState = () => curEntry().state;
  const isAtLatest = () => viewPly === timeline.length - 1;

  // DOM refs
  const themeSelect = document.getElementById("themeSelect");
  const tabPlay = document.getElementById("tabPlay");
  const tabAnalysis = document.getElementById("tabAnalysis");
  const playEvalToggleRow = document.getElementById("playEvalToggleRow");
  const showEvalToggle = document.getElementById("showEvalToggle");
  const premoveToggle = document.getElementById("premoveToggle");
  const rule50Toggle = document.getElementById("rule50Toggle");
  const multiPvSelect = document.getElementById("multiPvSelect");
  const reviewGameBtn = document.getElementById("reviewGameBtn");
  const prevMistakeBtn = document.getElementById("prevMistakeBtn");
  const nextMistakeBtn = document.getElementById("nextMistakeBtn");
  const reviewProgressWrap = document.getElementById("reviewProgressWrap");
  const reviewProgressText = document.getElementById("reviewProgressText");
  const reviewProgressPct = document.getElementById("reviewProgressPct");
  const reviewProgressFill = document.getElementById("reviewProgressFill");
  const playControls = document.getElementById("playControls");
  const analysisControls = document.getElementById("analysisControls");
  const telemetryBox = document.getElementById("telemetryBox");
  const evalBar = document.getElementById("evalBar");
  const evalFill = document.getElementById("evalFill");
  const evalText = document.getElementById("evalText");
  const evalGraphSvg = document.getElementById("evalGraphSvg");
  const hintBtn = document.getElementById("hintBtn");
  const openingNameEl = document.getElementById("openingName");
  const topClock = document.getElementById("topClock");
  const botClock = document.getElementById("botClock");

  const boardEl = document.getElementById("board");
  const boardStage = document.getElementById("boardStage");
  const arrowLayer = document.getElementById("arrowLayer");
  const userArrowLayer = document.getElementById("userArrowLayer");
  const engineBadge = document.getElementById("engineBadge");
  const statusBanner = document.getElementById("statusBanner");
  const statusText = document.getElementById("statusText");
  const thinkingPill = document.getElementById("thinkingPill");
  const moveNowBtn = document.getElementById("moveNowBtn");
  const pauseClockBtn = document.getElementById("pauseClockBtn");
  const autoPlayBtn = document.getElementById("autoPlayBtn");
  const downloadPgnBtn = document.getElementById("downloadPgnBtn");
  const shortcutsBtn = document.getElementById("shortcutsBtn");
  const shortcutsModal = document.getElementById("shortcutsModal");
  const closeShortcutsBtn = document.getElementById("closeShortcutsBtn");
  const customClockRow = document.getElementById("customClockRow");
  const customClockOption = document.getElementById("customClockOption");
  const customMinInput = document.getElementById("customMinInput");
  const customIncInput = document.getElementById("customIncInput");
  const applyCustomClockBtn = document.getElementById("applyCustomClockBtn");
  const accWhiteEl = document.getElementById("accWhite");
  const accBlackEl = document.getElementById("accBlack");
  const accWhiteCountsEl = document.getElementById("accWhiteCounts");
  const accBlackCountsEl = document.getElementById("accBlackCounts");
  const drawPromptBar = document.getElementById("drawPromptBar");
  const drawPromptText = document.getElementById("drawPromptText");
  const claimDrawBtn = document.getElementById("claimDrawBtn");
  const dismissDrawBtn = document.getElementById("dismissDrawBtn");
  const resignBtn = document.getElementById("resignBtn");
  const presetSelect = document.getElementById("presetSelect");
  const copyFenBtn = document.getElementById("copyFenBtn");
  const mDepth = document.getElementById("mDepth");
  const mScore = document.getElementById("mScore");
  const mNps = document.getElementById("mNps");
  const mTime = document.getElementById("mTime");
  const pvLinesEl = document.getElementById("pvLines");
  const movesBox = document.getElementById("movesBox");
  const fenInput = document.getElementById("fenInput");
  const modeSelect = document.getElementById("modeSelect");
  const timeSelect = document.getElementById("timeSelect");
  const clockSelect = document.getElementById("clockSelect");
  const bookToggleSelect = document.getElementById("bookToggleSelect");
  const soundBtn = document.getElementById("soundBtn");
  const promoModal = document.getElementById("promoModal");
  const promoChoices = document.getElementById("promoChoices");
  const pgnModal = document.getElementById("pgnModal");
  const pgnInput = document.getElementById("pgnInput");

  // Restore saved theme, sound & custom time control
  const savedTheme = localStorage.getItem("aegis_theme") || "walnut";
  document.documentElement.setAttribute("data-theme", savedTheme);
  themeSelect.value = savedTheme;
  soundBtn.textContent = `Sound: ${soundEnabled ? "On" : "Off"}`;
  premoveToggle.checked = premoveEnabled;
  if (multiPvSelect) {
    analysisMultiPv = Math.max(1, Math.min(3, analysisMultiPv));
    multiPvSelect.value = String(analysisMultiPv);
  }
  const savedCustomMin = localStorage.getItem("aegis_custom_min");
  const savedCustomInc = localStorage.getItem("aegis_custom_inc");
  if (savedCustomMin) customMinInput.value = savedCustomMin;
  if (savedCustomInc) customIncInput.value = savedCustomInc;
  const savedTc = localStorage.getItem("aegis_tc");
  if (savedTc && Array.from(clockSelect.options).some(o => o.value === savedTc)) {
    clockSelect.value = savedTc;
  }
  customClockRow.classList.toggle("hidden", clockSelect.value !== "custom");

  function evalVisible() {
    return activeTab === "analysis" || showEvalInPlay;
  }

  function formatClock(ms) {
    const clamped = Math.max(0, ms);
    if (clamped < 10000) {
      const secs = Math.floor(clamped / 1000);
      const tenths = Math.floor((clamped % 1000) / 100);
      return `0:0${secs}.${tenths}`;
    }
    const totalSec = Math.ceil(clamped / 1000);
    const m = Math.floor(totalSec / 60);
    const s = totalSec % 60;
    return `${m}:${s < 10 ? "0" : ""}${s}`;
  }

  function renderClocks() {
    const show = activeTab === "play" && clockBaseSec > 0;
    topClock.classList.toggle("hidden", !show);
    botClock.classList.toggle("hidden", !show);
    pauseClockBtn.classList.toggle("hidden", !show || gameOver || timeline.length <= 1);
    pauseClockBtn.textContent = clockPaused ? "Resume" : "Pause";
    if (!show) return;

    const topIsBlack = !flipped;
    const topMs = topIsBlack ? blackMs : whiteMs;
    const botMs = topIsBlack ? whiteMs : blackMs;
    const turn = curState().turn;
    const topActive = !gameOver && !clockPaused && turn === (topIsBlack ? "b" : "w");
    const botActive = !gameOver && !clockPaused && turn === (topIsBlack ? "w" : "b");

    topClock.textContent = formatClock(topMs);
    botClock.textContent = formatClock(botMs);
    topClock.classList.toggle("active", topActive);
    botClock.classList.toggle("active", botActive);
    topClock.classList.toggle("paused", clockPaused && !gameOver);
    botClock.classList.toggle("paused", clockPaused && !gameOver);
    topClock.classList.toggle("low", topMs <= 15000);
    botClock.classList.toggle("low", botMs <= 15000);
  }

  function stopAutoPlay() {
    if (autoPlayTimer) {
      clearInterval(autoPlayTimer);
      autoPlayTimer = null;
    }
    if (autoPlayBtn) autoPlayBtn.innerHTML = "&#9654;";
  }

  function toggleAutoPlay() {
    if (activeTab !== "analysis" || timeline.length <= 1) return;
    if (autoPlayTimer) {
      stopAutoPlay();
      return;
    }
    if (viewPly >= timeline.length - 1) jumpToPly(0);
    autoPlayBtn.innerHTML = "&#9208;";
    autoPlayTimer = setInterval(() => {
      if (activeTab !== "analysis" || viewPly >= timeline.length - 1) {
        stopAutoPlay();
        return;
      }
      jumpToPly(viewPly + 1);
    }, 850);
  }

  function togglePauseClock() {
    if (activeTab !== "play" || clockBaseSec <= 0 || gameOver || timeline.length <= 1) return;
    clockPaused = !clockPaused;
    if (clockPaused) {
      stopClock();
    } else {
      startClockIfNeeded();
    }
    renderClocks();
  }

  function getMoveQuality(ply) {
    if (ply < 1 || !timeline[ply] || !timeline[ply - 1]) return null;
    const prevCp = timeline[ply - 1].evalCp;
    const curCp = timeline[ply].evalCp;
    if (prevCp == null || curCp == null) return null;
    if (Math.abs(prevCp) > 15000 || Math.abs(curCp) > 15000) return null;
    const isWhiteMove = (ply % 2) === 1;
    const drop = isWhiteMove ? (prevCp - curCp) : (curCp - prevCp);
    if (drop >= 250) return "blunder";
    if (drop >= 120) return "mistake";
    if (drop >= 60)  return "inacc";
    const prevBest = timeline[ply - 1].bestMove;
    const played = timeline[ply].lastMove;
    if (prevBest && played && prevBest.from === played.from && prevBest.to === played.to && (prevBest.promo || "") === (played.promo || "")) {
      return "best";
    }
    return null;
  }

  function renderAccuracy() {
    if (!evalVisible()) return;
    const stats = {
      w: { cplSum: 0, count: 0, inacc: 0, mist: 0, blund: 0 },
      b: { cplSum: 0, count: 0, inacc: 0, mist: 0, blund: 0 }
    };
    for (let ply = 1; ply < timeline.length; ply++) {
      const prevCp = timeline[ply - 1]?.evalCp;
      const curCp = timeline[ply]?.evalCp;
      if (prevCp == null || curCp == null) continue;
      if (Math.abs(prevCp) > 15000 || Math.abs(curCp) > 15000) continue;
      const side = (ply % 2) === 1 ? "w" : "b";
      const drop = Math.max(0, side === "w" ? (prevCp - curCp) : (curCp - prevCp));
      const s = stats[side];
      s.cplSum += Math.min(drop, 500);
      s.count++;
      if (drop >= 250) s.blund++;
      else if (drop >= 120) s.mist++;
      else if (drop >= 60) s.inacc++;
    }
    const fmt = (s) => {
      if (s.count === 0) return { acc: "—", cnt: "" };
      const avg = s.cplSum / s.count;
      const acc = Math.max(0, Math.min(100, 103.1668 * Math.exp(-0.04354 * avg) - 3.1669));
      const parts = [];
      if (s.blund) parts.push(`${s.blund}??`);
      if (s.mist) parts.push(`${s.mist}?`);
      if (s.inacc) parts.push(`${s.inacc}?!`);
      return { acc: `${acc.toFixed(1)}%`, cnt: parts.length ? ` (${parts.join(" ")})` : "" };
    };
    const w = fmt(stats.w);
    const b = fmt(stats.b);
    accWhiteEl.textContent = w.acc;
    accWhiteCountsEl.textContent = w.cnt;
    accBlackEl.textContent = b.acc;
    accBlackCountsEl.textContent = b.cnt;
  }

  function stopClock() {
    if (clockTimer) {
      clearInterval(clockTimer);
      clockTimer = null;
    }
  }

  function startClockIfNeeded() {
    stopClock();
    if (activeTab !== "play" || clockBaseSec <= 0 || gameOver || clockPaused || timeline.length <= 1) return;
    clockLastTick = performance.now();
    clockTimer = setInterval(() => {
      if (activeTab !== "play" || gameOver || clockBaseSec <= 0) { stopClock(); return; }
      const now = performance.now();
      const dt = now - clockLastTick;
      clockLastTick = now;
      if (curState().turn === "w") {
        whiteMs = Math.max(0, whiteMs - dt);
        if (whiteMs === 0) {
          timeoutWinner = "Black";
          cancelSearch();
          stopClock();
          render();
          return;
        }
      } else {
        blackMs = Math.max(0, blackMs - dt);
        if (blackMs === 0) {
          timeoutWinner = "White";
          cancelSearch();
          stopClock();
          render();
          return;
        }
      }
      renderClocks();
    }, 100);
  }

  function syncVisibility() {
    const show = evalVisible();
    evalBar.classList.toggle("hidden", !show);
    telemetryBox.classList.toggle("hidden", !show);
    hintBtn.classList.toggle("hidden", activeTab === "analysis" || !showEvalInPlay);
    resignBtn.classList.toggle("hidden", activeTab === "analysis");
    playEvalToggleRow.classList.toggle("hidden", activeTab === "analysis");
    playControls.classList.toggle("hidden", activeTab === "analysis");
    analysisControls.classList.toggle("hidden", activeTab !== "analysis");
    tabPlay.classList.toggle("active", activeTab === "play");
    tabAnalysis.classList.toggle("active", activeTab === "analysis");
    tabPlay.setAttribute("aria-selected", activeTab === "play");
    tabAnalysis.setAttribute("aria-selected", activeTab === "analysis");
    if (!show) {
      arrowMove = null;
      renderArrow();
    } else {
      renderEvalGraph();
    }
    renderClocks();
  }

  function countRepetitions(plyIdx) {
    const targetKey = posKey(timeline[plyIdx].state);
    let cnt = 0;
    for (let i = 0; i <= plyIdx; i++) {
      if (posKey(timeline[i].state) === targetKey) cnt++;
    }
    return cnt;
  }

  function getClaimableDrawReason() {
    if (countRepetitions(viewPly) >= 3) return "Threefold Repetition";
    if (curState().halfmove >= 100) return "50-Move Rule";
    return null;
  }

  function getGameStatus() {
    if (resignedWinner) {
      const loser = resignedWinner === "White" ? "Black" : "White";
      return { over: true, text: `${loser} resigned — ${resignedWinner} wins` };
    }
    if (drawClaimedReason) {
      return { over: true, text: `Draw claimed (${drawClaimedReason})` };
    }
    if (timeoutWinner) {
      return { over: true, text: `Time out — ${timeoutWinner} wins` };
    }
    const s = curState();
    const legal = generateMoves(s);
    const inChk = isAttacked(s.board, kingSq(s.board, s.turn), s.turn === "w" ? "b" : "w");
    if (legal.length === 0) {
      return inChk
        ? { over: true, text: `Checkmate — ${s.turn === "w" ? "Black" : "White"} wins` }
        : { over: true, text: "Draw by Stalemate" };
    }
    if (countRepetitions(viewPly) >= 5) return { over: true, text: "Draw by Fivefold Repetition" };
    if (s.halfmove >= 150) return { over: true, text: "Draw by 75-Move Rule" };
    if (isInsufficientMaterial(s)) return { over: true, text: "Draw by Insufficient Material" };
    return {
      over: false,
      text: `${activeTab === "analysis" ? "Analysis · " : ""}${s.turn === "w" ? "White" : "Black"} to move${inChk ? " (Check)" : ""}`
    };
  }

  function updateEvalUI(cpWhite) {
    const clamped = Math.max(-800, Math.min(800, cpWhite));
    const pct = 50 + (clamped / 800) * 46;
    evalFill.style.height = `${pct}%`;
    if (Math.abs(cpWhite) > 25000) {
      const m = Math.max(1, Math.ceil((30000 - Math.abs(cpWhite)) / 2));
      const str = (cpWhite > 0 ? "+M" : "-M") + m;
      evalText.textContent = str;
      mScore.textContent = str;
    } else if (Math.abs(cpWhite) >= 18000) {
      const str = cpWhite > 0 ? "+TB" : "-TB";
      evalText.textContent = str;
      mScore.textContent = str;
    } else {
      evalText.textContent = (cpWhite >= 0 ? "+" : "") + (cpWhite / 100).toFixed(1);
      mScore.textContent = (cpWhite >= 0 ? "+" : "") + (cpWhite / 100).toFixed(2);
    }
  }

  function renderEvalGraph() {
    if (!evalVisible()) return;
    const W = 320, H = 54, MID = H / 2;
    const n = timeline.length;
    if (n <= 1) {
      evalGraphSvg.innerHTML = `<line x1="0" y1="${MID}" x2="${W}" y2="${MID}" stroke="#334155" stroke-dasharray="3,3" stroke-width="1"/>`;
      return;
    }

    const pts = [];
    for (let i = 0; i < n; i++) {
      const x = (i / (n - 1)) * W;
      const cp = timeline[i].evalCp != null ? timeline[i].evalCp : 0;
      const norm = Math.max(-600, Math.min(600, cp)) / 600;
      const y = MID - norm * (MID - 4);
      pts.push([x, y]);
    }

    const linePath = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
    const areaPath = `${linePath} L${W},${MID} L0,${MID} Z`;
    const curPt = pts[viewPly] || pts[pts.length - 1];
    let markers = "";
    for (let i = 1; i < n; i++) {
      const q = getMoveQuality(i);
      if (q === "blunder" || q === "mistake" || q === "inacc") {
        const col = q === "blunder" ? "#f87171" : (q === "mistake" ? "#fb923c" : "#facc15");
        const rad = q === "blunder" ? 2.8 : 2.2;
        markers += `<circle cx="${pts[i][0].toFixed(1)}" cy="${pts[i][1].toFixed(1)}" r="${rad}" fill="${col}" stroke="#0f172a" stroke-width="0.7"/>`;
      }
    }

    evalGraphSvg.innerHTML = `
      <line x1="0" y1="${MID}" x2="${W}" y2="${MID}" stroke="#334155" stroke-dasharray="3,3" stroke-width="1"/>
      <path d="${areaPath}" fill="rgba(56,189,248,0.18)"/>
      <path d="${linePath}" fill="none" stroke="#38bdf8" stroke-width="1.8" stroke-linejoin="round"/>
      ${markers}
      <line x1="${curPt[0].toFixed(1)}" y1="0" x2="${curPt[0].toFixed(1)}" y2="${H}" stroke="rgba(250,204,21,0.55)" stroke-width="1.2"/>
      <circle cx="${curPt[0].toFixed(1)}" cy="${curPt[1].toFixed(1)}" r="3.4" fill="#facc15" stroke="#0f172a" stroke-width="1"/>
    `;
  }

  function renderCaptured() {
    const s = curState();
    const startCounts = { P:8, N:2, B:2, R:2, Q:1, p:8, n:2, b:2, r:2, q:1 };
    const cur = { P:0, N:0, B:0, R:0, Q:0, p:0, n:0, b:0, r:0, q:0 };
    const matVal = { p:1, n:3, b:3, r:5, q:9 };
    let wMat = 0, bMat = 0;
    for (const p of s.board) {
      if (!p || p === "K" || p === "k") continue;
      cur[p]++;
      if (isWhite(p)) wMat += matVal[p.toLowerCase()];
      else bMat += matVal[p.toLowerCase()];
    }
    const buildHTML = (pieces, diff) => {
      let html = "";
      for (const ch of pieces) {
        const missing = Math.max(0, startCounts[ch] - cur[ch]);
        for (let i = 0; i < missing; i++) html += `<img src="${PIECE_SVGS[ch]}" alt="${ch}">`;
      }
      if (diff > 0) html += `<span class="mat-diff">+${diff}</span>`;
      return html;
    };
    const whiteCapHTML = buildHTML(["q","r","b","n","p"], wMat - bMat);
    const blackCapHTML = buildHTML(["Q","R","B","N","P"], bMat - wMat);
    document.getElementById("botCaptured").innerHTML = flipped ? blackCapHTML : whiteCapHTML;
    document.getElementById("topCaptured").innerHTML = flipped ? whiteCapHTML : blackCapHTML;

    const topIsBlack = !flipped;
    if (activeTab === "analysis") {
      document.getElementById("topName").textContent = topIsBlack ? "Black" : "White";
      document.getElementById("botName").textContent = topIsBlack ? "White" : "Black";
    } else {
      document.getElementById("topName").textContent = playMode === "ai"
        ? `AegisChess (${topIsBlack ? "Black" : "White"})`
        : ((topIsBlack && playMode === "w") || (!topIsBlack && playMode === "b")
            ? `AegisChess (${topIsBlack ? "Black" : "White"})`
            : `You (${topIsBlack ? "Black" : "White"})`);
      document.getElementById("botName").textContent = playMode === "ai"
        ? `AegisChess (${topIsBlack ? "White" : "Black"})`
        : ((topIsBlack && playMode === "w") || (!topIsBlack && playMode === "b")
            ? `You (${topIsBlack ? "White" : "Black"})`
            : `AegisChess (${topIsBlack ? "White" : "Black"})`);
    }

    document.getElementById("topDot").classList.toggle("active", !gameOver && s.turn === (topIsBlack ? "b" : "w"));
    document.getElementById("botDot").classList.toggle("active", !gameOver && s.turn === (topIsBlack ? "w" : "b"));
  }

  function toBoardXY(sq) {
    const idx = flipped ? 63 - sq : sq;
    return [(idx & 7) * 100 + 50, (idx >> 3) * 100 + 50];
  }

  function formatScoreShort(cpWhite) {
    if (Math.abs(cpWhite) > 25000) {
      const m = Math.max(1, Math.ceil((30000 - Math.abs(cpWhite)) / 2));
      return (cpWhite > 0 ? "+M" : "-M") + m;
    }
    if (Math.abs(cpWhite) >= 18000) return cpWhite > 0 ? "+TB" : "-TB";
    return (cpWhite >= 0 ? "+" : "") + (cpWhite / 100).toFixed(2);
  }

  function renderPvLines() {
    if (!pvLinesEl) return;
    if (!pvLinesState.size) {
      pvLinesEl.innerHTML = '<div class="pv-line">PV: —</div>';
      return;
    }
    const ranks = Array.from(pvLinesState.keys()).sort((a, b) => a - b);
    let html = "";
    for (const rank of ranks) {
      const item = pvLinesState.get(rank);
      if (!item || !item.san) continue;
      const cls = rank === 1 ? "pv-line" : "pv-line pv-secondary";
      const sc = formatScoreShort(item.scoreW);
      html += `<div class="${cls}" data-pv-rank="${rank}" title="Click to play first move of line #${rank}"><span class="pv-rank">#${rank}</span><span class="pv-score">${sc}</span><span class="pv-moves">${item.san}</span></div>`;
    }
    pvLinesEl.innerHTML = html || '<div class="pv-line">PV: —</div>';
  }

  function renderArrow() {
    arrowLayer.innerHTML = "";
    if (!evalVisible()) return;
    const arrows = [];
    if (activeTab === "analysis" && pvLinesState.size > 1) {
      const palette = [
        { id: "ah1", color: "rgba(56,189,248,0.88)", width: 14 },
        { id: "ah2", color: "rgba(52,211,153,0.58)", width: 11 },
        { id: "ah3", color: "rgba(167,139,250,0.48)", width: 9 }
      ];
      for (let r = Math.min(3, analysisMultiPv); r >= 1; r--) {
        const item = pvLinesState.get(r);
        if (item && item.pv && item.pv.length) {
          arrows.push({ move: item.pv[0], style: palette[r - 1] });
        }
      }
    } else if (arrowMove) {
      arrows.push({ move: arrowMove, style: { id: "ah1", color: "rgba(56,189,248,0.85)", width: 14 } });
    }
    if (!arrows.length) return;
    let defs = "<defs>";
    let lines = "";
    for (const a of arrows) {
      const [x1, y1] = toBoardXY(a.move.from);
      const [x2, y2] = toBoardXY(a.move.to);
      defs += `<marker id="${a.style.id}" markerWidth="4" markerHeight="4" refX="2.4" refY="2" orient="auto"><path d="M0,0 L4,2 L0,4 Z" fill="${a.style.color}"/></marker>`;
      lines += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${a.style.color}" stroke-width="${a.style.width}" stroke-linecap="round" marker-end="url(#${a.style.id})"/>`;
    }
    defs += "</defs>";
    arrowLayer.innerHTML = defs + lines;
  }

  function renderUserArrows() {
    userArrowLayer.innerHTML = "";
    if (!userArrows.length) return;
    const colors = {
      green: "rgba(34,197,94,0.82)",
      amber: "rgba(245,158,11,0.85)",
      red: "rgba(239,68,68,0.85)"
    };
    let defs = "<defs>";
    for (const [name, col] of Object.entries(colors)) {
      defs += `<marker id="uah-${name}" markerWidth="4" markerHeight="4" refX="2.4" refY="2" orient="auto"><path d="M0,0 L4,2 L0,4 Z" fill="${col}"/></marker>`;
    }
    defs += "</defs>";
    let lines = "";
    for (const a of userArrows) {
      const [x1, y1] = toBoardXY(a.from);
      const [x2, y2] = toBoardXY(a.to);
      const col = colors[a.color] || colors.green;
      lines += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${col}" stroke-width="14" stroke-linecap="round" marker-end="url(#uah-${a.color})"/>`;
    }
    userArrowLayer.innerHTML = defs + lines;
  }

  function render() {
    const s = curState();
    const lm = curEntry().lastMove;
    const st = getGameStatus();
    gameOver = st.over;
    if (gameOver) stopClock();
    statusText.textContent = st.text;
    evalBar.classList.toggle("flipped", flipped);
    fenInput.value = toFEN(s);
    openingNameEl.textContent = detectOpening(viewPly);

    boardEl.innerHTML = "";
    const inChk = isAttacked(s.board, kingSq(s.board, s.turn), s.turn === "w" ? "b" : "w");
    const kSq = kingSq(s.board, s.turn);
    statusBanner.classList.toggle("status-over", gameOver);
    statusBanner.classList.toggle("status-check", !gameOver && inChk);
    resignBtn.disabled = gameOver;
    const drawReason = (!gameOver && activeTab === "play" && dismissedDrawPly !== viewPly)
      ? getClaimableDrawReason()
      : null;
    if (drawReason) {
      drawPromptText.textContent = `${drawReason} detected`;
      drawPromptBar.classList.remove("hidden");
    } else {
      drawPromptBar.classList.add("hidden");
    }

    for (let idx = 0; idx < 64; idx++) {
      const sq = flipped ? 63 - idx : idx;
      const r = sq >> 3, c = sq & 7;
      const div = document.createElement("div");
      div.className = "sq " + ((r + c) % 2 === 0 ? "light" : "dark");
      div.dataset.sq = sq;
      if (lm && (sq === lm.from || sq === lm.to)) div.classList.add("last");
      if (sq === selected) div.classList.add("selected");
      if (premove && (sq === premove.from || sq === premove.to)) div.classList.add("premove");
      if (sq === premoveSel) div.classList.add("premove-sel");
      if (userMarks.has(sq)) div.classList.add("mark-" + userMarks.get(sq));
      if (inChk && sq === kSq) div.classList.add("in-check");

      if (c === (flipped ? 7 : 0)) {
        const sp = document.createElement("span");
        sp.className = "coord rank";
        sp.textContent = 8 - r;
        div.appendChild(sp);
      }
      if (r === (flipped ? 0 : 7)) {
        const sp = document.createElement("span");
        sp.className = "coord file";
        sp.textContent = "abcdefgh"[c];
        div.appendChild(sp);
      }

      const p = s.board[sq];
      if (p) {
        const img = document.createElement("img");
        img.className = "piece";
        img.src = PIECE_SVGS[p];
        img.alt = p;
        img.draggable = false;
        div.appendChild(img);
      }

      const target = legalForSel.find(m => m.to === sq);
      if (target) {
        const ind = document.createElement("div");
        ind.className = target.cap ? "hint-ring" : "hint-dot";
        div.appendChild(ind);
      } else if (premoveTargets.includes(sq)) {
        const ind = document.createElement("div");
        ind.className = "premove-dot";
        div.appendChild(ind);
      }

      boardEl.appendChild(div);
    }

    const qualityBadge = (ply) => {
      if (!evalVisible()) return "";
      const q = getMoveQuality(ply);
      if (q === "blunder") return '<span class="q-blunder" title="Blunder">??</span>';
      if (q === "mistake") return '<span class="q-mistake" title="Mistake">?</span>';
      if (q === "inacc")   return '<span class="q-inacc" title="Inaccuracy">?!</span>';
      if (q === "best")    return '<span class="q-best" title="Best Move">★</span>';
      return "";
    };
    let mHtml = "";
    for (let i = 1; i < timeline.length; i += 2) {
      const num = ((i - 1) >> 1) + 1;
      const wCls = i === viewPly ? "move-ply active" : "move-ply";
      const bCls = (i + 1) === viewPly ? "move-ply active" : "move-ply";
      const bSpan = timeline[i + 1]
        ? `<span class="${bCls}" data-ply="${i + 1}">${timeline[i + 1].san}${qualityBadge(i + 1)}</span>`
        : "<span></span>";
      mHtml += `<div class="move-row"><span class="move-num">${num}.</span><span class="${wCls}" data-ply="${i}">${timeline[i].san}${qualityBadge(i)}</span>${bSpan}</div>`;
    }
    movesBox.innerHTML = mHtml;
    const activeEl = movesBox.querySelector(".move-ply.active");
    if (activeEl) activeEl.scrollIntoView({ block: "nearest" });

    renderCaptured();
    renderClocks();
    renderArrow();
    renderUserArrows();
    renderEvalGraph();
    renderAccuracy();
  }

  function clearPremove() {
    premove = null;
    premoveSel = -1;
    premoveTargets = [];
  }

  function canHumanMove() {
    if (gameOver || clockPaused) return false;
    if (activeTab === "analysis") return true;
    if (!isAtLatest() || playMode === "ai" || pendingPurpose === "play") return false;
    return curState().turn === playMode;
  }

  function canPremove() {
    return premoveEnabled && !gameOver && activeTab === "play" && isAtLatest() && playMode !== "ai" && curState().turn !== playMode;
  }

  // Chess.com-style pseudo-legal premove targets (ignores blockers so recaptures/pins can be premoved)
  function getPremoveTargets(s, fromSq, myColor) {
    const p = s.board[fromSq];
    if (!p || colorOf(p) !== myColor) return [];
    const r = fromSq >> 3, c = fromSq & 7, pt = p.toLowerCase();
    const out = [];
    const push = (nr, nc) => { if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) out.push(nr * 8 + nc); };
    if (pt === "p") {
      const dir = myColor === "w" ? -1 : 1;
      const startRank = myColor === "w" ? 6 : 1;
      push(r + dir, c);
      if (r === startRank) push(r + 2 * dir, c);
      push(r + dir, c - 1);
      push(r + dir, c + 1);
    } else if (pt === "n") {
      for (const [dr, dc] of [[-2,-1],[-2,1],[-1,-2],[-1,2],[1,-2],[1,2],[2,-1],[2,1]]) push(r + dr, c + dc);
    } else if (pt === "k") {
      for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) if (dr || dc) push(r + dr, c + dc);
      if (myColor === "w" && fromSq === 60) {
        if (s.castling.K) out.push(62);
        if (s.castling.Q) out.push(58);
      } else if (myColor === "b" && fromSq === 4) {
        if (s.castling.k) out.push(6);
        if (s.castling.q) out.push(2);
      }
    } else {
      const dirs = pt === "b" ? [[-1,-1],[-1,1],[1,-1],[1,1]]
                 : pt === "r" ? [[-1,0],[1,0],[0,-1],[0,1]]
                 : [[-1,-1],[-1,1],[1,-1],[1,1],[-1,0],[1,0],[0,-1],[0,1]];
      for (const [dr, dc] of dirs) {
        let nr = r + dr, nc = c + dc;
        while (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
          out.push(nr * 8 + nc);
          nr += dr; nc += dc;
        }
      }
    }
    return out;
  }

  function queuePremove(from, to) {
    const s = curState();
    const p = s.board[from];
    if (!p || colorOf(p) !== playMode) return false;
    const targets = getPremoveTargets(s, from, playMode);
    if (!targets.includes(to)) return false;
    const promoRank = playMode === "w" ? 0 : 7;
    const promo = (p.toLowerCase() === "p" && (to >> 3) === promoRank) ? "q" : undefined;
    premove = { from, to, promo };
    premoveSel = -1;
    premoveTargets = [];
    render();
    return true;
  }

  function commitMove(m) {
    const s = curState();
    const allLegal = generateMoves(s);
    const san = moveToSAN(s, m, allLegal);
    if (viewPly < timeline.length - 1) {
      timeline.length = viewPly + 1;
    }

    // Apply Fischer increment to the side that just moved
    if (activeTab === "play" && clockBaseSec > 0 && clockIncSec > 0 && timeline.length > 1) {
      if (s.turn === "w") whiteMs += clockIncSec * 1000;
      else blackMs += clockIncSec * 1000;
    }

    const nextState = applyMove(s, m);
    const prevEval = timeline[viewPly].evalCp != null ? timeline[viewPly].evalCp : 0;
    timeline.push({ state: nextState, lastMove: m, san, evalCp: prevEval });
    viewPly = timeline.length - 1;
    selected = -1;
    legalForSel = [];
    arrowMove = null;
    userArrows = [];
    userMarks.clear();

    if (san.endsWith("+") || san.endsWith("#")) playSound("check");
    else if (m.cap) playSound("capture");
    else playSound("move");

    // Clear any in-progress premove selection once it is human's turn or non-play mode
    if (activeTab !== "play" || curState().turn === playMode) {
      premoveSel = -1;
      premoveTargets = [];
    }

    render();
    startClockIfNeeded();

    if (gameOver) {
      if (pendingPurpose !== null) cancelSearch();
      if (premove || premoveSel >= 0) {
        clearPremove();
        render();
      }
      return;
    }

    // Execute queued premove immediately if it is now human's turn
    if (premove && activeTab === "play" && curState().turn === playMode) {
      const pm = premove;
      clearPremove();
      const legalNow = generateMoves(curState());
      const match = legalNow.find(x => x.from === pm.from && x.to === pm.to && (!x.promo || x.promo === (pm.promo || "q")));
      if (match) {
        commitMove(match);
        return;
      }
      render();
    }

    if (activeTab === "analysis") {
      startEngineSearch("analyze");
    } else if (playMode === "ai" || curState().turn !== playMode) {
      startEngineSearch("play");
    }
  }

  function openPromoPicker(matches) {
    promoChoices.innerHTML = "";
    const isW = curState().turn === "w";
    for (const pr of ["q", "r", "b", "n"]) {
      const m = matches.find(x => x.promo === pr);
      if (!m) continue;
      const btn = document.createElement("button");
      btn.className = "promo-btn";
      const ch = isW ? pr.toUpperCase() : pr;
      btn.innerHTML = `<img src="${PIECE_SVGS[ch]}" alt="${ch}">`;
      btn.onclick = () => {
        promoModal.classList.remove("open");
        commitMove(m);
      };
      promoChoices.appendChild(btn);
    }
    promoModal.classList.add("open");
  }

  function tryMoveTo(sq) {
    const matches = legalForSel.filter(m => m.to === sq);
    if (!matches.length) return false;
    if (matches.length > 1 && matches[0].promo) {
      openPromoPicker(matches);
      return true;
    }
    commitMove(matches[0]);
    return true;
  }

  // ---- Drag-and-Drop, Click-to-Move & Right-Click Annotations ----
  let dragFrom = -1, dragGhost = null, didDrag = false, downX = 0, downY = 0;
  let dragWasPremoveSel = false;
  let rightDownSq = -1;

  function cleanupDrag() {
    dragFrom = -1;
    didDrag = false;
    dragWasPremoveSel = false;
    rightDownSq = -1;
    if (dragGhost) { dragGhost.remove(); dragGhost = null; }
  }

  function sqFromPoint(clientX, clientY) {
    const rect = boardStage.getBoundingClientRect();
    const x = clientX - rect.left, y = clientY - rect.top;
    if (x < 0 || y < 0 || x >= rect.width || y >= rect.height) return -1;
    const c = Math.floor((x / rect.width) * 8);
    const r = Math.floor((y / rect.height) * 8);
    const idx = r * 8 + c;
    return flipped ? 63 - idx : idx;
  }

  boardEl.addEventListener("contextmenu", (e) => e.preventDefault());

  boardEl.addEventListener("pointerdown", (e) => {
    const sq = sqFromPoint(e.clientX, e.clientY);
    if (sq < 0) return;

    if (e.button === 2) {
      if (premove || premoveSel >= 0) {
        clearPremove();
        render();
        return;
      }
      rightDownSq = sq;
      return;
    }

    if (userArrows.length || userMarks.size) {
      userArrows = [];
      userMarks.clear();
      render();
    }

    if (canPremove()) {
      if (premoveSel >= 0 && premoveTargets.includes(sq)) {
        queuePremove(premoveSel, sq);
        return;
      }
      const s = curState();
      const p = s.board[sq];
      if (p && colorOf(p) === playMode) {
        dragWasPremoveSel = (sq === premoveSel);
        premove = null;
        premoveSel = sq;
        premoveTargets = getPremoveTargets(s, sq, playMode);
        render();
        dragFrom = sq;
        didDrag = false;
        downX = e.clientX;
        downY = e.clientY;
      } else {
        clearPremove();
        render();
      }
      return;
    }

    if (!canHumanMove()) return;

    if (selected >= 0 && legalForSel.some(m => m.to === sq)) {
      tryMoveTo(sq);
      return;
    }

    const s = curState();
    const p = s.board[sq];
    if (p && colorOf(p) === s.turn) {
      selected = sq;
      legalForSel = generateMoves(s).filter(m => m.from === sq);
      render();
      dragFrom = sq;
      didDrag = false;
      dragWasPremoveSel = false;
      downX = e.clientX;
      downY = e.clientY;
    } else {
      selected = -1;
      legalForSel = [];
      render();
    }
  });

  window.addEventListener("pointermove", (e) => {
    if (dragFrom < 0) return;
    if (!didDrag && Math.hypot(e.clientX - downX, e.clientY - downY) > 6) {
      didDrag = true;
      const p = curState().board[dragFrom];
      if (p) {
        dragGhost = document.createElement("img");
        dragGhost.src = PIECE_SVGS[p];
        dragGhost.className = "drag-ghost";
        document.body.appendChild(dragGhost);
      }
    }
    if (dragGhost) {
      dragGhost.style.left = e.clientX + "px";
      dragGhost.style.top = e.clientY + "px";
    }
  });

  window.addEventListener("pointerup", (e) => {
    if (e.button === 2 && rightDownSq >= 0) {
      const from = rightDownSq;
      rightDownSq = -1;
      const to = sqFromPoint(e.clientX, e.clientY);
      if (to < 0) return;
      const color = e.shiftKey ? "amber" : ((e.altKey || e.ctrlKey) ? "red" : "green");
      if (from === to) {
        if (userMarks.get(from) === color) userMarks.delete(from);
        else userMarks.set(from, color);
        render();
      } else {
        const idx = userArrows.findIndex(a => a.from === from && a.to === to);
        if (idx >= 0) userArrows.splice(idx, 1);
        else userArrows.push({ from, to, color });
        renderUserArrows();
      }
      return;
    }

    if (dragFrom < 0) return;
    const from = dragFrom;
    const wasDrag = didDrag;
    const wasPremoveToggle = dragWasPremoveSel;
    cleanupDrag();
    const to = sqFromPoint(e.clientX, e.clientY);
    if (wasDrag) {
      if (canPremove()) {
        if (to < 0 || to === from || !queuePremove(from, to)) {
          clearPremove();
          render();
        }
      } else if (canHumanMove()) {
        if (to >= 0 && to !== from) {
          if (!tryMoveTo(to)) {
            // Handle drag started during opponent's turn when opponent replied mid-drag
            const matches = generateMoves(curState()).filter(m => m.from === from && m.to === to);
            if (matches.length > 1 && matches[0].promo) {
              openPromoPicker(matches);
            } else if (matches.length === 1) {
              commitMove(matches[0]);
            }
          }
        }
      }
    } else if (wasPremoveToggle && canPremove()) {
      clearPremove();
      render();
    }
  });

  window.addEventListener("pointercancel", cleanupDrag);
  window.addEventListener("blur", cleanupDrag);

  // ---- Web Worker Engine Bridge ----
  function cancelSearch() {
    const wasPlayBusy = pendingPurpose === "play";
    searchId++;
    pendingPurpose = null;
    latestBestMove = null;
    thinkingPill.classList.remove("show");
    moveNowBtn.classList.add("hidden");
    if (worker) {
      if (wasPlayBusy) {
        worker.terminate();
        worker = spawnWorker();
      } else {
        worker.postMessage({ type: "stop" });
      }
    }
  }

  function startEngineSearch(purpose) {
    if (pendingPurpose !== null) {
      cancelSearch();
    }
    if (!worker) worker = spawnWorker();
    searchId++;
    pendingPurpose = purpose;
    latestBestMove = null;
    thinkingPill.textContent = purpose === "analyze" ? "Analyzing ∞" : "Searching...";
    thinkingPill.classList.add("show");
    moveNowBtn.classList.add("hidden");
    const s = curState();
    const isAuto = timeSelect.value === "auto";
    const mode = purpose === "analyze" ? "analyze" : (isAuto ? "auto" : "fixed");
    const ms = isAuto ? 0 : parseInt(timeSelect.value, 10);
    const activeClockMs = (activeTab === "play" && clockBaseSec > 0)
      ? (s.turn === "w" ? whiteMs : blackMs)
      : 0;
    pvLinesState.clear();
    renderPvLines();
    worker.postMessage({
      id: searchId,
      fen: toFEN(s),
      mode,
      movetime: ms,
      clockMs: activeClockMs,
      incMs: clockIncSec * 1000,
      useBook: purpose === "play" && bookToggleSelect.value === "1",
      fiftyMoveRule: activeTab === "analysis" ? analysisRule50 : true,
      multiPv: activeTab === "analysis" ? analysisMultiPv : 1
    });
  }

  function handleWorkerMessage(e) {
    const msg = e.data;
    if (msg.type === "ready") {
      if (engineBadge) {
        if (msg.backend === "wasm" && msg.nnue) {
          engineBadge.textContent = `v${msg.version} WASM · NNUE v11`;
          engineBadge.title = `AegisChess v${msg.version} C++17 WebAssembly + ${msg.network}`;
          engineBadge.classList.add("badge-ready");
        } else if (msg.backend === "wasm") {
          engineBadge.textContent = `v${msg.version} WASM`;
          engineBadge.title = `AegisChess v${msg.version} C++17 WebAssembly`;
          engineBadge.classList.add("badge-ready");
        } else {
          engineBadge.textContent = "v4.17.0 Studio (JS)";
          engineBadge.title = "JavaScript fallback engine";
          engineBadge.classList.remove("badge-ready");
        }
      }
      return;
    }
    if (msg.id !== searchId) return;

    if (pendingPurpose === "review") {
      if (msg.type === "done") {
        pendingPurpose = null;
        const entry = timeline[reviewPly];
        if (entry) {
          const sign = entry.state.turn === "w" ? 1 : -1;
          if (msg.move) {
            entry.evalCp = msg.score * sign;
            entry.bestMove = msg.move;
          }
          entry.reviewed = true;
        }
        renderEvalGraph();
        renderAccuracy();
        reviewPly++;
        stepGameReview();
      }
      return;
    }

    const s = curState();
    const whiteSign = s.turn === "w" ? 1 : -1;
    if (msg.type === "info") {
      const rank = msg.multipv || 1;
      const cpW = msg.score * whiteSign;
      if (rank === 1) {
        timeline[viewPly].evalCp = cpW;
        if (msg.pv && msg.pv.length) {
          latestBestMove = msg.pv[0];
          if (pendingPurpose === "play") moveNowBtn.classList.remove("hidden");
        }
      }
      if (evalVisible()) {
        mDepth.textContent = msg.depth;
        mNps.textContent = msg.nps >= 1000000
          ? (msg.nps / 1000000).toFixed(2) + "M"
          : (msg.nps >= 1000 ? (msg.nps / 1000).toFixed(1) + "k" : msg.nps);
        mTime.textContent = msg.tb ? `TB:${msg.tb}` : `${(msg.ms / 1000).toFixed(2)}s`;
        mTime.classList.toggle("tb-pill", Boolean(msg.tb));
        if (rank === 1) {
          updateEvalUI(cpW);
          renderEvalGraph();
        }
        if (msg.pv && msg.pv.length) {
          pvLinesState.set(rank, { scoreW: cpW, pv: msg.pv, san: pvToSAN(s, msg.pv) });
          renderPvLines();
          if (pendingPurpose === "analyze") {
            if (rank === 1) arrowMove = msg.pv[0];
            renderArrow();
          }
        }
      }
    } else if (msg.type === "done") {
      thinkingPill.classList.remove("show");
      moveNowBtn.classList.add("hidden");
      const purpose = pendingPurpose;
      pendingPurpose = null;
      latestBestMove = null;
      if (!msg.move) return;
      const cpW = msg.score * whiteSign;
      timeline[viewPly].evalCp = cpW;
      if (evalVisible()) {
        if (msg.book) {
          mDepth.textContent = "Book";
          mNps.textContent = "—";
          mTime.textContent = "0.00s";
          mTime.classList.remove("tb-pill");
        } else {
          if (msg.depth) mDepth.textContent = msg.depth;
          if (msg.nodes && msg.ms > 0) {
            const npsVal = Math.round((msg.nodes * 1000) / msg.ms);
            mNps.textContent = npsVal >= 1000000
              ? (npsVal / 1000000).toFixed(2) + "M"
              : (npsVal >= 1000 ? (npsVal / 1000).toFixed(1) + "k" : npsVal);
          }
          mTime.textContent = msg.tb ? `TB:${msg.tb}` : `${(msg.ms / 1000).toFixed(2)}s`;
          mTime.classList.toggle("tb-pill", Boolean(msg.tb));
        }
        updateEvalUI(cpW);
        renderEvalGraph();
        if (msg.pv && msg.pv.length && (!pvLinesState.size || activeTab !== "analysis")) {
          pvLinesState.clear();
          pvLinesState.set(1, { scoreW: cpW, pv: msg.pv, san: pvToSAN(s, msg.pv) });
          renderPvLines();
        }
      }
      if (purpose === "hint" || purpose === "analyze") {
        if (evalVisible()) {
          arrowMove = msg.move;
          renderArrow();
        }
      } else if (purpose === "play") {
        commitMove(msg.move);
      }
    }
  }
  worker = spawnWorker();

  function stopGameReview(resumeAnalysis) {
    if (!reviewActive) return;
    reviewActive = false;
    cancelSearch();
    if (reviewGameBtn) reviewGameBtn.textContent = "Review Game";
    if (reviewProgressWrap) reviewProgressWrap.classList.add("hidden");
    render();
    if (resumeAnalysis && activeTab === "analysis" && !gameOver) {
      startEngineSearch("analyze");
    }
  }

  function stepGameReview() {
    if (!reviewActive) return;
    const total = timeline.length;
    if (reviewPly >= total) {
      reviewActive = false;
      if (reviewGameBtn) reviewGameBtn.textContent = "Review Game";
      if (reviewProgressWrap) reviewProgressWrap.classList.add("hidden");
      thinkingPill.classList.remove("show");
      render();
      let firstErr = -1;
      for (let i = 1; i < timeline.length; i++) {
        const q = getMoveQuality(i);
        if (q === "blunder" || q === "mistake" || q === "inacc") { firstErr = i; break; }
      }
      if (firstErr >= 1) {
        jumpToPly(firstErr);
        statusText.textContent = `Review complete · First error at move ${Math.ceil(firstErr / 2)}`;
      } else {
        statusText.textContent = "Review complete · No major errors found";
        if (activeTab === "analysis" && !gameOver) startEngineSearch("analyze");
      }
      return;
    }
    const pct = Math.round((reviewPly / total) * 100);
    if (reviewProgressText) reviewProgressText.textContent = `Reviewing ply ${reviewPly + 1} / ${total}...`;
    if (reviewProgressPct) reviewProgressPct.textContent = `${pct}%`;
    if (reviewProgressFill) reviewProgressFill.style.width = `${pct}%`;

    const s = timeline[reviewPly].state;
    const legal = generateMoves(s);
    if (legal.length === 0) {
      const inChk = isAttacked(s.board, kingSq(s.board, s.turn), s.turn === "w" ? "b" : "w");
      timeline[reviewPly].evalCp = inChk ? (s.turn === "w" ? -30000 : 30000) : 0;
      timeline[reviewPly].reviewed = true;
      reviewPly++;
      setTimeout(stepGameReview, 0);
      return;
    }

    if (!worker) worker = spawnWorker();
    searchId++;
    pendingPurpose = "review";
    thinkingPill.textContent = `Review ${reviewPly + 1}/${total}`;
    thinkingPill.classList.add("show");
    worker.postMessage({
      id: searchId,
      fen: toFEN(s),
      mode: "fixed",
      movetime: REVIEW_MOVETIME_MS,
      clockMs: 0,
      incMs: 0,
      useBook: false,
      fiftyMoveRule: analysisRule50,
      multiPv: 1
    });
  }

  function startGameReview() {
    if (reviewActive) {
      stopGameReview(true);
      return;
    }
    if (timeline.length <= 1) {
      statusText.textContent = "Play or import a game first to review";
      return;
    }
    if (activeTab !== "analysis") switchTab("analysis");
    stopAutoPlay();
    cancelSearch();
    reviewActive = true;
    reviewPly = 0;
    if (reviewGameBtn) reviewGameBtn.textContent = "Stop Review";
    if (reviewProgressWrap) reviewProgressWrap.classList.remove("hidden");
    stepGameReview();
  }

  function jumpToMistake(dir) {
    if (timeline.length <= 1) return;
    const n = timeline.length;
    for (let step = 1; step < n; step++) {
      let idx = viewPly + dir * step;
      if (idx < 1) idx = n - 1 - ((-idx) % (n - 1));
      if (idx >= n) idx = 1 + ((idx - 1) % (n - 1));
      const q = getMoveQuality(idx);
      if (q === "blunder" || q === "mistake" || q === "inacc") {
        jumpToPly(idx);
        return;
      }
    }
    statusText.textContent = "No inaccuracies or blunders marked (run Review Game)";
  }

  function jumpToPly(ply) {
    const clamped = Math.max(0, Math.min(timeline.length - 1, ply));
    if (clamped === viewPly && activeTab !== "analysis") return;
    if (reviewActive) stopGameReview(false);
    cancelSearch();
    clearPremove();
    viewPly = clamped;
    selected = -1;
    legalForSel = [];
    arrowMove = null;
    userArrows = [];
    userMarks.clear();
    render();
    if (evalVisible() && timeline[viewPly].evalCp != null) {
      updateEvalUI(timeline[viewPly].evalCp);
    }
    if (activeTab === "analysis" && !gameOver) {
      startEngineSearch("analyze");
    }
  }

  function switchTab(nextTab) {
    if (activeTab === nextTab) return;
    if (reviewActive) stopGameReview(false);
    cancelSearch();
    clearPremove();
    stopClock();
    stopAutoPlay();
    activeTab = nextTab;
    selected = -1;
    legalForSel = [];
    arrowMove = null;
    syncVisibility();
    if (activeTab === "play") {
      timeline.length = viewPly + 1;
      render();
      startClockIfNeeded();
      if (!gameOver && (playMode === "ai" || curState().turn !== playMode)) {
        startEngineSearch("play");
      }
    } else {
      render();
      if (!gameOver) startEngineSearch("analyze");
    }
  }

  function readCustomClock() {
    const rawMins = parseFloat(customMinInput.value);
    const rawInc = parseInt(customIncInput.value, 10);
    const mins = Number.isFinite(rawMins) ? Math.max(0.1, Math.min(180, rawMins)) : 5;
    const incVal = Number.isFinite(rawInc) ? Math.max(0, Math.min(60, rawInc)) : 0;
    return { mins, incVal };
  }

  function updateCustomOptionLabel() {
    if (!customClockOption) return;
    const { mins, incVal } = readCustomClock();
    customClockOption.textContent = clockSelect.value === "custom"
      ? `Custom (${mins}+${incVal})`
      : "Custom...";
  }

  function initClockValues() {
    let base = 0;
    let inc = 0;
    if (clockSelect.value === "custom") {
      const { mins, incVal } = readCustomClock();
      base = Math.max(1, Math.round(mins * 60));
      inc = incVal;
    } else {
      const parts = clockSelect.value.split("|").map(x => parseInt(x, 10) || 0);
      base = parts[0];
      inc = parts[1];
    }
    updateCustomOptionLabel();
    clockBaseSec = base;
    clockIncSec = inc;
    whiteMs = base * 1000;
    blackMs = base * 1000;
    clockPaused = false;
    timeoutWinner = null;
    resignedWinner = null;
    drawClaimedReason = null;
    dismissedDrawPly = -1;
  }

  function resetGame(fen = START_FEN) {
    if (reviewActive) stopGameReview(false);
    cancelSearch();
    clearPremove();
    stopClock();
    stopAutoPlay();
    const parsed = parseFEN(fen);
    if (!parsed) { statusText.textContent = "Invalid FEN string"; return; }
    initClockValues();
    timeline = [{ state: parsed, lastMove: null, san: null, evalCp: 20 }];
    viewPly = 0;
    selected = -1;
    legalForSel = [];
    arrowMove = null;
    userArrows = [];
    userMarks.clear();
    mDepth.textContent = "—";
    mNps.textContent = "—";
    mTime.textContent = "—";
    mTime.classList.remove("tb-pill");
    pvLinesState.clear();
    renderPvLines();
    updateEvalUI(0);
    if (activeTab === "play") flipped = (playMode === "b");
    render();
    if (activeTab === "analysis") {
      if (!gameOver) startEngineSearch("analyze");
    } else if (!gameOver && (playMode === "ai" || curState().turn !== playMode)) {
      startEngineSearch("play");
    }
  }

  function importPGN(raw) {
    const fenMatch = raw.match(/\[FEN\s+"([^"]+)"\]/i);
    const startState = fenMatch ? parseFEN(fenMatch[1]) : parseFEN(START_FEN);
    if (!startState) { statusText.textContent = "Invalid FEN header in PGN"; return false; }

    const cleaned = raw
      .replace(/\[[^\]]*\]/g, " ")
      .replace(/\{[^}]*\}/g, " ")
      .replace(/;[^\r\n]*/g, " ")
      .replace(/\([^)]*\)/g, " ")
      .replace(/\$\d+/g, " ")
      .replace(/\d+\.(\.\.)?/g, " ")
      .replace(/\b(1-0|0-1|1\/2-1\/2|\*)\b/g, " ")
      .trim();
    if (!cleaned) { statusText.textContent = "Empty PGN"; return false; }

    const tokens = cleaned.split(/\s+/);
    const nextTimeline = [{ state: startState, lastMove: null, san: null, evalCp: 20 }];
    let cur = nextTimeline[0].state;

    for (const tok of tokens) {
      const target = tok.replace(/[!?+#]+$/g, "").replace(/^0-0-0$/i, "O-O-O").replace(/^0-0$/i, "O-O");
      if (!target) continue;
      const legal = generateMoves(cur);
      const match = legal.find(m => moveToSAN(cur, m, legal).replace(/[+#]+$/g, "") === target);
      if (!match) {
        statusText.textContent = `Invalid PGN move: ${tok}`;
        return false;
      }
      const san = moveToSAN(cur, match, legal);
      cur = applyMove(cur, match);
      nextTimeline.push({ state: cur, lastMove: match, san, evalCp: 0 });
    }

    if (reviewActive) stopGameReview(false);
    cancelSearch();
    clearPremove();
    stopClock();
    stopAutoPlay();
    timeoutWinner = null;
    resignedWinner = null;
    drawClaimedReason = null;
    dismissedDrawPly = -1;
    timeline = nextTimeline;
    viewPly = timeline.length - 1;
    activeTab = "analysis";
    selected = -1;
    legalForSel = [];
    arrowMove = null;
    userArrows = [];
    userMarks.clear();
    pvLinesState.clear();
    renderPvLines();
    syncVisibility();
    render();
    if (!gameOver) startEngineSearch("analyze");
    return true;
  }

  // ---- Event Listeners ----
  themeSelect.addEventListener("change", () => {
    document.documentElement.setAttribute("data-theme", themeSelect.value);
    localStorage.setItem("aegis_theme", themeSelect.value);
  });

  tabPlay.addEventListener("click", () => switchTab("play"));
  tabAnalysis.addEventListener("click", () => switchTab("analysis"));

  showEvalToggle.addEventListener("change", () => {
    showEvalInPlay = showEvalToggle.checked;
    syncVisibility();
    if (showEvalInPlay && activeTab === "play" && !gameOver && pendingPurpose !== "play") {
      startEngineSearch("analyze");
    } else if (!showEvalInPlay && pendingPurpose === "analyze") {
      cancelSearch();
    }
  });

  premoveToggle.addEventListener("change", () => {
    premoveEnabled = premoveToggle.checked;
    localStorage.setItem("aegis_premove", premoveEnabled ? "1" : "0");
    if (!premoveEnabled && (premove || premoveSel >= 0)) {
      clearPremove();
      render();
    }
  });

  rule50Toggle.addEventListener("change", () => {
    analysisRule50 = rule50Toggle.checked;
    if (activeTab === "analysis" && !gameOver) {
      cancelSearch();
      startEngineSearch("analyze");
    }
  });

  if (multiPvSelect) {
    multiPvSelect.addEventListener("change", () => {
      analysisMultiPv = Math.max(1, Math.min(3, parseInt(multiPvSelect.value, 10) || 1));
      localStorage.setItem("aegis_multipv", String(analysisMultiPv));
      if (activeTab === "analysis" && !gameOver && !reviewActive) {
        cancelSearch();
        startEngineSearch("analyze");
      }
    });
  }
  if (reviewGameBtn) reviewGameBtn.addEventListener("click", startGameReview);
  if (prevMistakeBtn) prevMistakeBtn.addEventListener("click", () => jumpToMistake(-1));
  if (nextMistakeBtn) nextMistakeBtn.addEventListener("click", () => jumpToMistake(1));

  if (pvLinesEl) {
    pvLinesEl.addEventListener("click", (e) => {
      const row = e.target.closest(".pv-line[data-pv-rank]");
      if (!row || !canHumanMove()) return;
      const rank = parseInt(row.dataset.pvRank, 10);
      const item = pvLinesState.get(rank);
      if (!item || !item.pv || !item.pv.length) return;
      const m = item.pv[0];
      const match = generateMoves(curState()).find(x => x.from === m.from && x.to === m.to && (x.promo || "") === (m.promo || ""));
      if (match) commitMove(match);
    });
  }

  document.getElementById("newGameBtn").addEventListener("click", () => resetGame(START_FEN));
  modeSelect.addEventListener("change", () => { playMode = modeSelect.value; resetGame(START_FEN); });
  function applyCustomClock(announce) {
    const { mins, incVal } = readCustomClock();
    customMinInput.value = mins;
    customIncInput.value = incVal;
    clockSelect.value = "custom";
    customClockRow.classList.remove("hidden");
    localStorage.setItem("aegis_custom_min", String(mins));
    localStorage.setItem("aegis_custom_inc", String(incVal));
    localStorage.setItem("aegis_tc", "custom");
    resetGame(START_FEN);
    if (announce) {
      statusText.textContent = `Custom clock set: ${mins}m + ${incVal}s`;
    }
  }

  clockSelect.addEventListener("change", () => {
    const isCustom = clockSelect.value === "custom";
    customClockRow.classList.toggle("hidden", !isCustom);
    localStorage.setItem("aegis_tc", clockSelect.value);
    if (!isCustom) {
      resetGame(START_FEN);
    } else {
      applyCustomClock(false);
      customMinInput.focus();
      customMinInput.select();
    }
  });
  applyCustomClockBtn.addEventListener("click", () => applyCustomClock(true));
  for (const inp of [customMinInput, customIncInput]) {
    inp.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        applyCustomClock(true);
      }
    });
    inp.addEventListener("change", () => {
      if (clockSelect.value === "custom") {
        if (timeline.length <= 1) applyCustomClock(false);
        else updateCustomOptionLabel();
      }
    });
  }
  pauseClockBtn.addEventListener("click", togglePauseClock);
  autoPlayBtn.addEventListener("click", toggleAutoPlay);
  shortcutsBtn.addEventListener("click", () => shortcutsModal.classList.toggle("open"));
  closeShortcutsBtn.addEventListener("click", () => shortcutsModal.classList.remove("open"));
  shortcutsModal.addEventListener("click", (e) => {
    if (e.target === shortcutsModal) shortcutsModal.classList.remove("open");
  });
  document.getElementById("flipBtn").addEventListener("click", () => { flipped = !flipped; render(); });
  hintBtn.addEventListener("click", () => {
    if (!gameOver && evalVisible() && pendingPurpose !== "play") startEngineSearch("hint");
  });

  resignBtn.addEventListener("click", () => {
    if (gameOver || activeTab !== "play") return;
    if (playMode === "w") resignedWinner = "Black";
    else if (playMode === "b") resignedWinner = "White";
    else resignedWinner = curState().turn === "w" ? "Black" : "White";
    cancelSearch();
    clearPremove();
    stopClock();
    render();
  });

  claimDrawBtn.addEventListener("click", () => {
    const reason = getClaimableDrawReason();
    if (!reason || gameOver) return;
    drawClaimedReason = reason;
    cancelSearch();
    clearPremove();
    stopClock();
    render();
  });

  dismissDrawBtn.addEventListener("click", () => {
    dismissedDrawPly = viewPly;
    drawPromptBar.classList.add("hidden");
  });

  document.getElementById("undoBtn").addEventListener("click", () => {
    if (viewPly === 0) return;
    if (reviewActive) stopGameReview(false);
    stopAutoPlay();
    cancelSearch();
    clearPremove();
    timeoutWinner = null;
    resignedWinner = null;
    drawClaimedReason = null;
    dismissedDrawPly = -1;
    const steps = (activeTab === "play" && playMode !== "ai" && viewPly >= 2 && curState().turn === playMode) ? 2 : 1;
    const newLen = Math.max(1, timeline.length - steps);
    timeline.length = newLen;
    viewPly = timeline.length - 1;
    selected = -1;
    legalForSel = [];
    arrowMove = null;
    userArrows = [];
    userMarks.clear();
    pvLinesState.clear();
    renderPvLines();
    render();
    if (evalVisible() && timeline[viewPly].evalCp != null) {
      updateEvalUI(timeline[viewPly].evalCp);
    }
    if (activeTab === "analysis" && !gameOver) {
      startEngineSearch("analyze");
    } else if (activeTab === "play" && !gameOver && (playMode === "ai" || curState().turn !== playMode)) {
      startEngineSearch("play");
    }
  });

  document.getElementById("navStartBtn").addEventListener("click", () => jumpToPly(0));
  document.getElementById("navPrevBtn").addEventListener("click", () => jumpToPly(viewPly - 1));
  document.getElementById("navNextBtn").addEventListener("click", () => jumpToPly(viewPly + 1));
  document.getElementById("navEndBtn").addEventListener("click", () => jumpToPly(timeline.length - 1));

  movesBox.addEventListener("click", (e) => {
    const el = e.target.closest(".move-ply");
    if (!el) return;
    const ply = parseInt(el.dataset.ply, 10);
    if (activeTab !== "analysis") switchTab("analysis");
    jumpToPly(ply);
  });

  evalGraphSvg.addEventListener("click", (e) => {
    if (timeline.length <= 1) return;
    const rect = evalGraphSvg.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const ply = Math.round(frac * (timeline.length - 1));
    if (activeTab !== "analysis") switchTab("analysis");
    jumpToPly(ply);
  });

  moveNowBtn.addEventListener("click", () => {
    if (pendingPurpose === "play" && latestBestMove) {
      const m = latestBestMove;
      cancelSearch();
      commitMove(m);
    }
  });

  presetSelect.addEventListener("change", () => {
    if (presetSelect.value) {
      resetGame(presetSelect.value);
      presetSelect.value = "";
    }
  });

  copyFenBtn.addEventListener("click", () => {
    if (navigator.clipboard) navigator.clipboard.writeText(fenInput.value.trim());
    statusText.textContent = "FEN copied to clipboard";
  });

  window.addEventListener("keydown", (e) => {
    const tag = document.activeElement ? document.activeElement.tagName : "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (e.key === "Escape" && (premove || premoveSel >= 0)) {
      clearPremove();
      render();
      return;
    }
    if (e.key === "Escape" && pgnModal.classList.contains("open")) {
      pgnModal.classList.remove("open");
      return;
    }
    if (e.key === "Escape" && shortcutsModal.classList.contains("open")) {
      shortcutsModal.classList.remove("open");
      return;
    }
    if (e.key === "Escape" && promoModal.classList.contains("open")) {
      promoModal.classList.remove("open");
      return;
    }
    if (e.key === "?") {
      e.preventDefault();
      shortcutsModal.classList.toggle("open");
      return;
    }
    if (e.key === " ") {
      e.preventDefault();
      if (activeTab === "analysis") toggleAutoPlay();
      else togglePauseClock();
      return;
    }
    const hasMod = e.ctrlKey || e.metaKey || e.altKey;
    if ((e.key === "z" || e.key === "Z") && !e.altKey) {
      e.preventDefault();
      document.getElementById("undoBtn").click();
      return;
    }
    if (hasMod) return;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      if (activeTab !== "analysis" && timeline.length > 1) switchTab("analysis");
      jumpToPly(viewPly - 1);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      if (activeTab !== "analysis" && timeline.length > 1) switchTab("analysis");
      jumpToPly(viewPly + 1);
    } else if (e.key === "Home") {
      e.preventDefault();
      if (activeTab !== "analysis" && timeline.length > 1) switchTab("analysis");
      jumpToPly(0);
    } else if (e.key === "End") {
      e.preventDefault();
      if (activeTab !== "analysis" && timeline.length > 1) switchTab("analysis");
      jumpToPly(timeline.length - 1);
    } else if (e.key === "f" || e.key === "F") {
      e.preventDefault();
      flipped = !flipped;
      render();
    } else if (e.key === "n" || e.key === "N") {
      e.preventDefault();
      resetGame(START_FEN);
    } else if ((e.key === "h" || e.key === "H") && evalVisible() && !gameOver && pendingPurpose !== "play") {
      e.preventDefault();
      startEngineSearch("hint");
    }
  });

  function buildFullPGN() {
    const today = new Date().toISOString().slice(0, 10).replace(/-/g, ".");
    const wName = playMode === "w" ? "You" : "AegisChess";
    const bName = playMode === "b" ? "You" : "AegisChess";
    const tcTag = clockBaseSec > 0 ? `${clockBaseSec}+${clockIncSec}` : "-";
    const startFen = toFEN(timeline[0].state);
    let resultTag = "*";
    if (timeoutWinner === "White" || resignedWinner === "White") resultTag = "1-0";
    else if (timeoutWinner === "Black" || resignedWinner === "Black") resultTag = "0-1";
    else if (drawClaimedReason) resultTag = "1/2-1/2";
    else {
      const lastSt = timeline[timeline.length - 1].state;
      const legal = generateMoves(lastSt);
      const inChk = isAttacked(lastSt.board, kingSq(lastSt.board, lastSt.turn), lastSt.turn === "w" ? "b" : "w");
      if (legal.length === 0) {
        resultTag = inChk ? (lastSt.turn === "w" ? "0-1" : "1-0") : "1/2-1/2";
      } else if (countRepetitions(timeline.length - 1) >= 5 || lastSt.halfmove >= 150 || isInsufficientMaterial(lastSt)) {
        resultTag = "1/2-1/2";
      }
    }
    let moves = "";
    for (let i = 1; i < timeline.length; i += 2) {
      const n = ((i - 1) >> 1) + 1;
      moves += `${n}. ${timeline[i].san}${timeline[i + 1] ? " " + timeline[i + 1].san : ""} `;
    }
    const headers = [
      `[Event "AegisChess Studio"]`,
      `[Site "GitHub Pages"]`,
      `[Date "${today}"]`,
      `[White "${wName}"]`,
      `[Black "${bName}"]`,
      `[TimeControl "${tcTag}"]`,
      `[Result "${resultTag}"]`
    ];
    if (startFen !== START_FEN) {
      headers.push(`[SetUp "1"]`);
      headers.push(`[FEN "${startFen}"]`);
    }
    headers.push("", `${moves.trim()} ${resultTag}`.trim());
    return headers.join("\n");
  }

  document.getElementById("pgnBtn").addEventListener("click", () => {
    if (navigator.clipboard) navigator.clipboard.writeText(buildFullPGN());
    statusText.textContent = "PGN copied to clipboard";
  });

  downloadPgnBtn.addEventListener("click", () => {
    const blob = new Blob([buildFullPGN() + "\n"], { type: "application/x-chess-pgn" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `aegis-chess-${new Date().toISOString().slice(0, 10)}.pgn`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    statusText.textContent = "Exported game as .pgn";
  });

  document.getElementById("importPgnBtn").addEventListener("click", () => {
    pgnInput.value = "";
    pgnModal.classList.add("open");
    pgnInput.focus();
  });
  document.getElementById("importPgnCancelBtn").addEventListener("click", () => {
    pgnModal.classList.remove("open");
  });
  document.getElementById("importPgnConfirmBtn").addEventListener("click", () => {
    if (importPGN(pgnInput.value)) {
      pgnModal.classList.remove("open");
    }
  });

  soundBtn.addEventListener("click", () => {
    soundEnabled = !soundEnabled;
    localStorage.setItem("aegis_sound", soundEnabled ? "1" : "0");
    soundBtn.textContent = `Sound: ${soundEnabled ? "On" : "Off"}`;
  });

  document.getElementById("loadFenBtn").addEventListener("click", () => resetGame(fenInput.value));

  initClockValues();
  syncVisibility();
  render();
})();
