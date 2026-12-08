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

  const worker = new Worker("./engine-worker.js");

  let soundEnabled = true;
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
  // timeline[i] = { state, lastMove, san } for ply i (timeline[0] is startpos)
  let timeline = [{ state: parseFEN(START_FEN), lastMove: null, san: null }];
  let viewPly = 0;

  let activeTab = "play";       // 'play' | 'analysis'
  let showEvalInPlay = false;   // Hidden by default during play
  let playMode = "w";           // 'w' | 'b' | 'ai'
  let flipped = false;
  let selected = -1;
  let legalForSel = [];
  let arrowMove = null;
  let searchId = 0;
  let pendingPurpose = null;    // 'play' | 'hint' | 'analyze'
  let gameOver = false;

  const curEntry = () => timeline[viewPly];
  const curState = () => curEntry().state;
  const isAtLatest = () => viewPly === timeline.length - 1;

  // DOM refs
  const tabPlay = document.getElementById("tabPlay");
  const tabAnalysis = document.getElementById("tabAnalysis");
  const playEvalToggleRow = document.getElementById("playEvalToggleRow");
  const showEvalToggle = document.getElementById("showEvalToggle");
  const playControls = document.getElementById("playControls");
  const analysisControls = document.getElementById("analysisControls");
  const telemetryBox = document.getElementById("telemetryBox");
  const evalBar = document.getElementById("evalBar");
  const evalFill = document.getElementById("evalFill");
  const evalText = document.getElementById("evalText");
  const hintBtn = document.getElementById("hintBtn");
  const analyzeJumpBtn = document.getElementById("analyzeJumpBtn");

  const boardEl = document.getElementById("board");
  const boardStage = document.getElementById("boardStage");
  const arrowLayer = document.getElementById("arrowLayer");
  const statusText = document.getElementById("statusText");
  const thinkingPill = document.getElementById("thinkingPill");
  const mDepth = document.getElementById("mDepth");
  const mScore = document.getElementById("mScore");
  const mNps = document.getElementById("mNps");
  const pvLine = document.getElementById("pvLine");
  const movesBox = document.getElementById("movesBox");
  const fenInput = document.getElementById("fenInput");
  const modeSelect = document.getElementById("modeSelect");
  const timeSelect = document.getElementById("timeSelect");
  const promoModal = document.getElementById("promoModal");
  const promoChoices = document.getElementById("promoChoices");

  function evalVisible() {
    return activeTab === "analysis" || showEvalInPlay;
  }

  function syncVisibility() {
    const show = evalVisible();
    evalBar.classList.toggle("hidden", !show);
    telemetryBox.classList.toggle("hidden", !show);
    hintBtn.classList.toggle("hidden", activeTab === "analysis" || !showEvalInPlay);
    playEvalToggleRow.classList.toggle("hidden", activeTab === "analysis");
    playControls.classList.toggle("hidden", activeTab === "analysis");
    analysisControls.classList.toggle("hidden", activeTab !== "analysis");
    analyzeJumpBtn.textContent = activeTab === "analysis" ? "Play From Here" : "Analyze";
    tabPlay.classList.toggle("active", activeTab === "play");
    tabAnalysis.classList.toggle("active", activeTab === "analysis");
    tabPlay.setAttribute("aria-selected", activeTab === "play");
    tabAnalysis.setAttribute("aria-selected", activeTab === "analysis");
    if (!show) {
      arrowMove = null;
      renderArrow();
    }
  }

  function countRepetitions(plyIdx) {
    const targetKey = posKey(timeline[plyIdx].state);
    let cnt = 0;
    for (let i = 0; i <= plyIdx; i++) {
      if (posKey(timeline[i].state) === targetKey) cnt++;
    }
    return cnt;
  }

  function getGameStatus() {
    const s = curState();
    const legal = generateMoves(s);
    const inChk = isAttacked(s.board, kingSq(s.board, s.turn), s.turn === "w" ? "b" : "w");
    if (legal.length === 0) {
      return inChk
        ? { over: true, text: `Checkmate — ${s.turn === "w" ? "Black" : "White"} wins` }
        : { over: true, text: "Draw by Stalemate" };
    }
    if (countRepetitions(viewPly) >= 3) return { over: true, text: "Draw by Threefold Repetition" };
    if (s.halfmove >= 100) return { over: true, text: "Draw by 50-Move Rule" };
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
    } else {
      evalText.textContent = (cpWhite >= 0 ? "+" : "") + (cpWhite / 100).toFixed(1);
      mScore.textContent = (cpWhite >= 0 ? "+" : "") + (cpWhite / 100).toFixed(2);
    }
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

  function renderArrow() {
    arrowLayer.innerHTML = "";
    if (!arrowMove || !evalVisible()) return;
    const toXY = (sq) => {
      const idx = flipped ? 63 - sq : sq;
      return [(idx & 7) * 100 + 50, (idx >> 3) * 100 + 50];
    };
    const [x1, y1] = toXY(arrowMove.from);
    const [x2, y2] = toXY(arrowMove.to);
    arrowLayer.innerHTML = `
      <defs>
        <marker id="ah" markerWidth="4" markerHeight="4" refX="2.4" refY="2" orient="auto">
          <path d="M0,0 L4,2 L0,4 Z" fill="rgba(56,189,248,0.85)"/>
        </marker>
      </defs>
      <line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="rgba(56,189,248,0.85)" stroke-width="14" stroke-linecap="round" marker-end="url(#ah)"/>
    `;
  }

  function render() {
    const s = curState();
    const lm = curEntry().lastMove;
    const st = getGameStatus();
    gameOver = st.over;
    statusText.textContent = st.text;
    evalBar.classList.toggle("flipped", flipped);
    fenInput.value = toFEN(s);

    boardEl.innerHTML = "";
    const inChk = isAttacked(s.board, kingSq(s.board, s.turn), s.turn === "w" ? "b" : "w");
    const kSq = kingSq(s.board, s.turn);

    for (let idx = 0; idx < 64; idx++) {
      const sq = flipped ? 63 - idx : idx;
      const r = sq >> 3, c = sq & 7;
      const div = document.createElement("div");
      div.className = "sq " + ((r + c) % 2 === 0 ? "light" : "dark");
      div.dataset.sq = sq;
      if (lm && (sq === lm.from || sq === lm.to)) div.classList.add("last");
      if (sq === selected) div.classList.add("selected");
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
      }

      boardEl.appendChild(div);
    }

    let mHtml = "";
    for (let i = 1; i < timeline.length; i += 2) {
      const num = ((i - 1) >> 1) + 1;
      const wCls = i === viewPly ? "move-ply active" : "move-ply";
      const bCls = (i + 1) === viewPly ? "move-ply active" : "move-ply";
      const bSpan = timeline[i + 1]
        ? `<span class="${bCls}" data-ply="${i + 1}">${timeline[i + 1].san}</span>`
        : "<span></span>";
      mHtml += `<div class="move-row"><span class="move-num">${num}.</span><span class="${wCls}" data-ply="${i}">${timeline[i].san}</span>${bSpan}</div>`;
    }
    movesBox.innerHTML = mHtml;
    const activeEl = movesBox.querySelector(".move-ply.active");
    if (activeEl) activeEl.scrollIntoView({ block: "nearest" });

    renderCaptured();
    renderArrow();
  }

  function canHumanMove() {
    if (gameOver) return false;
    if (activeTab === "analysis") return true;
    if (!isAtLatest() || playMode === "ai" || pendingPurpose === "play") return false;
    return curState().turn === playMode;
  }

  function commitMove(m) {
    const s = curState();
    const allLegal = generateMoves(s);
    const san = moveToSAN(s, m, allLegal);
    // In analysis mode, branching truncates future moves after viewPly
    if (viewPly < timeline.length - 1) {
      timeline.length = viewPly + 1;
    }
    const nextState = applyMove(s, m);
    timeline.push({ state: nextState, lastMove: m, san });
    viewPly = timeline.length - 1;
    selected = -1;
    legalForSel = [];
    arrowMove = null;

    if (san.endsWith("+") || san.endsWith("#")) playSound("check");
    else if (m.cap) playSound("capture");
    else playSound("move");

    render();

    if (activeTab === "analysis") {
      if (!gameOver) startEngineSearch("analyze");
    } else if (!gameOver && (playMode === "ai" || curState().turn !== playMode)) {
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

  // ---- Drag-and-Drop + Click-to-Move ----
  let dragFrom = -1, dragGhost = null, didDrag = false, downX = 0, downY = 0;

  function sqFromPoint(clientX, clientY) {
    const rect = boardStage.getBoundingClientRect();
    const x = clientX - rect.left, y = clientY - rect.top;
    if (x < 0 || y < 0 || x >= rect.width || y >= rect.height) return -1;
    const c = Math.floor((x / rect.width) * 8);
    const r = Math.floor((y / rect.height) * 8);
    const idx = r * 8 + c;
    return flipped ? 63 - idx : idx;
  }

  boardEl.addEventListener("pointerdown", (e) => {
    if (!canHumanMove()) return;
    const sq = sqFromPoint(e.clientX, e.clientY);
    if (sq < 0) return;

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
    if (dragFrom < 0) return;
    const from = dragFrom;
    dragFrom = -1;
    if (dragGhost) { dragGhost.remove(); dragGhost = null; }
    if (didDrag) {
      const to = sqFromPoint(e.clientX, e.clientY);
      if (to >= 0 && to !== from) tryMoveTo(to);
    }
  });

  // ---- Web Worker Engine Bridge ----
  function cancelSearch() {
    searchId++;
    pendingPurpose = null;
    thinkingPill.classList.remove("show");
  }

  function startEngineSearch(purpose) {
    searchId++;
    pendingPurpose = purpose;
    thinkingPill.classList.add("show");
    const ms = purpose === "analyze" ? 1400 : parseInt(timeSelect.value, 10);
    worker.postMessage({
      id: searchId,
      fen: toFEN(curState()),
      movetime: ms
    });
  }

  worker.onmessage = (e) => {
    const msg = e.data;
    if (msg.id !== searchId) return;

    const s = curState();
    const whiteSign = s.turn === "w" ? 1 : -1;
    if (msg.type === "info") {
      if (evalVisible()) {
        mDepth.textContent = msg.depth;
        mNps.textContent = msg.nps >= 1000 ? (msg.nps / 1000).toFixed(1) + "k" : msg.nps;
        updateEvalUI(msg.score * whiteSign);
        if (msg.pv && msg.pv.length) {
          pvLine.textContent = "PV: " + pvToSAN(s, msg.pv);
          if (pendingPurpose === "analyze") {
            arrowMove = msg.pv[0];
            renderArrow();
          }
        }
      }
    } else if (msg.type === "done") {
      thinkingPill.classList.remove("show");
      const purpose = pendingPurpose;
      pendingPurpose = null;
      if (!msg.move) return;
      if (evalVisible()) {
        updateEvalUI(msg.score * whiteSign);
        if (msg.pv && msg.pv.length) pvLine.textContent = "PV: " + pvToSAN(s, msg.pv);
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
  };

  function jumpToPly(ply) {
    const clamped = Math.max(0, Math.min(timeline.length - 1, ply));
    if (clamped === viewPly && activeTab !== "analysis") return;
    cancelSearch();
    viewPly = clamped;
    selected = -1;
    legalForSel = [];
    arrowMove = null;
    render();
    if (activeTab === "analysis" && !gameOver) {
      startEngineSearch("analyze");
    }
  }

  function switchTab(nextTab) {
    if (activeTab === nextTab) return;
    cancelSearch();
    activeTab = nextTab;
    selected = -1;
    legalForSel = [];
    arrowMove = null;
    syncVisibility();
    if (activeTab === "play") {
      // Truncate if user was reviewing an earlier ply and clicked Play From Here
      timeline.length = viewPly + 1;
      render();
      if (!gameOver && (playMode === "ai" || curState().turn !== playMode)) {
        startEngineSearch("play");
      }
    } else {
      render();
      if (!gameOver) startEngineSearch("analyze");
    }
  }

  function resetGame(fen = START_FEN) {
    cancelSearch();
    const parsed = parseFEN(fen);
    if (!parsed) { statusText.textContent = "Invalid FEN string"; return; }
    timeline = [{ state: parsed, lastMove: null, san: null }];
    viewPly = 0;
    selected = -1;
    legalForSel = [];
    arrowMove = null;
    mDepth.textContent = "—";
    mNps.textContent = "—";
    pvLine.textContent = "PV: —";
    updateEvalUI(0);
    if (activeTab === "play") flipped = (playMode === "b");
    render();
    if (activeTab === "analysis") {
      if (!gameOver) startEngineSearch("analyze");
    } else if (!gameOver && (playMode === "ai" || curState().turn !== playMode)) {
      startEngineSearch("play");
    }
  }

  // ---- Event Listeners ----
  tabPlay.addEventListener("click", () => switchTab("play"));
  tabAnalysis.addEventListener("click", () => switchTab("analysis"));
  analyzeJumpBtn.addEventListener("click", () => switchTab(activeTab === "analysis" ? "play" : "analysis"));

  showEvalToggle.addEventListener("change", () => {
    showEvalInPlay = showEvalToggle.checked;
    syncVisibility();
    if (showEvalInPlay && activeTab === "play" && !gameOver && pendingPurpose !== "play") {
      startEngineSearch("analyze");
    }
  });

  document.getElementById("newGameBtn").addEventListener("click", () => resetGame(START_FEN));
  modeSelect.addEventListener("change", () => { playMode = modeSelect.value; resetGame(START_FEN); });
  document.getElementById("flipBtn").addEventListener("click", () => { flipped = !flipped; render(); });
  hintBtn.addEventListener("click", () => {
    if (!gameOver && evalVisible() && pendingPurpose !== "play") startEngineSearch("hint");
  });

  document.getElementById("undoBtn").addEventListener("click", () => {
    if (viewPly === 0) return;
    cancelSearch();
    const steps = (activeTab === "play" && playMode !== "ai" && viewPly >= 2 && curState().turn === playMode) ? 2 : 1;
    const newLen = Math.max(1, timeline.length - steps);
    timeline.length = newLen;
    viewPly = timeline.length - 1;
    selected = -1;
    legalForSel = [];
    arrowMove = null;
    render();
    if (activeTab === "analysis" && !gameOver) startEngineSearch("analyze");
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

  window.addEventListener("keydown", (e) => {
    if (document.activeElement === fenInput) return;
    if (activeTab === "analysis") {
      if (e.key === "ArrowLeft") { e.preventDefault(); jumpToPly(viewPly - 1); }
      else if (e.key === "ArrowRight") { e.preventDefault(); jumpToPly(viewPly + 1); }
      else if (e.key === "Home") { e.preventDefault(); jumpToPly(0); }
      else if (e.key === "End") { e.preventDefault(); jumpToPly(timeline.length - 1); }
    }
  });

  document.getElementById("pgnBtn").addEventListener("click", () => {
    let pgn = "";
    for (let i = 1; i < timeline.length; i += 2) {
      const n = ((i - 1) >> 1) + 1;
      pgn += `${n}. ${timeline[i].san}${timeline[i + 1] ? " " + timeline[i + 1].san : ""} `;
    }
    navigator.clipboard.writeText(pgn.trim());
    statusText.textContent = "PGN copied to clipboard";
  });

  document.getElementById("soundBtn").addEventListener("click", (e) => {
    soundEnabled = !soundEnabled;
    e.target.textContent = `Sound: ${soundEnabled ? "On" : "Off"}`;
  });

  document.getElementById("loadFenBtn").addEventListener("click", () => resetGame(fenInput.value));

  syncVisibility();
  render();
})();
