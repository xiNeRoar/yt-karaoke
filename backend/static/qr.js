(() => {
  "use strict";

  // Pure-JS ISO/IEC 18004 QR Code Generator (Byte mode, ECC Level L, Versions 1-9, up to 230 UTF-8 bytes)
  // 100% offline & Trusted-Types safe (SVG DOM created strictly via document.createElementNS, zero innerHTML).

  const VERSIONS = [
    null,
    { total: 26, ecc: 7, blocks: 1, align: [] },
    { total: 44, ecc: 10, blocks: 1, align: [6, 18] },
    { total: 70, ecc: 15, blocks: 1, align: [6, 22] },
    { total: 100, ecc: 20, blocks: 1, align: [6, 26] },
    { total: 134, ecc: 26, blocks: 1, align: [6, 30] },
    { total: 172, ecc: 18, blocks: 2, align: [6, 34] },
    { total: 196, ecc: 20, blocks: 2, align: [6, 22, 38] },
    { total: 242, ecc: 24, blocks: 2, align: [6, 24, 42] },
    { total: 292, ecc: 30, blocks: 2, align: [6, 26, 46] },
  ];

  // GF(256) with primitive polynomial 0x11d (x^8 + x^4 + x^3 + x^2 + 1)
  const GF_EXP = new Uint8Array(512);
  const GF_LOG = new Uint8Array(256);
  (() => {
    let x = 1;
    for (let i = 0; i < 255; i++) {
      GF_EXP[i] = x;
      GF_LOG[x] = i;
      x <<= 1;
      if (x & 0x100) x ^= 0x11d;
    }
    for (let i = 255; i < 512; i++) GF_EXP[i] = GF_EXP[i - 255];
  })();

  function gfMul(a, b) {
    return a === 0 || b === 0 ? 0 : GF_EXP[GF_LOG[a] + GF_LOG[b]];
  }

  function rsGeneratorPoly(degree) {
    let poly = [1];
    for (let i = 0; i < degree; i++) {
      const next = new Array(poly.length + 1).fill(0);
      const factor = GF_EXP[i];
      for (let j = 0; j < poly.length; j++) {
        next[j] ^= poly[j];
        next[j + 1] ^= gfMul(poly[j], factor);
      }
      poly = next;
    }
    return poly;
  }

  function rsComputeRemainder(data, eccLen) {
    const gen = rsGeneratorPoly(eccLen);
    const rem = new Uint8Array(eccLen);
    for (let i = 0; i < data.length; i++) {
      const factor = data[i] ^ rem[0];
      for (let j = 0; j < eccLen - 1; j++) rem[j] = rem[j + 1];
      rem[eccLen - 1] = 0;
      if (factor !== 0) {
        for (let j = 0; j < eccLen; j++) {
          rem[j] ^= gfMul(gen[j + 1], factor);
        }
      }
    }
    return rem;
  }

  function utf8Bytes(str) {
    if (typeof TextEncoder === "function") {
      return Array.from(new TextEncoder().encode(String(str || "")));
    }
    const out = [];
    const s = String(str || "");
    for (let i = 0; i < s.length; i++) {
      const c = s.charCodeAt(i);
      if (c < 0x80) out.push(c);
      else if (c < 0x800) out.push(0xc0 | (c >> 6), 0x80 | (c & 0x3f));
      else out.push(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 0x3f), 0x80 | (c & 0x3f));
    }
    return out;
  }

  function encodeDataCodewords(bytes, version) {
    const info = VERSIONS[version];
    const dataCap = info.total - info.ecc * info.blocks;
    const bits = [];
    const pushBits = (val, len) => {
      for (let i = len - 1; i >= 0; i--) bits.push((val >>> i) & 1);
    };
    // Byte mode indicator (0100) + 8-bit length (versions 1-9)
    pushBits(0b0100, 4);
    pushBits(bytes.length, 8);
    for (const b of bytes) pushBits(b, 8);

    const maxBits = dataCap * 8;
    const termLen = Math.min(4, maxBits - bits.length);
    for (let i = 0; i < termLen; i++) bits.push(0);
    while (bits.length % 8 !== 0) bits.push(0);

    const codewords = [];
    for (let i = 0; i < bits.length; i += 8) {
      let byte = 0;
      for (let j = 0; j < 8; j++) byte = (byte << 1) | bits[i + j];
      codewords.push(byte);
    }
    const pads = [0xec, 0x11];
    let pIdx = 0;
    while (codewords.length < dataCap) {
      codewords.push(pads[pIdx & 1]);
      pIdx++;
    }

    // Split into blocks, compute RS ECC, and interleave
    const blockDataLen = dataCap / info.blocks;
    const dataBlocks = [];
    const eccBlocks = [];
    for (let b = 0; b < info.blocks; b++) {
      const slice = codewords.slice(b * blockDataLen, (b + 1) * blockDataLen);
      dataBlocks.push(slice);
      eccBlocks.push(rsComputeRemainder(slice, info.ecc));
    }

    const finalBytes = [];
    for (let i = 0; i < blockDataLen; i++) {
      for (let b = 0; b < info.blocks; b++) finalBytes.push(dataBlocks[b][i]);
    }
    for (let i = 0; i < info.ecc; i++) {
      for (let b = 0; b < info.blocks; b++) finalBytes.push(eccBlocks[b][i]);
    }
    return finalBytes;
  }

  function computeFormatBits(mask) {
    // ECC Level L = 01 (binary)
    const data = (0b01 << 3) | (mask & 7);
    let rem = data << 10;
    for (let i = 4; i >= 0; i--) {
      if (rem & (1 << (i + 10))) rem ^= 0x537 << i;
    }
    return ((data << 10) | rem) ^ 0x5412;
  }

  function computeVersionBits(version) {
    let rem = version << 12;
    for (let i = 5; i >= 0; i--) {
      if (rem & (1 << (i + 12))) rem ^= 0x1f25 << i;
    }
    return (version << 12) | rem;
  }

  function applyMaskFn(mask, r, c) {
    switch (mask) {
      case 0: return ((r + c) % 2) === 0;
      case 1: return (r % 2) === 0;
      case 2: return (c % 3) === 0;
      case 3: return ((r + c) % 3) === 0;
      case 4: return ((Math.floor(r / 2) + Math.floor(c / 3)) % 2) === 0;
      case 5: return (((r * c) % 2) + ((r * c) % 3)) === 0;
      case 6: return ((((r * c) % 2) + ((r * c) % 3)) % 2) === 0;
      case 7: return ((((r + c) % 2) + ((r * c) % 3)) % 2) === 0;
      default: return false;
    }
  }

  function calcPenalty(modules, size) {
    let penalty = 0;
    // Rule 1: adjacent modules in row/col of same color
    for (let r = 0; r < size; r++) {
      let runColor = modules[r][0];
      let runLen = 1;
      for (let c = 1; c < size; c++) {
        if (modules[r][c] === runColor) {
          runLen++;
        } else {
          if (runLen >= 5) penalty += 3 + (runLen - 5);
          runColor = modules[r][c];
          runLen = 1;
        }
      }
      if (runLen >= 5) penalty += 3 + (runLen - 5);
    }
    for (let c = 0; c < size; c++) {
      let runColor = modules[0][c];
      let runLen = 1;
      for (let r = 1; r < size; r++) {
        if (modules[r][c] === runColor) {
          runLen++;
        } else {
          if (runLen >= 5) penalty += 3 + (runLen - 5);
          runColor = modules[r][c];
          runLen = 1;
        }
      }
      if (runLen >= 5) penalty += 3 + (runLen - 5);
    }
    // Rule 2: 2x2 blocks of same color
    for (let r = 0; r < size - 1; r++) {
      for (let c = 0; c < size - 1; c++) {
        const v = modules[r][c];
        if (v === modules[r][c + 1] && v === modules[r + 1][c] && v === modules[r + 1][c + 1]) {
          penalty += 3;
        }
      }
    }
    // Rule 3: finder-like patterns 1:1:3:1:1 with 4 light modules on either side
    const matchFinder = (arr, i) => {
      const p1 = arr[i] && !arr[i + 1] && arr[i + 2] && arr[i + 3] && arr[i + 4] && !arr[i + 5] && arr[i + 6];
      if (!p1) return false;
      const leftLight = i >= 4 && !arr[i - 1] && !arr[i - 2] && !arr[i - 3] && !arr[i - 4];
      const rightLight = i + 10 < arr.length && !arr[i + 7] && !arr[i + 8] && !arr[i + 9] && !arr[i + 10];
      return leftLight || rightLight;
    };
    for (let r = 0; r < size; r++) {
      for (let c = 0; c <= size - 7; c++) {
        if (matchFinder(modules[r], c)) penalty += 40;
      }
    }
    const colBuf = new Array(size);
    for (let c = 0; c < size; c++) {
      for (let r = 0; r < size; r++) colBuf[r] = modules[r][c];
      for (let r = 0; r <= size - 7; r++) {
        if (matchFinder(colBuf, r)) penalty += 40;
      }
    }
    // Rule 4: dark/light balance
    let dark = 0;
    for (let r = 0; r < size; r++) {
      for (let c = 0; c < size; c++) {
        if (modules[r][c]) dark++;
      }
    }
    const pct = (dark * 100) / (size * size);
    const k = Math.floor(Math.abs(pct - 50) / 5);
    penalty += k * 10;
    return penalty;
  }

  function generateQrMatrix(text) {
    const bytes = utf8Bytes(text);
    let version = 0;
    for (let v = 1; v < VERSIONS.length; v++) {
      const info = VERSIONS[v];
      const maxBytes = info.total - info.ecc * info.blocks - 2; // 4b mode + 8b len -> 12b = 1.5 bytes
      if (bytes.length <= maxBytes) {
        version = v;
        break;
      }
    }
    if (!version) {
      throw new Error(`QR payload too long (${bytes.length} bytes > 230)`);
    }

    const size = 17 + 4 * version;
    const info = VERSIONS[version];
    const modules = Array.from({ length: size }, () => new Array(size).fill(false));
    const isFunc = Array.from({ length: size }, () => new Array(size).fill(false));

    const setFunc = (r, c, dark) => {
      if (r >= 0 && r < size && c >= 0 && c < size) {
        modules[r][c] = !!dark;
        isFunc[r][c] = true;
      }
    };

    // Finder patterns + 1-module light separator
    const drawFinder = (top, left) => {
      for (let dr = -1; dr <= 7; dr++) {
        for (let dc = -1; dc <= 7; dc++) {
          const r = top + dr;
          const c = left + dc;
          if (r < 0 || r >= size || c < 0 || c >= size) continue;
          const dist = Math.max(Math.abs(dr - 3), Math.abs(dc - 3));
          const dark = dist !== 2 && dist !== 4;
          setFunc(r, c, dark);
        }
      }
    };
    drawFinder(0, 0);
    drawFinder(0, size - 7);
    drawFinder(size - 7, 0);

    // Timing patterns
    for (let i = 8; i < size - 8; i++) {
      setFunc(6, i, (i & 1) === 0);
      setFunc(i, 6, (i & 1) === 0);
    }

    // Alignment patterns
    const align = info.align;
    for (let i = 0; i < align.length; i++) {
      for (let j = 0; j < align.length; j++) {
        const cr = align[i];
        const cc = align[j];
        if (isFunc[cr][cc]) continue;
        for (let dr = -2; dr <= 2; dr++) {
          for (let dc = -2; dc <= 2; dc++) {
            const dist = Math.max(Math.abs(dr), Math.abs(dc));
            setFunc(cr + dr, cc + dc, dist !== 1);
          }
        }
      }
    }

    // Reserve format information areas (will be written with best mask)
    const drawFormat = (bits) => {
      for (let i = 0; i <= 5; i++) setFunc(8, i, ((bits >>> (14 - i)) & 1) !== 0);
      setFunc(8, 7, ((bits >>> 8) & 1) !== 0);
      setFunc(8, 8, ((bits >>> 7) & 1) !== 0);
      setFunc(7, 8, ((bits >>> 6) & 1) !== 0);
      for (let i = 9; i < 15; i++) setFunc(14 - i, 8, ((bits >>> (14 - i)) & 1) !== 0);

      for (let i = 0; i < 7; i++) setFunc(size - 1 - i, 8, ((bits >>> (14 - i)) & 1) !== 0);
      for (let i = 7; i < 15; i++) setFunc(8, size - 15 + i, ((bits >>> (14 - i)) & 1) !== 0);
      setFunc(size - 8, 8, true); // Dark module
    };
    drawFormat(0);

    // Version information (versions 7+)
    if (version >= 7) {
      const vbits = computeVersionBits(version);
      for (let i = 0; i < 18; i++) {
        const bit = ((vbits >>> i) & 1) !== 0;
        const a = size - 11 + (i % 3);
        const b = Math.floor(i / 3);
        setFunc(a, b, bit);
        setFunc(b, a, bit);
      }
    }

    // Place data + ECC codewords in standard zigzag upward/downward 2-column strips
    const codewords = encodeDataCodewords(bytes, version);
    let bitIdx = 0;
    const totalBits = codewords.length * 8;
    let upward = true;
    for (let right = size - 1; right >= 1; right -= 2) {
      if (right === 6) right = 5;
      for (let vert = 0; vert < size; vert++) {
        const r = upward ? size - 1 - vert : vert;
        for (let dx = 0; dx < 2; dx++) {
          const c = right - dx;
          if (isFunc[r][c]) continue;
          let dark = false;
          if (bitIdx < totalBits) {
            dark = ((codewords[bitIdx >>> 3] >>> (7 - (bitIdx & 7))) & 1) !== 0;
            bitIdx++;
          }
          modules[r][c] = dark;
        }
      }
      upward = !upward;
    }

    // Evaluate all 8 masks and keep the lowest-penalty matrix
    let bestMask = 0;
    let bestPenalty = Infinity;
    let bestGrid = null;
    for (let mask = 0; mask < 8; mask++) {
      const cand = modules.map((row, r) =>
        row.map((val, c) => (isFunc[r][c] ? val : applyMaskFn(mask, r, c) ? !val : val))
      );
      const fbits = computeFormatBits(mask);
      // Apply format bits onto cand
      for (let i = 0; i <= 5; i++) cand[8][i] = ((fbits >>> (14 - i)) & 1) !== 0;
      cand[8][7] = ((fbits >>> 8) & 1) !== 0;
      cand[8][8] = ((fbits >>> 7) & 1) !== 0;
      cand[7][8] = ((fbits >>> 6) & 1) !== 0;
      for (let i = 9; i < 15; i++) cand[14 - i][8] = ((fbits >>> (14 - i)) & 1) !== 0;
      for (let i = 0; i < 7; i++) cand[size - 1 - i][8] = ((fbits >>> (14 - i)) & 1) !== 0;
      for (let i = 7; i < 15; i++) cand[8][size - 15 + i] = ((fbits >>> (14 - i)) & 1) !== 0;
      cand[size - 8][8] = true;

      const pen = calcPenalty(cand, size);
      if (pen < bestPenalty) {
        bestPenalty = pen;
        bestMask = mask;
        bestGrid = cand;
      }
    }

    return { size, version, mask: bestMask, modules: bestGrid };
  }

  function renderQrSvg(text, sizePx = 128) {
    const qr = generateQrMatrix(text);
    const border = 2;
    const total = qr.size + border * 2;
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("xmlns", ns);
    svg.setAttribute("viewBox", `0 0 ${total} ${total}`);
    svg.setAttribute("width", String(sizePx));
    svg.setAttribute("height", String(sizePx));
    svg.setAttribute("shape-rendering", "crispEdges");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "QR Code");

    const bg = document.createElementNS(ns, "rect");
    bg.setAttribute("width", String(total));
    bg.setAttribute("height", String(total));
    bg.setAttribute("fill", "#ffffff");
    svg.appendChild(bg);

    const parts = [];
    for (let r = 0; r < qr.size; r++) {
      for (let c = 0; c < qr.size; c++) {
        if (qr.modules[r][c]) {
          parts.push(`M${c + border},${r + border}h1v1h-1z`);
        }
      }
    }
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", parts.join(""));
    path.setAttribute("fill", "#0b0d14");
    svg.appendChild(path);
    return svg;
  }

  const root = typeof globalThis !== "undefined" ? globalThis : window;
  root.__ktvGenerateQrMatrix = generateQrMatrix;
  root.__ktvRenderQrSvg = renderQrSvg;
})();
