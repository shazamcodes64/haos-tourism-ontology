// Builds HAOS_paper_v3.docx. Numbers in tables come from paper_numbers.json (gather_numbers.py).
// Usage: node build_paper.js
const fs = require("fs");
const docx = require("docx");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, ShadingType, AlignmentType,
  BorderStyle, TabStopType, Footer, PageNumber, HeadingLevel, LevelFormat, CommentRangeStart, CommentRangeEnd,
  CommentReference, MathRun, MathFraction, MathSubScript, MathSuperScript, MathSubSuperScript, MathSum,
  VerticalAlign,
} = docx;

const N = JSON.parse(fs.readFileSync("paper_numbers.json", "utf8"));
const FONT = "Times New Roman";
const TEXT_W = 9026; // A4 width minus 1-inch margins, in twips

// ------------------------------------------------------------------ number formatting
const MINUS = "−";
const f3 = (x) => (Math.abs(x) < 0.0005 ? "0.000" : (x < 0 ? MINUS : "") + Math.abs(x).toFixed(3));
const s3 = (x) => (Math.abs(x) < 0.0005 ? "0.000" : (x < 0 ? MINUS : "+") + Math.abs(x).toFixed(3));
const fp = (p) => (p < 0.0001 ? "<0.0001" : p < 0.001 ? p.toFixed(4) : p.toFixed(3));
const pc = (x) => (100 * x).toFixed(1) + "%";
const int = (x) => Math.round(x).toLocaleString("en-US");

// ------------------------------------------------------------------ references (numbered by first citation)
const REFS = {
  wu94: "Z. Wu and M. Palmer, “Verb semantics and lexical selection,” in Proc. 32nd Annu. Meeting Assoc. Comput. Linguistics (ACL), 1994, pp. 133–138.",
  resnik95: "P. Resnik, “Using information content to evaluate semantic similarity in a taxonomy,” in Proc. 14th Int. Joint Conf. Artif. Intell. (IJCAI), 1995, pp. 448–453.",
  lin98: "D. Lin, “An information-theoretic definition of similarity,” in Proc. 15th Int. Conf. Mach. Learn. (ICML), 1998, pp. 296–304.",
  seco04: "N. Seco, T. Veale, and J. Hayes, “An intrinsic information content metric for semantic similarity in WordNet,” in Proc. 16th Eur. Conf. Artif. Intell. (ECAI), 2004, pp. 1089–1090.",
  sanchez11: "D. Sánchez, M. Batet, and D. Isern, “Ontology-based information content computation,” Knowl.-Based Syst., vol. 24, no. 2, pp. 297–303, 2011.",
  yang15: "D. Yang, D. Zhang, V. W. Zheng, and Z. Yu, “Modeling user activity preference by leveraging user spatial temporal characteristics in LBSNs,” IEEE Trans. Syst., Man, Cybern.: Syst., vol. 45, no. 1, pp. 129–142, 2015.",
  bouma09: "G. Bouma, “Normalized (pointwise) mutual information in collocation extraction,” in Proc. Biennial GSCL Conf., 2009, pp. 31–40.",
  ziegler04: "C.-N. Ziegler, G. Lausen, and L. Schmidt-Thieme, “Taxonomy-driven computation of product recommendations,” in Proc. 13th ACM Int. Conf. Inf. Knowl. Manage. (CIKM), 2004, pp. 406–415.",
  koren09: "Y. Koren, R. Bell, and C. Volinsky, “Matrix factorization techniques for recommender systems,” Computer, vol. 42, no. 8, pp. 30–37, 2009.",
  lundberg17: "S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in Adv. Neural Inf. Process. Syst. 30 (NeurIPS), 2017, pp. 4765–4774.",
  intana26: "A. Intana, K. Tantayakul, W. Tanthavanich, and W. Chumchuay, “An ontology-driven framework for personalised context-aware running event recommendations,” Computers, vol. 15, no. 3, Art. no. 195, 2026, doi: 10.3390/computers15030195.",
  florez25: "M. Flórez, E. Carrillo, F. Mendes, and J. Carreño, “A context-aware tourism recommender system using a hybrid method combining deep learning and ontology-based knowledge,” J. Theor. Appl. Electron. Commer. Res., vol. 20, no. 3, Art. no. 194, 2025, doi: 10.3390/jtaer20030194.",
  chitaliya25: "H. Chitaliya, D. Jain, S. Tiwari, G. S. Khati, D. Sankhe, P. Kanani, and M. Bhanja, “ExplainableTrip: An XAI-driven personalized travel recommendation system using gradient boosting and SHAP,” Ingénierie des Systèmes d’Information, vol. 30, no. 5, pp. 1189–1199, 2025, doi: 10.18280/isi.300507.",
  holm79: "S. Holm, “A simple sequentially rejective multiple test procedure,” Scand. J. Statist., vol. 6, no. 2, pp. 65–70, 1979.",
  wilcoxon45: "F. Wilcoxon, “Individual comparisons by ranking methods,” Biometrics Bull., vol. 1, no. 6, pp. 80–83, 1945.",
  painter25: "J. L. Painter, F. Haguinet, G. E. Powell, and A. Bate, “Ontology-based semantic similarity measures for clustering medical concepts in drug safety,” arXiv:2503.20737, 2025.",
  zhang20: "X. Zhang, S. Sun, and K. Zhang, “A new hybrid improved method for measuring concept semantic similarity in WordNet,” Int. Arab J. Inf. Technol., vol. 17, no. 4, pp. 433–439, 2020.",
  koenigstein11: "N. Koenigstein, G. Dror, and Y. Koren, “Yahoo! Music recommendations: Modeling music ratings with temporal dynamics and item taxonomy,” in Proc. 5th ACM Conf. Recommender Syst. (RecSys), 2011, pp. 165–172.",
  kanagal12: "B. Kanagal, A. Ahmed, S. Pandey, V. Josifovski, J. Yuan, and L. Garcia-Pueyo, “Supercharging recommender systems using taxonomies for learning user purchase behavior,” Proc. VLDB Endow., vol. 5, no. 10, pp. 956–967, 2012, doi: 10.14778/2336664.2336669.",
  ziegler08: "C.-N. Ziegler, G. Lausen, and J. A. Konstan, “On exploiting classification taxonomies in recommender systems,” AI Commun., vol. 21, no. 2–3, pp. 97–125, 2008.",
  izani26: "U. M. Izani and N. S. Che Lah, “Ontology-based approaches for multi-destination tourism planning: A systematic literature review,” Front. Artif. Intell., vol. 9, Art. no. 1881434, 2026, doi: 10.3389/frai.2026.1881434.",
  webber10: "W. Webber, A. Moffat, and J. Zobel, “A similarity measure for indefinite rankings,” ACM Trans. Inf. Syst., vol. 28, no. 4, Art. no. 20, 2010, doi: 10.1145/1852102.1852106.",
  lim17: "K. H. Lim, J. Chan, S. Karunasekera, and C. Leckie, “Personalized itinerary recommendation with queuing time awareness,” in Proc. 40th Int. ACM SIGIR Conf. Res. Develop. Inf. Retrieval, 2017, pp. 325–334.",
  koren08: "Y. Koren, “Factorization meets the neighborhood: A multifaceted collaborative filtering model,” in Proc. 14th ACM SIGKDD Int. Conf. Knowl. Discovery Data Mining, 2008, pp. 426–434, doi: 10.1145/1401890.1401944.",
  herlocker99: "J. L. Herlocker, J. A. Konstan, A. Borchers, and J. Riedl, “An algorithmic framework for performing collaborative filtering,” in Proc. 22nd Annu. Int. ACM SIGIR Conf. Res. Develop. Inf. Retrieval, 1999, pp. 230–237, doi: 10.1145/312624.312682.",
  sarwar01: "B. Sarwar, G. Karypis, J. Konstan, and J. Riedl, “Item-based collaborative filtering recommendation algorithms,” in Proc. 10th Int. Conf. World Wide Web (WWW), 2001, pp. 285–295.",
  ganesan03: "P. Ganesan, H. Garcia-Molina, and J. Widom, “Exploiting hierarchical domain structure to compute similarity,” ACM Trans. Inf. Syst., vol. 21, no. 1, pp. 64–93, 2003, doi: 10.1145/635484.635487.",
  jarvelin02: "K. Järvelin and J. Kekäläinen, “Cumulated gain-based evaluation of IR techniques,” ACM Trans. Inf. Syst., vol. 20, no. 4, pp. 422–446, 2002, doi: 10.1145/582415.582418.",
  islam22: "M. A. Islam, M. M. Mohammad, S. S. Sarathi Das, and M. E. Ali, “A survey on deep learning based point-of-interest (POI) recommendations,” Neurocomputing, vol. 472, pp. 306–325, 2022, doi: 10.1016/j.neucom.2021.05.114.",
  zhangchen20: "Y. Zhang and X. Chen, “Explainable recommendation: A survey and new perspectives,” Found. Trends Inf. Retr., vol. 14, no. 1, pp. 1–101, 2020.",
};

// ------------------------------------------------------------------ inline markup: {i|..} {b|..} {bi|..} {sub|..} {sup|..} and [@key,@key]
const TOKEN = /(\{(?:i|b|bi|sub|sup)\|[^{}]*\}|\[@[^\]]+\])/g;
let CITE_NUM = {};
let PREPASS = true;
function citeText(body) {
  if (PREPASS) return "[?]";
  const keys = body.split(",").map((s) => s.trim().replace(/^@/, ""));
  const nums = keys.map((k) => {
    if (!(k in CITE_NUM)) throw new Error("uncited key " + k);
    return CITE_NUM[k];
  }).sort((a, b) => a - b);
  // compress runs of three or more consecutive numbers
  const parts = [];
  let i = 0;
  while (i < nums.length) {
    let j = i;
    while (j + 1 < nums.length && nums[j + 1] === nums[j] + 1) j++;
    if (j - i >= 2) parts.push(`[${nums[i]}]–[${nums[j]}]`);
    else for (let k = i; k <= j; k++) parts.push(`[${nums[k]}]`);
    i = j + 1;
  }
  return parts.join(", ");
}
function runs(text, base = {}) {
  const out = [];
  for (const piece of String(text).split(TOKEN)) {
    if (!piece) continue;
    const m = piece.match(/^\{(i|b|bi|sub|sup)\|([^{}]*)\}$/);
    if (m) {
      const o = { ...base, text: m[2] };
      if (m[1] === "i" || m[1] === "bi") o.italics = !base.italics;
      if (m[1] === "b" || m[1] === "bi") o.bold = true;
      if (m[1] === "sub") o.subScript = true;
      if (m[1] === "sup") o.superScript = true;
      out.push(new TextRun(o));
    } else if (piece.startsWith("[@")) {
      out.push(new TextRun({ ...base, text: citeText(piece.slice(1, -1)) }));
    } else out.push(new TextRun({ ...base, text: piece }));
  }
  return out;
}
function collectCites(text) {
  for (const m of String(text).matchAll(/\[@([^\]]+)\]/g)) {
    for (const k of m[1].split(",").map((s) => s.trim().replace(/^@/, ""))) {
      if (!(k in REFS)) throw new Error("unknown reference " + k);
      if (!(k in CITE_NUM)) CITE_NUM[k] = Object.keys(CITE_NUM).length + 1;
    }
  }
}

// ------------------------------------------------------------------ math helpers (Word equations)
const A = (x) => (Array.isArray(x) ? x : [x]).flat(Infinity).map((e) => (typeof e === "string" ? new MathRun(e) : e));
const sub = (b, s) => new MathSubScript({ children: A(b), subScript: A(s) });
const sup = (b, s) => new MathSuperScript({ children: A(b), superScript: A(s) });
const frac = (n, d) => new MathFraction({ numerator: A(n), denominator: A(d) });
const sum = (lo, hi, body) => new MathSum({ children: A(body), subScript: A(lo), ...(hi ? { superScript: A(hi) } : {}) });
const mth = (...parts) => new docx.Math({ children: A(parts) });

// ------------------------------------------------------------------ comments
const COMMENTS = [];
function addComment(text) {
  const id = COMMENTS.length;
  COMMENTS.push({
    id, author: "Claude (review)", initials: "CR", date: new Date("2026-12-12T09:00:00Z"),
    children: text.split("\n").map((t) => new Paragraph({ children: [new TextRun({ text: t, size: 18 })] })),
  });
  return id;
}
const DROP = ['Title now states', 'About 185 words', 'Maam’s outline asks', 'Correction from the audit', 'The old draft quoted', 'Placeholder places', 'Simulation only.'];
function wrapComment(children, text) {
  if (text && (process.env.CLEAN || DROP.some((d) => text.startsWith(d)))) return children;
  if (!text) return children;
  const id = addComment(text);
  return [new CommentRangeStart(id), ...children, new CommentRangeEnd(id),
    new TextRun({ children: [new CommentReference(id)] })];
}

// ------------------------------------------------------------------ block builders
const BODY = { font: FONT, size: 22 };
const SMALL = { font: FONT, size: 16 };
function P(text, opt = {}) {
  let ch = [];
  if (opt.lead) ch.push(...runs(opt.lead, { ...BODY, bold: true }));
  ch.push(...runs(text, { ...BODY, ...(opt.run || {}) }));
  ch = wrapComment(ch, opt.comment);
  return new Paragraph({
    children: ch, alignment: opt.align || AlignmentType.JUSTIFIED,
    spacing: { after: opt.after ?? 100, before: opt.before ?? 0, line: 264 },
    indent: opt.indent, keepNext: opt.keepNext,
  });
}
function H1(text, comment) {
  return new Paragraph({ heading: HeadingLevel.HEADING_1, children: wrapComment(runs(text), comment) });
}
function H2(text, comment) {
  return new Paragraph({ heading: HeadingLevel.HEADING_2, children: wrapComment(runs(text), comment) });
}
function bullets(items) {
  return items.map((t) => new Paragraph({
    numbering: { reference: "bullets", level: 0 }, children: runs(t, BODY),
    alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 264 },
  }));
}
function EQ(num, ...parts) {
  // consecutive math parts go into one equation object; TextRun parts stay as ordinary text
  const kids = [new TextRun({ ...BODY, text: "\t" })];
  let buf = [];
  const flush = () => { if (buf.length) { kids.push(mth(...buf)); buf = []; } };
  for (const p of parts) {
    if (p instanceof TextRun) { flush(); kids.push(p); } else buf.push(p);
  }
  flush();
  kids.push(new TextRun({ ...BODY, text: num ? `\t(${num})` : "" }));
  return new Paragraph({
    tabStops: [{ type: TabStopType.CENTER, position: TEXT_W / 2 }, { type: TabStopType.RIGHT, position: TEXT_W }],
    spacing: { before: 60, after: 100 }, keepLines: true, children: kids,
  });
}
const T = (t) => new TextRun({ ...BODY, text: t });
function caption(text, comment, keepNext = false) {
  return new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { before: 120, after: 80 }, keepNext,
    children: wrapComment(runs(text, { font: FONT, size: 19, italics: true }), comment),
  });
}
const BORDER = { style: BorderStyle.SINGLE, size: 4, color: "8C8C8C" };
function table(widths, rows, opt = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const bold = opt.bold || [];
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: rows.map((r, ri) => new TableRow({
      tableHeader: ri === 0, cantSplit: true,
      children: r.map((cell, ci) => new TableCell({
        width: { size: widths[ci], type: WidthType.DXA },
        borders: { top: BORDER, bottom: BORDER, left: BORDER, right: BORDER },
        shading: ri === 0 ? { fill: "E8EEF7", type: ShadingType.CLEAR, color: "auto" } : undefined,
        margins: { top: 40, bottom: 40, left: 70, right: 70 }, verticalAlign: VerticalAlign.CENTER,
        children: [new Paragraph({
          alignment: ci === 0 || (opt.leftCols || []).includes(ci) ? AlignmentType.LEFT : AlignmentType.CENTER,
          spacing: { after: 0, line: 240 }, keepNext: ri < rows.length - 1,
          children: runs(cell, { ...SMALL, bold: ri === 0 || bold.some(([a, b]) => a === ri && b === ci) }),
        })],
      })),
    })),
  });
}
function figure(file, widthPx = 600) {
  const buf = fs.readFileSync(file);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  return new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { before: 120, after: 40 }, keepNext: true,
    children: [new ImageRun({ type: "png", data: buf, transformation: { width: widthPx, height: Math.round(widthPx * h / w) },
      altText: { title: file, description: file, name: file } })],
  });
}
function algorithm(lines) {
  return new Table({
    width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: [TEXT_W],
    rows: [new TableRow({ cantSplit: true, children: [new TableCell({
      width: { size: TEXT_W, type: WidthType.DXA },
      borders: { top: BORDER, bottom: BORDER, left: BORDER, right: BORDER },
      margins: { top: 80, bottom: 80, left: 140, right: 140 },
      children: lines.map((l, i) => new Paragraph({
        spacing: { after: 30, line: 240 }, keepNext: i < lines.length - 1,
        children: runs(l, { font: "Courier New", size: 17 }),
      })),
    })] })],
  });
}

// ------------------------------------------------------------------ table data
const U6 = N.main.map((r) => r[0]);
const shortName = (s) => s.replace(" (all)", "-all").replace(" (food)", "-food").replace(" (leisure)", "-leisure");

function tableMain() {
  const head = ["Universe", "Pop.", "Item-kNN", "SVD", "Co-visit", "Wu-Palmer", "Lin", "Level only", "HAOS-1", "HAOS-2"];
  const rows = [head];
  const bold = [];
  N.main.forEach((r, i) => {
    const vals = r.slice(1);
    const best = Math.max(...vals);
    rows.push([r[0], ...vals.map((v) => v.toFixed(3))]);
    vals.forEach((v, j) => { if (v === best) bold.push([i + 1, j + 1]); });
  });
  return table([1340, 760, 860, 760, 860, 960, 760, 980, 860, 880], rows, { bold });
}
function tableStats() {
  const rows = [["Universe", "HAOS-2 − Wu-Palmer", "HAOS-2 − best CF", "HAOS-2 − co-visit only", "HAOS-2 − HAOS-1"]];
  for (const s of N.stats) {
    const best = s.best === "cov" ? "= co-visit" : `${s3(s.bestcf.mean_diff)} (${fp(s.bestcf.p_holm)}), ${s.best.toUpperCase()}`;
    rows.push([s.label, `${s3(s.wp.mean_diff)} (${fp(s.wp.p_holm)})`, best, `${s3(s.cov.mean_diff)} (${fp(s.cov.p_holm)})`,
      `${s3(s.haos.mean_diff)} (${fp(s.haos.p_holm)})`]);
  }
  return table([1500, 1880, 2000, 1880, 1766], rows);
}
function tableConfusion() {
  const rows = [["Universe", "Method", "Precision", "Sensitivity", "Specificity", "Accuracy", "F1"]];
  for (const c of N.confusion) {
    for (const [m, lab] of [["wp", "Wu-Palmer (original)"], ["haos2", "HAOS-2 (improved)"]]) {
      const x = c[m];
      rows.push([m === "wp" ? c.label : "", lab, x.precision.toFixed(3), x.sensitivity.toFixed(3),
        x.specificity.toFixed(3), x.accuracy.toFixed(3), x.f1.toFixed(3)]);
    }
  }
  return table([1450, 1900, 1100, 1150, 1150, 1100, 1176], rows, { leftCols: [1] });
}
function tableAblation() {
  const rows = [["Universe", "HAOS-2 (Foursquare tree)", "Without taxonomy", "Difference (Holm p)", "Induced tree",
    "Induced − Foursquare (Holm p)"]];
  for (const a of N.ablation) {
    rows.push([a.label, a.haos2.toFixed(3), a.notax.toFixed(3), `${s3(a.d_notax)} (${fp(a.p_notax)})`,
      a.induced.toFixed(3), `${s3(a.d_ind)} (${fp(a.p_ind)})`]);
  }
  return table([1450, 1450, 1350, 1700, 1250, 1826], rows);
}
function tableCold() {
  const rows = [["Data", "m", "Pop.", "Wu-Palmer", "SVD", "Co-visit", "HAOS-2", "HAOS-2 − co-visit (Holm p)"]];
  for (const c of N.cold) {
    const n = c.ndcg;
    rows.push([c.m === 3 ? c.city : "", String(c.m), n.pop.toFixed(3), n.wp.toFixed(3), n.svd.toFixed(3), n.cov.toFixed(3),
      n.haos2.toFixed(3), `${s3(c.vs.cov.diff)} (${fp(c.vs.cov.p_holm)})`]);
  }
  return table([900, 560, 900, 1100, 900, 1000, 1000, 2666], rows);
}
function tableExplain() {
  const rows = [["Universe", "Users", "Cited reason hurts more than another", "Median ratio of score drops",
    "Top item leaves top 10", "Reason rests on taxonomy", "RBO: attribution vs deletion (random order)",
    "RBO: HAOS-2 vs co-visit (same first reason)", "RBO: HAOS-2 vs Wu-Palmer (same first reason)"]];
  for (const e of N.explain) {
    rows.push([e.label, int(e.users), pc(e.cited), e.ratio.toFixed(1) + "×", pc(e.leaves),
      e.tax > 0 && e.tax < 0.001 ? "<0.1%" : pc(e.tax), `${e.faith.toFixed(3)} (${e.rand.toFixed(3)})`,
      `${e.cov.toFixed(3)} (${pc(e.top1_cov)})`, `${e.wp.toFixed(3)} (${pc(e.top1_wp)})`]);
  }
  return table([1230, 640, 1010, 900, 840, 880, 1150, 1188, 1188], rows);
}
function tableTax() {
  const rows = [["Universe", "Users", "Categories", "Pop.", "SVD", "Tax-SVD", "Co-visit", "Wu-Palmer", "HAOS-2"]];
  const bold = [];
  N.taxsvd.forEach((t, i) => {
    const n = t.ndcg;
    const vals = [n.pop, n.svd, n.tsvd, n.cov, n.wp, n.haos2];
    const best = Math.max(...vals);
    vals.forEach((v, j) => { if (v === best) bold.push([i + 1, j + 3]); });
    rows.push([t.label, int(t.users), String(t.cats), ...vals.map((v) => v.toFixed(3))]);
  });
  return table([1700, 760, 1000, 860, 860, 960, 960, 1000, 926], rows, { bold });
}
function tableTax2() {
  const rows = [["Universe", "Tax-SVD − SVD", "HAOS-2 − Tax-SVD", "HAOS-2 − co-visit only"]];
  for (const t of N.taxsvd) {
    rows.push([t.label, `${s3(t.tsvd_svd[0])} (${fp(t.tsvd_svd[1])})`, `${s3(t.h2_tsvd[0])} (${fp(t.h2_tsvd[1])})`,
      `${s3(t.h2_cov[0])} (${fp(t.h2_cov[1])})`]);
  }
  return table([2200, 2276, 2275, 2275], rows);
}
function tableCapacity() {
  const C = N.capacity;
  const pols = ["No capacity awareness", "Hard cut-off at 100%", "Hard cut-off at 85%", "Log-barrier, lambda=0.25",
    "Log-barrier, lambda=0.5", "Log-barrier, lambda=0.75", "Log-barrier, lambda=1.0"];
  const rows = [["Policy", "May overflow", "May HR@3", "Dec. overflow", "Dec. HR@3", "May overflow, forecast −20%",
    "May overflow, forecast +20%"]];
  for (const p of pols) {
    const g = (k, m) => C[k][p][m][0].toFixed(3);
    rows.push([p.replace("lambda=", "λ = ").replace("1.0", "1"), g("month5_err+0%", "overflow"),
      g("month5_err+0%", "hit3"), g("month12_err+0%", "overflow"), g("month12_err+0%", "hit3"),
      g("month5_err-20%", "overflow"), g("month5_err+20%", "overflow")]);
  }
  return table([2250, 1050, 950, 1100, 950, 1363, 1363], rows);
}
function tableSizes() {
  const rows = [["Universe", "Users", "Check-ins", "Categories"]];
  for (const s of N.sizes) rows.push([s[0], int(s[1]), int(s[2]), String(s[3])]);
  return table([2626, 2100, 2200, 2100], rows);
}
function tableItalian() {
  const rows = [["Category", "Place in the Foursquare tree", "Wu-Palmer", "Co-visit NPMI", "Users who visited both"]];
  for (const [name, path, wp, npmi, n] of N.italian) {
    rows.push([name, path.replace(/ > /g, " › "), wp.toFixed(3), npmi <= 0 ? "≤ 0" : npmi.toFixed(3), String(n)]);
  }
  return table([1800, 3526, 1100, 1250, 1350], rows, { leftCols: [1] });
}
function tableLit() {
  const rows = [
    ["Study", "Method", "Data", "Gap relevant here"],
    ["Intana et al. (2026) [@intana26]", "User and event ontologies; K-modes; Apriori rules turned into Jena rules", "39 runners, 969 events", "Small evaluation; no similarity between related event types; no behavioural baseline"],
    ["Flórez et al. (2025) [@florez25]", "OWL 2 ontology + GeoSPARQL + neural network; 0.6 network score + 0.4 category preference", "One ecotourism case", "One preference score per category; no inference across categories; no explanation layer"],
    ["Chitaliya et al. (2025) [@chitaliya25]", "Gradient boosting + SHAP + cosine similarity", "Jaipur POIs", "Attribution explanations only; no ontology"],
    ["Izani and Che Lah (2026) [@izani26]", "Systematic review of ontology-based multi-destination planning", "Published studies", "Review; no empirical comparison"],
    ["Painter et al. (2025) [@painter25]", "Path-based vs information-content similarity for clustering", "Medical concepts", "Preprint; not tourism or recommendation"],
    ["Zhang et al. (2020) [@zhang20]", "Information content + hyponym hybrid similarity", "WordNet concept pairs", "Shows Wu-Palmer’s same-level weakness; no behaviour"],
    ["Koren (2008) [@koren08]", "Neighbourhood CF with similarities shrunk by n/(n + λ)", "Netflix ratings", "Shrinks towards zero; no taxonomy"],
    ["Kanagal et al. (2012) [@kanagal12]", "Taxonomy-aware latent factor model", "Purchase logs", "Taxonomy hidden inside a learned model; not explainable by itself"],
  ];
  return table([2000, 2900, 1500, 2626], rows, { leftCols: [1, 2, 3] });
}

// ------------------------------------------------------------------ content
const ab = (k) => N.ablation.find((a) => a.label === k);
const content = [];
const add = (...b) => content.push(...b);

// citation pre-pass needs the text in document order, so every text block is registered through these helpers
const TEXTS = [];
const reg = (t) => { TEXTS.push(t); return t; };

function build() {
  // ---------------- front matter
  add(new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: 200 },
    children: wrapComment([new TextRun({ font: FONT, size: 32, bold: true,
      text: "How Much Does the Ontology Help? A Hybrid Adaptive Similarity for Explainable Tourism Recommendation, Tested on Foursquare Check-ins" })],
    "Title now states the question the paper actually answers. The old title (Hybrid Adaptive Ontology Similarity for Explainable Preference Inference in Tourism) still works if maam prefers it.\nDelete all comments before you send the paper anywhere."),
  }));
  add(new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: 60 },
    children: wrapComment([new TextRun({ font: FONT, size: 22, text: "Shazur Rahman" }), new TextRun({ font: FONT, size: 22, text: "1", superScript: true }),
      new TextRun({ font: FONT, size: 22, text: ", Subhankar Biswal" }), new TextRun({ font: FONT, size: 22, text: "1", superScript: true }),
      new TextRun({ font: FONT, size: 22, text: ", Anousouya Devi" }), new TextRun({ font: FONT, size: 22, text: "1", superScript: true })],
    "Check the author order with maam and how her name should appear (initials, title). Subhankar is listed under the same department; change it if that is wrong."),
  }));
  add(new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: 40 },
    children: wrapComment([new TextRun({ font: FONT, size: 19, text: "1", superScript: true }),
      new TextRun({ font: FONT, size: 19, italics: true, text: "Department of Computational Intelligence, School of Computing, SRM Institute of Science and Technology, Kattankulathur, Chennai 603203, India" })],
    "Confirm the department name and address format with maam. (The old draft said “Kattankulatham”; the campus is Kattankulathur.)"),
  }));
  add(new Paragraph({ spacing: { after: 120 }, children: [] }));

  add(new Paragraph({ spacing: { after: 80 }, children: [new TextRun({ font: FONT, size: 22, bold: true, text: "Abstract" })] }));
  add(P(reg("Ontology-based tourism recommenders often explain a suggestion through the concept hierarchy: you liked an Italian restaurant, and Continental food is also European dining. The similarity behind such a reason comes from the taxonomy, and Wu-Palmer is a common choice. We test whether it predicts where people go next. We also propose HAOS (Hybrid Adaptive Ontology Similarity), which learns how much each level of the hierarchy should count and blends it with co-visit evidence, using the ontology mainly for category pairs with little behavioural evidence. On 0.8 million Foursquare check-ins from New York and Tokyo, in six category universes, HAOS raises NDCG@10 for new categories over Wu-Palmer by 0.021 to 0.081 (Holm-adjusted p < 0.0001) and has higher sensitivity in every universe. Almost all of this gain comes from behaviour. Taxonomy similarity alone never beats popularity, tuning keeps very little of the hierarchy, and removing the taxonomy from HAOS changes NDCG@10 by at most 0.005. The reasons HAOS gives pass a deletion test for 82–91% of users but rest on the taxonomy for at most 1.2%. An Ooty case study adds a simulated capacity penalty driven by the demand forecast."),
    { comment: "About 185 words, roughly 12 lines at 11 pt, which fits maam’s 10–12 line target. This is the part people read first, so put it in your own words before anything else." }));
  add(P(reg("explainable recommendation; ontology; semantic similarity; Wu-Palmer; tourism; point-of-interest data; knowledge-based reasoning"),
    { lead: "Keywords: ", align: AlignmentType.LEFT, after: 200 }));

  // ---------------- 1 Introduction
  add(H1("1. Introduction"));
  add(P(reg("Ooty, a hill station in the Nilgiris district of Tamil Nadu, has strong seasonal peaks, and a few lakes, gardens and viewpoints draw much of the crowd. Our wider project forecasts visitor demand there and recommends places to visitors, giving each suggestion a reason that the visitor and the tourism office can both follow. This paper is about those reasons, and about the kind of reasoning that knowledge-based recommenders use to produce them.")));
  add(P(reg("An ontology arranges concepts in a hierarchy (a lake is a water body, which is a nature attraction), and a knowledge base fills it with facts such as places and past visits. A recommender can then reason over the hierarchy. A visitor who keeps choosing Italian restaurants can be shown a Continental one “because both are European dining”. Recommenders that use ontologies have been built for ecotourism and for running events [@florez25,@intana26], and a recent review covers their use in trip planning [@izani26]. Reasons like this are easy to read. We ask whether they also match what visitors go on to do.")));
  add(P(reg("To reason this way, a system needs a number for how close two concepts are. Wu-Palmer similarity [@wu94] is a common choice: it compares the depth of two concepts with the depth of their lowest common ancestor. It needs no data and is easy to explain, but it uses only depth and knows nothing about behaviour. Information-content measures [@resnik95,@lin98,@seco04,@sanchez11] replace raw depth with how specific a concept is, and when that is computed from the hierarchy they still see no behaviour. Taxonomies have been used to help collaborative filtering by building them into a learned model [@ziegler04,@koenigstein11,@kanagal12]. In an explainable system, though, the similarity is shown to the user as the reasoning. Attribution tools such as SHAP [@lundberg17] show how much each input feature contributed to an output, but not whether the ontology reasoning predicts behaviour. We found little work that measures how much of the prediction that reasoning carries.")));
  add(P(reg("We set out to improve on Wu-Palmer and to measure what the ontology contributes. Our method, HAOS, learns a weight for each level of the hierarchy and blends the resulting similarity with co-visit statistics. Where many users have visited both categories of a pair, behaviour decides; where few have, the ontology does. HAOS can express pure taxonomy, pure behaviour or a mixture, so the settings that tuning picks show how much of the ontology a dataset supports.")));
  add(P(reg("Our contributions are:"), { after: 60, keepNext: true }));
  add(...bullets([
    reg("HAOS, a similarity with learned level weights and an evidence-adaptive blend. The blend uses the shrinkage factor of neighbourhood collaborative filtering [@koren08], but shrinks towards an ontology prior where the original shrinks towards zero."),
    reg("An evaluation on about 0.8 million real check-ins from New York and Tokyo with the real Foursquare category hierarchy, in six category universes and a new-user setting. Tuning uses a separate time window, the significance tests are corrected for multiple comparisons, and we report precision, sensitivity, specificity and accuracy next to the ranking measures."),
    reg("A measurement of the ontology’s share of the prediction, using the learned weights, an ablation that removes the taxonomy, and a hierarchy induced from behaviour."),
    reg("Checks on the “because you visited X” reasons (a deletion test and rank agreement), and an Ooty case-study ontology with a simulated capacity penalty driven by the demand forecast."),
  ]));
  add(P(reg("HAOS beats Wu-Palmer by a clear margin, almost entirely because it uses behaviour. The tuned models keep very little of the hierarchy, and nearly all the reasons they give are behavioural. We think this has more to do with the shape of the Foursquare ontology than with ontologies in general. Section 7 discusses what a more useful tourism ontology might look like."), { before: 60 }));

  // ---------------- 2 Related work
  add(H1("2. Related Work"));
  add(P(reg("Flórez et al. [@florez25] combine an OWL 2 ontology, GeoSPARQL and a neural network for ecotourism. Their final score mixes a network score and a category preference score (0.6 and 0.4), but categories are not related to each other and no explanation layer is reported. Intana et al. [@intana26] build user and running-event ontologies and turn Apriori rules into Jena rules; they checked their prototype with 39 runners. ExplainableTrip [@chitaliya25] explains trip suggestions for Jaipur with SHAP and uses no ontology. Izani and Che Lah [@izani26] review ontology-based multi-destination planning. None of the tourism studies in Table 1 tests reasoning across categories against behavioural baselines on large logs."),
    { lead: "Ontology-based tourism recommenders. " }));
  add(P(reg("Wu-Palmer [@wu94] uses depth only. Resnik [@resnik95] and Lin [@lin98] weight concepts by information content, which can also be computed from the hierarchy alone [@seco04,@sanchez11]. Ganesan et al. [@ganesan03] showed that measures which ignore the hierarchy give unintuitive similarities for objects described by hierarchical attributes, and proposed hierarchy-aware alternatives. Zhang et al. [@zhang20] point out that Wu-Palmer cannot separate a node’s similarity to different nodes at the same level, and Painter et al. [@painter25] found it weaker than information-content measures for clustering medical concepts."),
    { lead: "Taxonomy similarity. " }));
  add(P(reg("Item-based collaborative filtering [@sarwar01] scores an item by its similarity to the items a user already has. Similarities estimated from few common users are noisy, so Herlocker et al. [@herlocker99] down-weighted them (“significance weighting”) and Koren [@koren08] multiplied them by n/(n + λ), where n is the number of common users. HAOS-2 uses the same factor and gives the weight it removes to an ontology prior. Ziegler et al. [@ziegler04,@ziegler08] build user profiles over a product taxonomy to cope with sparse data, and Koenigstein et al. [@koenigstein11] and Kanagal et al. [@kanagal12] put item taxonomies inside factorization models, where the taxonomy acts as a regulariser. We keep the similarity explicit so that we can measure its contribution and show it to users, and we include a taxonomy-augmented factorization baseline. We leave out deep next-POI models [@islam22] because they do not produce reasons that can be read off an ontology."),
    { lead: "Behaviour and taxonomies in collaborative filtering. " }));
  add(P(reg("An explanation can describe what a model computed, or it can justify the output after the fact [@zhangchen20]. We test the first kind in Section 5.6, with a deletion test and a rank-agreement check based on Rank-Biased Overlap [@webber10]."),
    { lead: "Explanations. " }));
  add(caption(reg("Table 1. Studies closest to this work."),
    "Maam asked for 2025–26 journal papers in the survey table. This table mixes in older classics on purpose because the method builds on them. Check that she is fine with this, or keep only the recent papers here and cite the classics in the text.", true));
  add(tableLit());

  // ---------------- 3 Method
  add(H1("3. Proposed Method"));
  add(H2("3.1 Problem"));
  add(P(reg("Let the categories form a tree T, and let a user’s check-ins (c{sub|i}, t{sub|i}) be ordered by time. Given the check-ins before a cut-off, we rank all categories so that the ones the user visits afterwards come first. In the {i|novel} setting only categories that are not in the history count as targets. This is where an ontology could help, because the system has to infer a liking for something the user has not visited in the history window. In the {i|all} setting repeat visits count as well. Fig. 1 shows the pipeline.")));
  add(figure("figures/fig1_pipeline.png", 560));
  add(caption(reg("Fig. 1. Pipeline. The ontology and the knowledge base feed the HAOS similarity, which ranks categories or places. The top item comes with a reason that is checked by deletion. In the Ooty case study the demand forecast adds a capacity penalty (Section 6.2).")));

  add(H2("3.2 Wu-Palmer similarity and its drawbacks"));
  add(P(reg("Let depth(x) be the number of nodes on the path from the root to x (the root has depth 1), and LCA(a, b) the lowest common ancestor of a and b. Wu-Palmer similarity [@wu94] is"), { keepNext: true }));
  add(EQ(1, sub("S", "W⁠P"), "(a,b) = ", frac("2·depth(LCA(a,b))", "depth(a) + depth(b)")));
  add(P(reg("For comparison we also use Lin’s measure [@lin98] with intrinsic information content [@seco04],"), { keepNext: true }));
  add(EQ(2, "IC(c) = 1 − ", frac("ln(h(c) + 1)", "ln N"), ",", T("        "), sub("S", "Lin"), "(a,b) = ", frac("2·IC(LCA(a,b))", "IC(a) + IC(b)")));
  add(P(reg("where h(c) is the number of descendants of c and N the number of concepts.")));
  add(P(reg("Wu-Palmer has three drawbacks when it is used to infer preferences. It depends only on positions in the tree, so it cannot learn that some levels say more about taste than others. It penalises depth below the shared ancestor: two concepts that share only the top node score lower the deeper they sit. It also ignores behaviour. In the Foursquare tree, 245 of the 399 categories in the New York data sit directly below a top-level category, and for any two of them Wu-Palmer takes only two values, 0.667 if they share the top-level branch and 0.333 if they do not. Table 2 shows the effect for one category. Most cuisines hang directly under Food, so Italian restaurants get the same similarity, 0.667, to French restaurants, pizza places, coffee shops and fast-food restaurants, and a lower one to Japanese (0.571) and sushi restaurants (0.500), which sit deeper. The co-visits of New York users look quite different. People who go to Italian restaurants go to French restaurants far more often than chance would predict (NPMI 0.215) and to fast-food restaurants no more often than chance. Bars, in another branch, get only 0.333 from Wu-Palmer, yet their link to Italian restaurants (0.164) is as strong as that of American restaurants (0.163).")));
  add(caption(reg("Table 2. Italian Restaurant compared with other categories in New York. Wu-Palmer depends only on the tree; NPMI and co-visit counts come from the users’ histories (first 80% of each timeline)."), null, true));
  add(tableItalian());

  add(H2("3.3 HAOS: hybrid adaptive ontology similarity"));
  add(P(reg("Let a{sub|ℓ}(c), ℓ = 0, …, 3, be the ancestor of c at level ℓ, counted from the top level (ℓ = 0) down; a category that is shallower than level 3 stands in as its own ancestor at the deeper levels. With weights v{sub|ℓ} ≥ 0 that sum to 1, the level-weighted kernel is"),
    { lead: "Level-weighted kernel. ", keepNext: true }));
  add(EQ(3, sub("S", "v"), "(a,b) = ", sum("ℓ=0", "3", [sub("v", "ℓ"), "·1[", sub("a", "ℓ"), "(a) = ", sub("a", "ℓ"), "(b)]"])));
  add(P(reg("The weights are learned (Section 3.4), so the kernel rewards a shared ancestor only at the levels that turn out to matter. The learned weights need some care to read. Because shallow categories stand in for their own deeper ancestors, level 3 only ever matches a category with itself. So v{sub|3} adds nothing to the similarity between different categories, and a large v{sub|3} means that little similarity is passed on. In the Foursquare tree, level 2 links only two pairs of different categories (Japanese–Sushi and Chinese–Dim Sum restaurants). Only the top level and level 1 can spread a preference widely.")));
  add(P(reg("For two categories a and b, let n{sub|ab} be the number of users whose history contains both, and p(a) and p(a, b) the corresponding shares of users. Normalised pointwise mutual information [@bouma09] gives"),
    { lead: "Behavioural evidence. ", keepNext: true }));
  add(EQ(4, sub("S", "cov"), "(a,b) = max", new docx.MathRoundBrackets({ children: A(["0, ", frac(["ln ", frac("p(a,b)", "p(a)·p(b)")], "−ln p(a,b)")]) })));
  add(P(reg("with S{sub|cov}(a, a) = 1. Pairs that fewer than three users have visited together are set to zero.")));
  add(P(reg("HAOS-1 uses one fixed weight,"), { lead: "Blending. ", keepNext: true }));
  add(EQ(5, "S = λ·", sub("S", "v"), " + (1 − λ)·", sub("S", "cov"), "."));
  add(P(reg("HAOS-2 lets the weight depend on the evidence for each pair,"), { keepNext: true }));
  add(EQ(6, "S(a,b) = ", sub("W", "ab"), "·S⁺(a,b) + (1 − ", sub("W", "ab"), ")·", sub("S", "v"), "(a,b),", T("      "),
    sub("W", "ab"), " = ", frac(sub("n", "ab"), [sub("n", "ab"), " + κ"])));
  add(P(reg("where S{sup|+} is the NPMI clipped at zero but without the three-user rule, since W{sub|ab} already discounts rare pairs. For a pair that many users have visited together W{sub|ab} is close to 1 and behaviour decides; for a rare pair the ontology decides. If the kernel puts all its weight on level 3, S{sub|v}(a, b) = 0 for a ≠ b and (6) becomes the shrunk similarity of Koren [@koren08], applied to NPMI instead of a correlation. HAOS-2 differs only in what it shrinks towards.")));
  add(P(reg("A user’s profile is the recency-weighted share of history check-ins in each category,"), { lead: "Profile and score. ", keepNext: true }));
  add(EQ(7, sub("p", "u"), "(h) = ", frac(sum("i: cᵢ = h", null, sup("2", ["−", sub("Δ", "i"), "/τ"])), sum("i", null, sup("2", ["−", sub("Δ", "i"), "/τ"])))));
  add(P(reg("where Δ{sub|i} is the number of days between check-in i and the user’s last history check-in and τ is a half-life (τ = ∞ gives plain frequencies). A candidate category c is scored by"), { keepNext: true }));
  add(EQ(8, "s(u,c) = ", sum("h", null, [sub("p", "u"), "(h)·S(h,c)"]), " + β·pop(c),"));
  add(P(reg("where pop(c) is the number of users who have visited c, divided by the largest such number. Algorithm 1 summarises the procedure.")));
  add(caption(reg("Algorithm 1. HAOS-2 scoring and explanation for one user."), null, true));
  add(algorithm([
    reg("{b|Input:} tree T; histories of all users; history H of user u; parameters v, κ, τ, β"),
    reg(" 1  for every category pair (a, b): S_v(a,b) ← Σ_ℓ v_ℓ·1[a_ℓ(a) = a_ℓ(b)]"),
    reg(" 2  from all histories: n_ab ← users who visited both; S+(a,b) ← max(0, NPMI(a,b))"),
    reg(" 3  W_ab ← n_ab/(n_ab + κ);  S(a,b) ← W_ab·S+(a,b) + (1 − W_ab)·S_v(a,b)"),
    reg(" 4  p_u(h) ← recency-weighted share of H in category h (half-life τ)"),
    reg(" 5  for every category c not in H: s(c) ← Σ_h p_u(h)·S(h,c) + β·pop(c)"),
    reg(" 6  c* ← arg max_c s(c);  reason h* ← arg max_h p_u(h)·S(h,c*)"),
    reg(" 7  deletion check: remove h* from p_u, renormalise, recompute s(c*)"),
    reg("{b|Output:} ranked categories, top item c*, reason h* and its deletion effect"),
  ]));

  add(H2("3.4 Tuning"));
  add(P(reg("We choose all parameters by coordinate search (two passes) on a validation window that ends before the test window, with mean NDCG@10 as the objective. The grids are: v on the simplex in steps of 1/8 (165 vectors), λ ∈ {0, 0.25, 0.5, 0.75, 1}, κ ∈ {1, 3, 10, 30, 100}, τ ∈ {∞, 120, 60, 30, 14} days and β ∈ {0, 0.05, 0.1, 0.3}. The baselines are tuned in the same way: τ and β for every similarity-based method, and the rank k ∈ {10, 20, 40} with β for SVD. The similarity matrices have at most 399 × 399 entries, and tuning HAOS-2 for one universe takes less than a minute on a two-core CPU without a GPU.")));

  add(H2("3.5 Reasons and the deletion test"));
  add(P(reg("For the top new category c* the system says “because you visit h*”, where h* is the history category with the largest contribution p{sub|u}(h)·S(h, c*). We call a reason taxonomy-based when the ontology part of S(h*, c*) is at least as large as the behavioural part. To check that a reason is faithful, we delete h* from the profile, renormalise, and measure how far the score of c* falls. We compare this with the mean fall when up to five other history categories are deleted one at a time; a faithful reason should hurt more. With renormalisation the fall has a closed form,"), { keepNext: true }));
  add(EQ(9, sub("Δ", "h"), " = ", frac([sub("p", "u"), "(h)·(S(h,c*) − s̃)"], ["1 − ", sub("p", "u"), "(h)"]), ",   s̃ = ", sum("h", null, [sub("p", "u"), "(h)·S(h,c*)"]), ","));
  add(P(reg("which we also use to rank all history categories when whole explanations are compared (Section 5.6). Users whose history holds a single category are left out of this test, since deleting it leaves no profile; this removes one user in NYC-leisure and one in Tokyo-food.")));

  // ---------------- 4 Setup
  add(H1("4. Experimental Setup"));
  add(P(reg("We use the Foursquare check-ins collected by Yang et al. [@yang15] in New York and Tokyo between April 2012 and February 2013. The ontology is a public snapshot of the Foursquare venue-category hierarchy: 765 categories under ten top-level categories, at most four levels deep. More than 99.97% of the check-ins carry a category found in the hierarchy; the rest were dropped. We keep users with at least 30 check-ins. Besides the full data we use two sub-universes chosen before any experiment was run: food (the Food branch, which holds the cuisines of the Italian-to-Continental example) and leisure (Food, Nightlife Spot, Arts & Entertainment, and Outdoors & Recreation), the parts of the data closest to what a visitor does. An attractions universe was added later (Section 5.8). Table 3 gives the sizes. These are mostly residents’ check-ins rather than tourists’. We use them because they are large, public and come with a real ontology, and we return to this limitation in Section 7."),
    { lead: "Data and ontology. ", comment: "Biggest reviewer risk: these are mostly residents’ everyday check-ins, not tourist trips. The paper now says so openly here and in Limitations. The real fix is a small Ooty dataset (e.g. a survey of past trips); if you can get one, it should become the main experiment." }));
  add(caption(reg("Table 3. Data after filtering (* added after the main results)."), null, true));
  add(tableSizes());
  add(P(reg("Each user’s timeline is split by time. For tuning, the first 60% of a user’s check-ins form the history and the next 20% the targets; for testing, the first 80% form the history and the last 20% the targets. Co-visit counts and popularity come from history windows only, so no target leaks into a similarity. In the new-user experiment the users are split at random into fit (50%), validation (25%) and test (25%) groups. A test user is known only by the first m ∈ {3, 5, 10, 20} check-ins, the targets are the new categories among the next 20 check-ins, and co-visit and popularity statistics come from the fit group only."),
    { lead: "Protocol. ", before: 120 }));
  add(P(reg("Popularity; recency-weighted frequency of the user’s own categories; item-kNN with cosine similarity [@sarwar01]; SVD of the user–category matrix [@koren09]; taxonomy-augmented SVD (Tax-SVD), where each visited category also marks its ancestors before the SVD, in the spirit of [@ziegler04,@kanagal12]; co-visit only; Wu-Palmer; Lin; level weights only (no behaviour); Wu-Palmer + co-visit and Lin + co-visit as fixed blends; and an evidence-adaptive blend with a Wu-Palmer prior."),
    { lead: "Baselines. " }));
  add(P(reg("We report hit rate (HR@K), recall (R@K, which is sensitivity at K) and NDCG@K [@jarvelin02] for K = 10 and 20, with NDCG@10 as the main measure. We also give classification measures at K = 10, treating the ten recommended categories as positive predictions and all other unseen categories as negatives: precision TP/10, sensitivity TP/(TP + FN), specificity TN/(TN + FP), accuracy (TP + TN)/N{sub|c} and F1, where N{sub|c} is the number of unseen candidate categories. Methods are compared with paired Wilcoxon signed-rank tests on per-user scores [@wilcoxon45], with Holm correction [@holm79] within the family of comparisons stated with each table, and with 1,000-sample bootstrap confidence intervals for mean differences."),
    { lead: "Measures and statistics. " }));

  // ---------------- 5 Results
  add(H1("5. Results"));
  add(H2("5.1 Predicting new categories"));
  add(P(reg("Table 4 and Fig. 2 give NDCG@10 for every method and universe.")));
  add(P(reg("Wu-Palmer falls below popularity in all six universes, in Tokyo-all by a wide margin (0.143 against 0.212), and Lin is lower still in five of the six. When we tuned the level weights without any behaviour, the search put all the weight on level 3, which passes no similarity to new categories. The ranking then falls back to popularity, so the level-only and popularity columns are identical."),
    { lead: "Taxonomy similarity alone. " }));
  add(P(reg("Co-visit similarity beats popularity in every universe. SVD does so in three; it falls below popularity in both food universes and in Tokyo-leisure."), { lead: "Behaviour-only methods. " }));
  add(P(reg("HAOS-2 is the best method in NYC-food (0.354) and Tokyo-leisure (0.313) and within 0.008 of the best in the other four. The simple blends did not help: tuning set λ = 0 for Wu-Palmer + co-visit and Lin + co-visit in every universe, which turns both into co-visit only. Our first evidence-adaptive blend used Wu-Palmer as the prior and failed badly (NDCG@10 between 0.002 and 0.106). Wu-Palmer gives every pair of categories a similarity of at least 0.2, and for rare pairs that drowns the behavioural signal. Learning the prior’s level weights avoids this."),
    { lead: "HAOS-2 and the blends. " }));
  add(caption(reg("Table 4. NDCG@10 for new categories (best value per row in bold). Level only = learned level weights without behaviour."), null, true));
  add(tableMain());
  add(figure("figures/fig2_main.png", 600));
  add(caption(reg("Fig. 2. NDCG@10 for new categories in the six universes. Wu-Palmer is the original algorithm and HAOS-2 the improved one.")));

  add(H2("5.2 Statistical comparison"));
  add(P(reg("HAOS-2 beats Wu-Palmer in every universe, by 0.021 NDCG@10 in NYC-all up to 0.081 in Tokyo-all, with Holm-adjusted p ≤ 4.5 × 10{sup|−5} (Table 5). It does not beat the behaviour-only methods in the same way. The differences to co-visit only lie between −0.008 and +0.010, and only Tokyo-leisure reaches significance (+0.004, p = 0.012). Against SVD, HAOS-2 is 0.007 lower in NYC-all (p = 0.345) and 0.005 lower in Tokyo-all (p = 0.440). HAOS-2 and HAOS-1 cannot be told apart in five of the six universes. In short, HAOS brings taxonomy reasoning up to the level of behavioural methods but not past them.")));
  add(caption(reg("Table 5. Mean per-user differences in NDCG@10 (Holm-adjusted Wilcoxon p in parentheses; correction over the four comparisons in each universe). “Best CF” is the strongest of item-kNN, SVD and co-visit only."), null, true));
  add(tableStats());

  add(H2("5.3 Old versus improved algorithm in classification terms"));
  add(P(reg("Table 6 compares the original and the improved algorithm with classification measures. HAOS-2 is ahead of Wu-Palmer on every measure in every universe. Sensitivity rises by 0.03 to 0.10, most in Tokyo-all (from 0.179 to 0.278), and the per-user gains are significant in all six universes (Wilcoxon, Holm-adjusted over the six, p < 0.0001). Specificity and accuracy barely move. Across all methods they lie between 0.85 and 0.98, and the two algorithms differ by at most 0.002 in specificity. The reason is that a user has between 69 and 357 unseen categories on average and only a handful of targets, so nearly every category is a true negative whatever the method does. Sensitivity, precision and the ranking measures tell us more about this task."),
    { comment: "Maam’s outline asks for accuracy, sensitivity and specificity. They are now in the paper (Table 6), together with the reason why specificity and accuracy barely move in top-10 recommendation. Be ready to explain this point in the meeting." }));
  add(caption(reg("Table 6. Classification measures at K = 10 for the original (Wu-Palmer) and the improved (HAOS-2) algorithm."), null, true));
  add(tableConfusion());

  add(H2("5.4 How much of HAOS-2 is ontology?"));
  add(P(reg("Fig. 3 plots the learned level weights. Three facts matter when reading it: level 3 only matches a category with itself, level 2 links just two pairs, and in the food universe the top level links every pair, so it cannot change a ranking there. With that in mind, the tuned models kept very little of the hierarchy. The top level, on which Wu-Palmer relies for most pairs, received no weight in any HAOS-2 model. Level 1, which groups related sub-categories such as the kinds of Asian restaurant, was kept only in NYC-food (weight 0.125). In NYC-all, Tokyo-all, Tokyo-food and Tokyo-leisure the only taxonomy links HAOS-2 kept are the two level-2 pairs, and in NYC-leisure it kept none. HAOS-1 switched the taxonomy off entirely (λ = 0) in three universes and put all its weight on level 3 in Tokyo-food. Only three of the twelve tuned models give weight to a level that links more than a handful of pairs: HAOS-2 in NYC-food, and HAOS-1 in NYC-all (level 1, effective weight λv{sub|1} = 0.06) and in Tokyo-leisure (top level, 0.06)."),
    { comment: "Correction from the audit. The old draft said “the finest level carries the signal (weight ≥ 0.75)”. In fact the deepest level only matches a category with itself, so a big weight there means the taxonomy is mostly switched off. Fig. 3, this section, the abstract and the discussion now give the correct reading." }));
  add(figure("figures/fig3_levels.png", 600));
  add(caption(reg("Fig. 3. Learned level weights v for HAOS-2 (top) and HAOS-1 (bottom). Only the top level and level 1 can pass a preference to many other categories.")));
  add(P(reg("We then removed the taxonomy from HAOS-2, leaving only the level-3 term so that the prior passes nothing to other categories, and re-tuned κ, τ and β on the validation window. The difference is at most 0.005 NDCG@10 either way (Table 7). After Holm correction over the six universes, only NYC-all is significant (p = 0.016), and there the version without the taxonomy is 0.003 better. In NYC-food, the one universe where HAOS-2 kept level 1, the taxonomy adds 0.005 (raw p = 0.028, Holm-adjusted 0.14).")));
  add(P(reg("The Foursquare tree may simply be the wrong tree. To test this we built a hierarchy from behaviour by average-linkage clustering of co-visit similarity, using only the first 60% of each timeline. We cut it to give the same number of groups at levels 1 and 2 as the Foursquare tree and re-tuned HAOS-2 on top of it. It does no better (Table 7). The differences to HAOS-2 with the Foursquare tree lie between −0.005 and +0.003, and the only significant one (NYC-all, +0.003, Holm-adjusted p = 0.03 over twelve comparisons) appears where tuning switched the induced taxonomy off as well. The top level of the induced tree collapsed into a single group, because many category pairs have zero co-visit similarity and tie. In this test, a hierarchy learned from the co-visits added nothing to the co-visits themselves."),
    { comment: "The old draft quoted a result for a behaviour-induced hierarchy (+0.008 in NYC-all) that no script in the project folder could reproduce, and its numbers did not fit Table 4. It has been re-run properly (haos_audit.py) and the numbers here replace it." }));
  add(caption(reg("Table 7. NDCG@10 of HAOS-2 with the Foursquare tree, without the taxonomy, and with a hierarchy induced from co-visits (Holm-adjusted Wilcoxon p: over six universes for the ablation, over twelve comparisons for the induced tree)."), null, true));
  add(tableAblation());

  add(H2("5.5 New users"));
  add(P(reg("The ontology might matter more for new users, since there is little behaviour to go on. Tuning did keep more of it here: the HAOS-2 models gave level 1 a weight of 0.125 to 0.25 in seven of the eight settings, and the Tokyo models gave the top level 0.125 at m = 3, 10 and 20. This brought no consistent gain (Table 8, Fig. 4). Wu-Palmer stays below popularity at every m in Tokyo and for m ≤ 10 in New York, where the two tie at m = 20. HAOS-2 stays within 0.006 of co-visit only at every m, and the two differences that reach significance, both in Tokyo, point in opposite directions (+0.003 at m = 5 and −0.005 at m = 20).")));
  add(caption(reg("Table 8. NDCG@10 for new users known by their first m check-ins, and HAOS-2 against co-visit only (Holm-adjusted p; correction over HAOS-2 against popularity, Wu-Palmer, the best CF method and co-visit only at each m)."), null, true));
  add(tableCold());
  add(figure("figures/fig4_cold.png", 600));
  add(caption(reg("Fig. 4. NDCG@10 for new users known by their first m check-ins.")));

  add(H2("5.6 Are the reasons faithful?"));
  add(P(reg("Table 9 gives the checks on the “because you visit X” reasons from HAOS-2. For 82% to 91% of users, deleting the cited category lowers the score of the recommendation more than deleting another history category does, and for the median user the drop is 7 to 18 times larger. The cited reasons therefore do point at what drives the score. A single reason rarely decides the outcome, though: when it is deleted, the recommendation leaves the top ten for at most 4.8% of users. The reasons are also almost never ontological. The cited link rests mainly on the taxonomy for at most 1.2% of users, and the rest are behavioural links of the kind “people who go to X also go to Y”. A system that presented these reasons as paths in the hierarchy would be misreporting its own computation.")));
  add(P(reg("We also compared whole ranked explanations, that is, the user’s history categories ordered by their contribution to c*. Two rankings A and B are compared with truncated Rank-Biased Overlap [@webber10], normalised so that identical lists score 1:"), { keepNext: true }));
  add(EQ(10, "RBO@K(A,B) = ", frac("1 − p", ["1 − ", sup("p", "K")]), "·", sum("d=1", "K", [sup("p", "d−1"), "·", frac(sub("O", "d"), "d")])));
  add(P(reg("where O{sub|d} is the number of categories that the top d positions of A and B have in common. We use p = 0.9 and K = 5, over users with at least three history categories (at most one user fewer per universe than in the deletion test). The built-in ranking p{sub|u}(h)·S(h, c*) agrees well with the ranking by deletion effect (9): RBO is 0.69 to 0.74, against 0.08 to 0.26 for a random order. HAOS-2 explanations are nearly the same as those of co-visit only (RBO 0.94 to 0.98, with the same first reason for 92% to 98% of users) and clearly different from Wu-Palmer’s (0.61 to 0.68, and 51% to 66%). Adding the taxonomy barely changes why an item is recommended.")));
  add(caption(reg("Table 9. Checks on the reasons for HAOS-2’s top new-category recommendation. Ratio = drop in score when the cited reason is deleted, divided by the mean drop for other history categories (median over users)."), null, true));
  add(tableExplain());

  add(H2("5.7 Further checks"));
  add(P(reg("When repeat visits count (the all setting), tuning picks the identity similarity for HAOS-1 in NYC-all and Tokyo-all, where it equals recency-weighted frequency, and no method beats frequency by more than 0.010 NDCG@10 in any universe. For the third of users with the shortest histories, HAOS-2 differs from co-visit only by −0.004 to +0.008, none of it significant. When only the rarer half of categories counts as targets, every method scores close to zero (at most 0.05). Wu-Palmer is marginally above HAOS-2 there in five universes (for example 0.018 against 0.007 in NYC-food), a hint that the taxonomy keeps a little signal in the tail that HAOS, tuned on all targets, gives up.")));

  add(H2("5.8 Taxonomy-aware collaborative filtering and attraction categories (exploratory)"));
  add(P(reg("Gains have been reported for taxonomy-aware collaborative filtering [@ziegler04,@kanagal12], so after seeing the main results we added Tax-SVD and an attractions-only universe (Arts & Entertainment plus Outdoors & Recreation), the closest Foursquare analogue of sightseeing. Both additions are exploratory. Tax-SVD is above plain SVD in seven of eight universes, by up to 0.027, but none of these gains survives Holm correction over the 24 comparisons in Table 10b, and it is significantly worse in Tokyo-food (−0.009, p = 0.005). HAOS-2 is ahead of Tax-SVD in five universes, significantly in four (by 0.021 to 0.061), and significantly behind it in Tokyo-all (−0.010, p = 0.035). Against co-visit only, HAOS-2 is ahead in six of eight universes, but under this larger correction none of the differences is significant. The largest, in NYC-attractions (+0.019, p = 0.64), did not repeat in Tokyo-attractions (+0.001), and the Tokyo-leisure difference that was significant in Table 5 (p = 0.012) is not significant here (p = 0.11). The taxonomy’s gains are small and inconsistent in the factorization model as well as in HAOS.")));
  add(caption(reg("Table 10a. NDCG@10 for new categories with Tax-SVD and the attractions universe (* added after the main results; best value per row in bold)."), null, true));
  add(tableTax());
  add(caption(reg("Table 10b. Mean per-user differences in NDCG@10 (Holm-adjusted Wilcoxon p over all 24 comparisons)."), null, true));
  add(tableTax2());

  // ---------------- 6 Case study
  add(H1("6. Case Study: Ooty"));
  add(H2("6.1 An Ooty tourism ontology"));
  add(P(reg("We built a small ontology for Ooty in Turtle format, with 24 classes and 29 places that carry distance and rating attributes. Unlike the Foursquare tree it has intermediate concepts that group places the way a visitor might, for example Lake and Waterfall under WaterBody, and ItalianRestaurant and ContinentalRestaurant under EuropeanDining. The places’ attributes and all users in this case study are placeholders. We gave a simulated visitor a history of an Italian bistro, a lake and a rose garden, and ranked restaurants with a gradient-boosting model that uses ontology features and is explained with SHAP [@lundberg17]. It puts a second Italian bistro first (score 0.49), then two Continental restaurants (0.44 and 0.37), well ahead of South Indian (0.10) and North Indian (0.08) places. It explains the Continental choices as “Italian and Continental are both kinds of European dining (similarity 0.75)”. On the simulated visitors the ontology features raise Recall@5 from 0.533 to 0.646. The simulated choices are generated from the same ontology classes, however, so this shows only that the pipeline works. Whether the ontology fits real visitors has to be tested on real trips, for example from a survey of Ooty visitors."),
    { comment: "Placeholder places and simulated tourists. Keep the “demonstration” wording unless you collect real Ooty data. A reviewer will spot that the simulated gain is circular, so the text now says it first." }));
  add(H2("6.2 Capacity-aware re-ranking driven by the demand forecast (simulation)", "Simulation only. A reviewer may say this subsection is outside the paper’s main question; it can move to an appendix if you are short of space."));
  add(P(reg("A recommender that sends everyone to the best match can make crowding worse, a problem already studied for itinerary recommendation with queuing times [@lim17]. Since the wider system forecasts demand, the forecast can be used to discount places that are likely to be full. After t of the Â arrivals forecast for a day, the projected end-of-day occupancy of place c is C{sub|c} = load{sub|c}·(Â/t)/cap{sub|c} (the current load alone while t < 0.1Â). A relevance score U(u, c) is then re-ranked as"), { keepNext: true }));
  add(EQ(11, "score(u,c) = U(u,c)·(1 − λ·Φ(", sub("C", "c"), ")),"));
  add(EQ(null, "Φ(C) = 0,", T("   if "), ["C ≤ ", sub("C", "nom"), ";"]));
  add(EQ(12, "Φ(C) = ", frac("x", "1 + x"), ",  x = −ln", new docx.MathSquareBrackets({ children: A(frac("μ − C", ["μ − ", sub("C", "nom")])) }), ",", T("   if "), [sub("C", "nom"), " < C < μ;"]));
  add(EQ(null, "Φ(C) = 1,", T("   if "), "C ≥ μ,"));
  add(P(reg("with C{sub|nom} = 0.6 and μ = 0.85. Φ rises smoothly from 0 at C{sub|nom} to 1 at μ (for example Φ(0.75) = 0.48), so λ = 1 acts like a hard cut-off at μ with a soft start, and λ < 1 never removes a place entirely. The penalty has the usual log-barrier shape and we do not claim it as new. Because the Ooty data have no behaviour log, U is the mean Wu-Palmer similarity to the history multiplied by rating/5; in a deployment any relevance score, HAOS-2 included, could take its place.")));
  add(P(reg("Everything in this subsection is simulated with placeholder numbers. Daily arrivals are 3,000 times the month’s demand index; each simulated tourist has an eight-visit history drawn from the persona model of the case study; capacities are proportional to popularity and add up to 2,700 visitors a day, so in May they cover only 90% of arrivals. A tourist follows the first recommendation with probability 0.7 and otherwise chooses by popularity and own taste. Overflow is the number of visitors above capacity as a share of arrivals, and HR@3 is measured against the tourist’s held-out visits. We report means over 20 runs (standard deviations at most 0.018)."),
    { lead: "Setup. " }));
  add(P(reg("Without any capacity awareness, about 37% of May visitors and 33% of December visitors end up at a place that is already full (Table 11, Fig. 5). A hard cut-off at 100% brings overflow down to the unavoidable 10% in May, but HR@3 falls from 0.885 to 0.752. With the log-barrier, λ sets the trade-off. At λ = 0.5, overflow falls by 45% in May (0.368 to 0.204) and by 73% in December (0.330 to 0.088), while HR@3 drops by only 0.010 and 0.025. The log-barrier does not beat the hard cut-off at 100% on overflow, but it offers settings in between. The forecast matters too. If it is 20% too high, every place looks full early, the penalty stops separating places and overflow rises to 0.279 at λ = 0.5. If it is 20% too low, the penalty stays in its graded range (0.107). A real deployment would need a calibrated forecast and actual capacity figures for Nilgiris sites, which we do not have yet."),
    { lead: "Results. " }));
  add(caption(reg("Table 11. Capacity-aware re-ranking in the simulated Ooty case study (means over 20 runs; May 3,000 arrivals, December 2,550)."), null, true));
  add(tableCapacity());
  add(figure("figures/fig5_capacity.png", 600));
  add(caption(reg("Fig. 5. Overflow against HR@3 in the simulation (exact forecast). At λ = 1 the log-barrier lands close to the hard cut-off at 85%.")));

  // ---------------- 7 Discussion
  add(H1("7. Discussion"));
  add(P(reg("HAOS improves on Wu-Palmer for this task by leaning on behaviour. Once co-visits are available, the tuned models keep almost none of the curated hierarchy, removing what they keep changes little, and the reasons they give rest on behaviour. A hierarchy built from the co-visits does no better. We think this result is about the Foursquare tree and may not carry over to other ontologies. The tree is a catalogue of venue types. It is broad at the top, where the Food branch alone covers 87 of the 399 categories in the New York data, and most cuisines sit side by side directly under Food. HAOS-2 gave its top level no weight in any universe, and it has no node that would put Italian next to French, the pair with the strongest co-visit link in Table 2.")));
  add(P(reg("Anyone building an ontology-based tourism recommender should compare it with popularity and co-visit baselines, because without them the ontology’s share cannot be told apart from the behaviour it reflects. As for the ontology itself, we expect intermediate concepts that match how visitors choose, such as European dining or family-friendly attractions, to be more useful than a broad catalogue of types. The Ooty ontology was written that way, and co-visit statistics like those in Table 2 can suggest where such nodes belong. Whether they help on real Ooty data is still open. A system should also state the real basis of its explanations. The deletion test and the rank-agreement check are cheap to run, and here they showed that the reasons a hierarchy suggests are not the ones the model uses.")));
  add(P(reg("Most Foursquare check-ins describe everyday urban life rather than tourist trips, and the category hierarchy is an older public snapshot. The task is at category level, not place level. Each dataset has one chronological split, the tuning grids are coarse (level weights in steps of 1/8), and parameters were chosen on one validation window. We did not compare with deep next-POI models [@islam22]. The top level of the induced hierarchy collapsed into a single group, so that check says more about levels 1 and 2 than about the top level. Tax-SVD, the attractions universe, the ablation and the induced hierarchy were added after the main results and should be read as exploratory. SHAP was used only in the Ooty demonstration, and the whole Ooty case study, including the capacity penalty, uses placeholder data."),
    { lead: "Limitations. " }));

  // ---------------- 8 Conclusion
  add(H1("8. Conclusion"));
  add(P(reg("We proposed HAOS, a hybrid ontology similarity with learned level weights and an evidence-adaptive blend with co-visit statistics, and tested it on real check-ins from New York and Tokyo. It improves on Wu-Palmer: NDCG@10 for new categories rises by 0.021 to 0.081, and sensitivity rises in every universe. The results give little support to ontology reasoning itself, because the improvement comes from behaviour, the tuned models keep very little of the Foursquare hierarchy, and the reasons they give are almost all behavioural. If tourism systems are to explain themselves through an ontology, its intermediate concepts should match how visitors choose, and the explanations should be checked against what the model computes. We plan to test the Ooty ontology and the capacity penalty on surveyed visitor trips and real capacity data.")));

  // ---------------- Declarations
  add(H1("Declarations"));
  add(P(reg("The code, the result files behind the tables and figures, the Ooty ontology, and copies of the check-in data [@yang15] and the Foursquare category hierarchy are at https://github.com/shazamcodes64/haos-tourism-ontology. The check-in data were collected and first released by Yang et al. [@yang15]; please cite their paper when using them."),
    { lead: "Data and code availability. ", comment: "This link works only once the repository has been pushed and made public. Check it before you submit." }));
  add(P(reg("The authors used Claude (Anthropic) to help develop the method, to write and run the experiment code, to find and check references, and to draft and edit the text. The authors reviewed the content and take full responsibility for the publication."),
    { lead: "Declaration of generative AI use. ", comment: "This says what the tool actually did. The second sentence has to be true when you submit: go through the method, the numbers and the text yourselves first. Show this to maam, and check the journal’s AI policy, since some restrict AI-drafted text." }));
  add(P(reg("The authors declare no competing interests. [Confirm.]"), { lead: "Competing interests. " }));
  add(P(reg("This research received no external funding."), { lead: "Funding. " }));
  add(P(reg("Shazur Rahman: conceptualization, investigation, writing. Subhankar Biswal: software. Anousouya Devi: supervision."), { lead: "Author contributions. ", comment: "All three authors should agree to this line. Software should reflect what Subhankar has actually done on the code (writing, running, testing or maintaining it)." }));
}

// ------------------------------------------------------------------ assemble
build();
for (const t of TEXTS) collectCites(t);
PREPASS = false;
// rebuild with citation numbers known (runs() resolves them at construction time)
content.length = 0;
COMMENTS.length = 0;
TEXTS.length = 0;
build();

const refParas = [new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun("References")] })];
const order = Object.entries(CITE_NUM).sort((a, b) => a[1] - b[1]);
for (const [k, n] of order) {
  const text = REFS[k];
  const children = [new TextRun({ font: FONT, size: 19, text: `[${n}]\t${text}` })];
  refParas.push(new Paragraph({
    tabStops: [{ type: TabStopType.LEFT, position: 480 }], indent: { left: 480, hanging: 480 },
    spacing: { after: 50, line: 240 },
    children: k === "chitaliya25" ? wrapComment(children, "Volume and issue are taken from the DOI (isi.300507); check them against the PDF.") : children,
  }));
}
const unused = Object.keys(REFS).filter((k) => !(k in CITE_NUM));
if (unused.length) console.log("WARNING unused references:", unused.join(", "));

const doc = new Document({
  creator: "Shazur Rahman", title: "How Much Does the Ontology Help?",
  comments: { children: COMMENTS },
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 25, bold: true }, paragraph: { spacing: { before: 260, after: 110 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 23, bold: true, italics: true }, paragraph: { spacing: { before: 170, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 280 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ font: FONT, size: 18, children: [PageNumber.CURRENT] })] })] }) },
    children: [...content, ...refParas],
  }],
});
Packer.toBuffer(doc).then((b) => {
  fs.writeFileSync(process.env.OUT || "HAOS_paper_v4.docx", b);
  console.log("written;", order.length, "references,", COMMENTS.length, "comments");
});
