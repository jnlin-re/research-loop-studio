/**
 * BibTeX parser + "ghost citation" verifier.
 *
 * Online: arXiv id -> arXiv API, DOI -> Crossref, otherwise title search on Crossref + arXiv.
 *   verified   : an authoritative record exists AND title (>=0.85 token Jaccard) and first author agree
 *   mismatch   : an identifier resolves but title/author disagree  (classic mis-attributed / fabricated citation)
 *   not_found  : identifier or title lookup found nothing close
 *   unverified : network unavailable -> only format/hallucination heuristics were applied
 *   suspicious : offline, but heuristics already found a hard red flag (impossible arXiv id, malformed DOI, future year ...)
 * A "verified" status means the cited record exists and matches; it does NOT prove the paper supports the claim you make.
 */

// ---------------------------------------------------------------- parsing
export function parseBibtex(text) {
  const entries = [];
  const re = /@(\w+)\s*\{\s*([^,\s]+)\s*,/g;
  let m;
  while ((m = re.exec(text))) {
    const type = m[1].toLowerCase();
    if (['comment', 'string', 'preamble'].includes(type)) continue;
    const start = re.lastIndex;
    let depth = 1;
    let i = start;
    for (; i < text.length && depth > 0; i++) {
      if (text[i] === '{') depth++;
      else if (text[i] === '}') depth--;
    }
    entries.push({ type, key: m[2], fields: parseFields(text.slice(start, i - 1)), raw: text.slice(m.index, i) });
    re.lastIndex = i;
  }
  return entries;
}

function parseFields(body) {
  const fields = {};
  let i = 0;
  const n = body.length;
  while (i < n) {
    while (i < n && /[\s,]/.test(body[i])) i++;
    if (body[i] === '%') { while (i < n && body[i] !== '\n') i++; continue; } // BibTeX line comment
    const nameMatch = /^[A-Za-z][\w-]*/.exec(body.slice(i));
    if (!nameMatch) break;
    const name = nameMatch[0].toLowerCase();
    i += name.length;
    while (i < n && /\s/.test(body[i])) i++;
    if (body[i] !== '=') continue;
    i++;
    while (i < n && /\s/.test(body[i])) i++;
    let value = '';
    if (body[i] === '{') {
      let depth = 1;
      i++;
      const s = i;
      for (; i < n && depth > 0; i++) {
        if (body[i] === '{') depth++;
        else if (body[i] === '}') depth--;
      }
      value = body.slice(s, i - 1);
    } else if (body[i] === '"') {
      i++;
      const s = i;
      let depth = 0;
      for (; i < n; i++) {
        if (body[i] === '{') depth++;
        else if (body[i] === '}') depth--;
        else if (body[i] === '"' && depth === 0) break;
      }
      value = body.slice(s, i);
      i++;
    } else {
      const s = i;
      while (i < n && body[i] !== ',') i++;
      value = body.slice(s, i);
    }
    fields[name] = value.replace(/\s+/g, ' ').trim();
  }
  return fields;
}

// ---------------------------------------------------------------- helpers
const STOP = new Set(['a', 'an', 'the', 'of', 'for', 'and', 'in', 'on', 'with', 'to', 'via', 'using', 'by', 'at', 'from', 'is', 'are']);

export function normTitle(t = '') {
  return t
    .replace(/\\[a-zA-Z]+\s*/g, ' ')
    .replace(/[{}$\\]/g, '')
    .normalize('NFKD')
    .replace(/[\u0300-\u036f]/g, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, ' ')
    .trim();
}

export function titleSimilarity(a, b) {
  const ta = new Set(normTitle(a).split(' ').filter((w) => w && !STOP.has(w)));
  const tb = new Set(normTitle(b).split(' ').filter((w) => w && !STOP.has(w)));
  if (!ta.size || !tb.size) return 0;
  let inter = 0;
  for (const w of ta) if (tb.has(w)) inter++;
  return inter / (ta.size + tb.size - inter);
}

function asciiLower(s = '') {
  return s.normalize('NFKD').replace(/[\u0300-\u036f]/g, '').toLowerCase().replace(/[{}\\'"`^~]/g, '');
}

export function authorList(field = '') {
  return field.split(/\s+and\s+/i).map((s) => s.trim()).filter(Boolean);
}

export function surnameOf(author = '') {
  const a = asciiLower(author);
  if (a.includes(',')) return a.split(',')[0].trim().split(/\s+/).pop();
  return a.trim().split(/\s+/).pop();
}

function arxivIdOf(fields) {
  const cand = [fields.eprint, fields.arxiv, fields.arxivid, fields.url, fields.journal, fields.note, fields.howpublished]
    .filter(Boolean)
    .join(' ');
  const m = /(?:arxiv[:./\s]*|abs\/|pdf\/)?(\d{4}\.\d{4,5})(?:v\d+)?/i.exec(cand) || /(?:arxiv[:/ ]+)([a-z-]+(?:\.[A-Z]{2})?\/\d{7})/i.exec(cand);
  return m ? m[1] : null;
}

function doiOf(fields) {
  const cand = fields.doi || (/doi\.org\/(10\.\S+)/i.exec(fields.url || '') || [])[1] || '';
  return cand ? cand.replace(/^https?:\/\/(dx\.)?doi\.org\//i, '').trim() : null;
}

/** Offline hallucination heuristics. Each returns {severity:'hard'|'soft', msg}. */
export function heuristicFlags(entry, now = new Date()) {
  const f = entry.fields;
  const flags = [];
  const year = Number(f.year);
  const thisYear = now.getUTCFullYear();
  if (!f.title) flags.push({ severity: 'hard', msg: '缺少 title' });
  if (!f.author) flags.push({ severity: 'hard', msg: '缺少 author' });
  if (!f.year) flags.push({ severity: 'soft', msg: '缺少 year' });
  else if (!Number.isFinite(year) || year < 1950 || year > thisYear + 1) flags.push({ severity: 'hard', msg: `年份异常: ${f.year}` });
  if (f.author && /\bet\s+al\.?/i.test(f.author)) flags.push({ severity: 'soft', msg: 'author 字段含 "et al."（应列出完整作者）' });
  if (f.author && /\b(unknown|anonymous|n\/a|tbd)\b/i.test(f.author)) flags.push({ severity: 'hard', msg: 'author 为占位符' });
  if (f.title && /(lorem ipsum|placeholder|todo|xxx|untitled)/i.test(f.title)) flags.push({ severity: 'hard', msg: 'title 看起来是占位文本' });
  const arxiv = arxivIdOf(f);
  if (arxiv && /^\d{4}\./.test(arxiv)) {
    const yy = Number(arxiv.slice(0, 2));
    const mm = Number(arxiv.slice(2, 4));
    const curYY = thisYear % 100;
    if (mm < 1 || mm > 12) flags.push({ severity: 'hard', msg: `arXiv 编号月份无效: ${arxiv}` });
    if (yy > curYY + 1) flags.push({ severity: 'hard', msg: `arXiv 编号来自未来: ${arxiv}` });
    if (Number.isFinite(year) && year >= 2000 && yy + 2000 > year + 1) flags.push({ severity: 'soft', msg: `arXiv 编号年份(${2000 + yy})晚于条目年份(${year})` });
  }
  const doi = doiOf(f);
  if (doi && !/^10\.\d{4,9}\/\S+$/.test(doi)) flags.push({ severity: 'hard', msg: `DOI 格式无效: ${doi}` });
  if (!arxiv && !doi && !f.url && !['book', 'techreport', 'misc'].includes(entry.type)) {
    flags.push({ severity: 'soft', msg: '没有 DOI / arXiv / URL 标识符，无法自动核验' });
  }
  return flags;
}

// ---------------------------------------------------------------- network
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function fetchText(url, { fetchImpl, timeoutMs }) {
  for (let attempt = 1; ; attempt++) {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), timeoutMs);
    try {
      const res = await fetchImpl(url, { signal: ctl.signal, headers: { 'User-Agent': 'AutoResearchLoopStudio/1.0 (bib-verifier; mailto:none@example.invalid)' } });
      if (res.status === 404) return { status: 404, text: '' };
      if ((res.status === 429 || res.status === 503) && attempt < 4) {
        await sleep(900 * attempt); // polite back-off for rate-limited public APIs
        continue;
      }
      if (!res.ok) throw new Error(`HTTP ${res.status} for ${new URL(url).hostname}`);
      return { status: res.status, text: await res.text() };
    } finally {
      clearTimeout(timer);
    }
  }
}

async function lookupArxivId(id, opts) {
  const r = await fetchText(`https://export.arxiv.org/api/query?id_list=${encodeURIComponent(id)}&max_results=1`, opts);
  if (r.status === 404) return null;
  const entry = /<entry>([\s\S]*?)<\/entry>/.exec(r.text)?.[1];
  if (!entry) return null;
  const title = (/<title>([\s\S]*?)<\/title>/.exec(entry)?.[1] || '').replace(/\s+/g, ' ').trim();
  if (!title || /^error$/i.test(title)) return null;
  const authors = [...entry.matchAll(/<name>([\s\S]*?)<\/name>/g)].map((m) => m[1].trim());
  const year = Number(/<published>(\d{4})/.exec(entry)?.[1]);
  return { source: 'arXiv', title, authors, year, url: `https://arxiv.org/abs/${id}` };
}

async function lookupArxivTitle(title, opts) {
  const q = encodeURIComponent(`ti:"${normTitle(title)}"`);
  const r = await fetchText(`https://export.arxiv.org/api/query?search_query=${q}&max_results=3`, opts);
  const out = [];
  for (const m of r.text.matchAll(/<entry>([\s\S]*?)<\/entry>/g)) {
    const e = m[1];
    out.push({
      source: 'arXiv',
      title: (/<title>([\s\S]*?)<\/title>/.exec(e)?.[1] || '').replace(/\s+/g, ' ').trim(),
      authors: [...e.matchAll(/<name>([\s\S]*?)<\/name>/g)].map((x) => x[1].trim()),
      year: Number(/<published>(\d{4})/.exec(e)?.[1]),
      url: /<id>([\s\S]*?)<\/id>/.exec(e)?.[1]?.trim(),
    });
  }
  return out;
}

function crossrefRecord(msg) {
  return {
    source: 'Crossref',
    title: [(msg.title && msg.title[0]) || '', (msg.subtitle && msg.subtitle[0]) || ''].filter(Boolean).join(': '),
    shortTitle: (msg.title && msg.title[0]) || '',
    authors: (msg.author || []).map((a) => `${a.family || ''}${a.given ? ', ' + a.given : ''}`),
    year: msg.issued?.['date-parts']?.[0]?.[0] ?? msg.created?.['date-parts']?.[0]?.[0],
    url: msg.URL,
  };
}

async function lookupDoi(doi, opts) {
  const r = await fetchText(`https://api.crossref.org/works/${encodeURIComponent(doi)}`, opts);
  if (r.status === 404) return null;
  return crossrefRecord(JSON.parse(r.text).message);
}

async function lookupCrossrefTitle(title, opts) {
  const r = await fetchText(`https://api.crossref.org/works?query.bibliographic=${encodeURIComponent(title)}&rows=3`, opts);
  return (JSON.parse(r.text).message?.items || []).map(crossrefRecord);
}

function compare(entry, rec) {
  let titleSim = titleSimilarity(entry.fields.title || '', rec.title || '');
  const bibN = normTitle(entry.fields.title || '');
  for (const t of [rec.title, rec.shortTitle]) {
    const recN = normTitle(t || '');
    // publishers sometimes register only the title part before the colon; accept it as the leading part of the bib title
    if (recN.length >= 8 && bibN.startsWith(recN)) titleSim = Math.max(titleSim, 0.9);
  }
  const bibFirst = authorList(entry.fields.author || '')[0];
  const wantSur = bibFirst ? surnameOf(bibFirst) : null;
  const authorOk = !wantSur || rec.authors.some((a) => asciiLower(a).includes(wantSur));
  return { titleSim, authorOk };
}

// ---------------------------------------------------------------- verification
export async function verifyEntry(entry, { offline = false, fetchImpl = globalThis.fetch, timeoutMs = 9000, now = new Date() } = {}) {
  const f = entry.fields;
  const flags = heuristicFlags(entry, now);
  const hard = flags.filter((x) => x.severity === 'hard');
  const result = {
    key: entry.key,
    type: entry.type,
    title: f.title || '',
    status: 'unverified',
    matched: null,
    titleSimilarity: null,
    issues: flags.map((x) => `${x.severity === 'hard' ? '✗' : '!'} ${x.msg}`),
  };

  if (offline || typeof fetchImpl !== 'function') {
    result.status = hard.length ? 'suspicious' : 'unverified';
    result.issues.push('离线模式：未联网核验，仅做了格式/幻觉特征检查');
    return result;
  }

  const opts = { fetchImpl, timeoutMs };
  const arxiv = arxivIdOf(f);
  const doi = doiOf(f);
  try {
    let rec = null;
    let via = null;
    if (arxiv) {
      rec = await lookupArxivId(arxiv, opts);
      via = `arXiv:${arxiv}`;
      if (!rec) {
        result.status = 'not_found';
        result.issues.push(`✗ arXiv 上不存在编号 ${arxiv}（疑似编造或编号错误）`);
        return result;
      }
    } else if (doi) {
      rec = await lookupDoi(doi, opts);
      via = `DOI:${doi}`;
      if (!rec) {
        result.status = 'not_found';
        result.issues.push(`✗ Crossref 上不存在 DOI ${doi}（疑似编造或 DOI 错误）`);
        return result;
      }
    } else if (f.title) {
      const [ax, cr] = await Promise.allSettled([lookupArxivTitle(f.title, opts), lookupCrossrefTitle(f.title, opts)]);
      const cands = [...(ax.status === 'fulfilled' ? ax.value : []), ...(cr.status === 'fulfilled' ? cr.value : [])];
      if (ax.status === 'rejected' && cr.status === 'rejected') throw ax.reason;
      cands.sort((a, b) => titleSimilarity(f.title, b.title) - titleSimilarity(f.title, a.title));
      rec = cands[0] || null;
      via = 'title-search';
      if (!rec || titleSimilarity(f.title, rec.title) < 0.6) {
        result.status = 'not_found';
        result.issues.push('✗ 按标题在 arXiv / Crossref 均未找到足够相近的论文（疑似幽灵文献）');
        if (rec) result.matched = rec;
        return result;
      }
    } else {
      return result;
    }
    const { titleSim, authorOk } = compare(entry, rec);
    result.matched = { ...rec, via };
    result.titleSimilarity = Number(titleSim.toFixed(3));
    if (titleSim >= 0.85 && authorOk) {
      result.status = 'verified';
    } else {
      result.status = 'mismatch';
      if (titleSim < 0.85) result.issues.push(`✗ 标题与权威记录不一致（相似度 ${titleSim.toFixed(2)}）: 权威标题 = "${rec.title}"`);
      if (!authorOk) result.issues.push(`✗ 第一作者与权威记录不一致: 权威作者 = ${rec.authors.slice(0, 3).join('; ')}`);
    }
    if (rec.year && Number(f.year) && Math.abs(rec.year - Number(f.year)) > 1) {
      result.issues.push(`! 年份差异: bib=${f.year}, 权威=${rec.year}`);
    }
  } catch (err) {
    result.status = hard.length ? 'suspicious' : 'unverified';
    result.issues.push(`网络核验失败 (${err.message})，已降级为离线启发式结果`);
  }
  return result;
}

export async function verifyBibtex(text, opts = {}) {
  const entries = parseBibtex(text);
  const results = [];
  const concurrency = opts.concurrency || 2;
  for (let i = 0; i < entries.length; i += concurrency) {
    results.push(...(await Promise.all(entries.slice(i, i + concurrency).map((e) => verifyEntry(e, opts)))));
  }
  // duplicate detection (same normalised title or key)
  const seen = new Map();
  results.forEach((r, idx) => {
    const k = normTitle(r.title);
    if (!k) return;
    if (seen.has(k)) {
      r.issues.push(`! 与条目 ${results[seen.get(k)].key} 标题重复`);
    } else seen.set(k, idx);
  });
  const counts = { total: results.length, verified: 0, mismatch: 0, not_found: 0, unverified: 0, suspicious: 0 };
  for (const r of results) counts[r.status] = (counts[r.status] || 0) + 1;
  return {
    offline: Boolean(opts.offline),
    counts,
    ok: counts.mismatch + counts.not_found + counts.suspicious === 0,
    results,
  };
}


