/**
 * 2027 venue deadlines + AoE-aware countdown.
 * "AoE" (Anywhere on Earth) = UTC-12, so a deadline dated D ends at D 23:59:59 UTC-12 = (D+1) 11:59:59 UTC.
 *
 * Provenance: ICML 2027 / ICDCS 2027 abstract & full-paper dates were corroborated by a web search on 2026-12-07
 * (icml.cc / icdcs.org) and match the upstream thread. The OpenReview-registration date comes ONLY from the upstream
 * thread and is NOT independently verified. Always re-check the official CFP before relying on a date.
 */
export const VENUES = {
  acl2027: {
    id: 'acl2027',
    name: 'ACL 2027 (via Jan ARR)',
    fullName: '65th Annual Meeting of the Association for Computational Linguistics (Kyoto, Japan)',
    location: 'Kyoto, Japan (2027-08-17 ~ 08-22)',
    track: 'Multimodality & Language Grounding to Vision, Robotics and Beyond',
    site: 'https://2027.aclweb.org / https://aclrollingreview.org',
    milestones: [
      { id: 'arr_jan', label: 'ARR 2027-01 全文投稿截止', date: '2027-01-04', verified: 'web-search 2026-12-08 (aclweb.org / ARR)' },
      { id: 'commit', label: 'ACL 2027 Commit 绑定截止', date: '2027-03-15', verified: 'web-search 2026-12-08 (aclweb.org)' },
    ],
    aiPolicy: 'ACL / ARR 政策：须走 ARR 滚动评审并在 Limitations 与 Responsible NLP Checklist 中如实披露计算预算、局限与 AI 辅助工具范围。',
  },
  icdcs2027: {
    id: 'icdcs2027',
    name: 'IEEE ICDCS 2027',
    fullName: '47th IEEE International Conference on Distributed Computing Systems',
    location: 'Melbourne, Australia (2027-07-05 ~ 07-08)',
    track: 'icdcs2027-edge-cloud-wam',
    site: 'https://icdcs.org',
    milestones: [
      { id: 'abstract', label: '摘要 / 注册截止', date: '2027-01-06', verified: 'web-search 2026-12-07' },
      { id: 'full', label: '全文截止', date: '2027-01-13', verified: 'web-search 2026-12-07' },
    ],
    aiPolicy: 'IEEE 出版政策：AI 生成内容应在 Acknowledgments 中披露（请对照 ICDCS 2027 官方作者须知核对措辞）。',
  },
  icml2027: {
    id: 'icml2027',
    name: 'ICML 2027',
    fullName: 'International Conference on Machine Learning 2027',
    location: 'TBD',
    track: 'icml2027-streaming-wam-inference',
    site: 'https://icml.cc',
    milestones: [
      { id: 'openreview', label: 'OpenReview 注册（无机构邮箱作者）', date: '2026-12-31', verified: 'upstream-thread-only (unverified)' },
      { id: 'abstract', label: '摘要截止', date: '2027-01-14', verified: 'web-search 2026-12-07' },
      { id: 'full', label: '全文截止', date: '2027-01-22', verified: 'web-search 2026-12-07' },
    ],
    aiPolicy: 'ICML 2027：需在 References 之前设置无编号 “AI Disclosure Statement” 章节，不计入 8 页正文限制（请对照官方 CFP 核对）。',
  },
};

/** End instant (UTC ms) of an AoE calendar date. */
export function aoeDeadlineMs(dateStr) {
  const [y, m, d] = dateStr.split('-').map(Number);
  return Date.UTC(y, m - 1, d, 23, 59, 59) + 12 * 3600 * 1000;
}

export function countdown(now = new Date()) {
  const t = now.getTime();
  const out = [];
  for (const v of Object.values(VENUES)) {
    const milestones = v.milestones.map((ms) => {
      const end = aoeDeadlineMs(ms.date);
      const remainingMs = end - t;
      const days = Math.floor(Math.abs(remainingMs) / 86400000);
      const hours = Math.floor((Math.abs(remainingMs) % 86400000) / 3600000);
      let urgency = 'ok';
      if (remainingMs < 0) urgency = 'passed';
      else if (remainingMs < 7 * 86400000) urgency = 'critical';
      else if (remainingMs < 21 * 86400000) urgency = 'soon';
      return {
        ...ms,
        endUtc: new Date(end).toISOString(),
        remainingMs,
        days: remainingMs < 0 ? -days : days,
        hours,
        urgency,
      };
    });
    out.push({ ...v, milestones });
  }
  const next = out
    .flatMap((v) => v.milestones.map((m) => ({ venue: v.name, ...m })))
    .filter((m) => m.remainingMs >= 0)
    .sort((a, b) => a.remainingMs - b.remainingMs)[0] || null;
  return { now: now.toISOString(), venues: out, next };
}
