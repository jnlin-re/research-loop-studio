/**
 * Stage 6 - tail-latency control: shed requests earlier once they are 80 ms past their deadline (instead of 150 ms)
 * and start AIMD back-off when the uplink queue exceeds 8 ms (instead of 15 ms). Found by a small grid around stage 5.
 * Stage 5 - jitter-aware speculative action rollout: when the plan chunk is exhausted (link outage / handover),
 * extrapolate along a least-squares slope of the last 5 chunk samples with exponential damping, so the edge
 * keeps moving plausibly for a few hundred ms and then converges to a hold instead of drifting away.
 * Stage 2 - deadline-aware multi-robot batch scheduler on top of stage-1 compression.
 * Earliest-deadline-first dynamic batching with per-robot request coalescing (superseded frames are dropped) and
 * hopeless-request shedding, so one shared cloud GPU serves many arms without an ever-growing FIFO backlog.
 */
export const CONFIG = {
  keepBase: 0.35,
  bitsBase: 6,
  keepSalient: 0.7,
  bitsSalient: 8,
  salientThreshold: 0.5,
  backlogHighMs: 8,
  backoff: 0.8,
  recover: 1.04,
  minScale: 0.25,
  staleDropMs: 80,
  slopeWindow: 5,
  dampingS: 0.25,
};

export function createScheduler() {
  let scale = 1.0;

  return {
    encode({ saliency, link }) {
      if (link.uplinkBacklogMs > CONFIG.backlogHighMs) scale = Math.max(CONFIG.minScale, scale * CONFIG.backoff);
      else scale = Math.min(1, scale * CONFIG.recover);
      const salient = saliency > CONFIG.salientThreshold;
      if (salient) {
        // protect contact-critical frames: only mild back-off
        return { keepRatio: CONFIG.keepSalient * Math.pow(scale, 0.3), bits: CONFIG.bitsSalient };
      }
      return {
        keepRatio: CONFIG.keepBase * scale,
        bits: Math.max(3, Math.round(CONFIG.bitsBase * (0.5 + 0.5 * scale))),
      };
    },

    schedule({ now, queue, serviceMs, maxBatch }) {
      // Coalesce: only the newest request per robot is worth serving; older ones are superseded.
      const newest = new Map();
      for (const q of queue) {
        const cur = newest.get(q.robotId);
        if (!cur || q.obsT > cur.obsT) newest.set(q.robotId, q);
      }
      const drop = queue.filter((q) => newest.get(q.robotId) !== q).map((q) => q.id);
      // Earliest-deadline-first; discard requests that can no longer be useful even if launched right now.
      const live = [];
      for (const q of [...newest.values()].sort((a, b) => a.deadlineT - b.deadlineT)) {
        if (now + serviceMs(1) > q.deadlineT + CONFIG.staleDropMs) drop.push(q.id);
        else live.push(q);
      }
      return { batch: live.slice(0, maxBatch).map((q) => q.id), drop };
    },

    speculate({ chunk, tauMs, planDtMs }) {
      const n = Math.min(CONFIG.slopeWindow, chunk.length);
      const ys = chunk.slice(chunk.length - n);
      const xm = (n - 1) / 2;
      const ym = ys.reduce((s, v) => s + v, 0) / n;
      let num = 0;
      let den = 0;
      for (let i = 0; i < n; i++) {
        num += (i - xm) * (ys[i] - ym);
        den += (i - xm) * (i - xm);
      }
      const slopePerS = den > 0 ? num / den / (planDtMs / 1000) : 0;
      const extraS = Math.max(0, tauMs - (chunk.length - 1) * planDtMs) / 1000;
      return chunk[chunk.length - 1] + slopePerS * CONFIG.dampingS * (1 - Math.exp(-extraS / CONFIG.dampingS));
    },

    onDelivery() {},
  };
}
