/**
 * Stage 3 - jitter-aware speculative rollout: the edge keeps a 4-slot ring buffer of recent plan tails per robot
 * and extrapolates from the last two entries when the cloud plan is late.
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
  backlogHighMs: 15,
  backoff: 0.8,
  recover: 1.04,
  minScale: 0.25,
  staleDropMs: 150,
  extrapolationMs: 40,
};

export function createScheduler() {
  let scale = 1.0;
  const rings = new Map();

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

    speculate({ robotId, t, chunk }) {
      if (!rings.has(robotId)) rings.set(robotId, { slots: new Array(4), head: 0 });
      const ring = rings.get(robotId);
      ring.slots[ring.head % 4] = { q: chunk[chunk.length - 1], t };
      ring.head += 1;
      const last = ring.slots[(ring.head - 1) % 4];
      const prev = ring.slots[(ring.head - 2) % 4];
      const velocity = (last.q - prev.q) / Math.max(1, last.t - prev.t);
      return last.q + velocity * CONFIG.extrapolationMs;
    },

    onDelivery() {},
  };
}
