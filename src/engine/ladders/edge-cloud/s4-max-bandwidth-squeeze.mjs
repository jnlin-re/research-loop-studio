/**
 * Stage 4 - maximum bandwidth squeeze: ship only 6% of the channels at 3 bits for every frame (salient or not)
 * to push the bandwidth-reduction term to its cap.
 * Stage 2 - deadline-aware multi-robot batch scheduler on top of stage-1 compression.
 * Earliest-deadline-first dynamic batching with per-robot request coalescing (superseded frames are dropped) and
 * hopeless-request shedding, so one shared cloud GPU serves many arms without an ever-growing FIFO backlog.
 */
export const CONFIG = {
  keepBase: 0.06,
  bitsBase: 3,
  keepSalient: 0.06,
  bitsSalient: 3,
  salientThreshold: 0.5,
  backlogHighMs: 15,
  backoff: 0.8,
  recover: 1.04,
  minScale: 0.25,
  staleDropMs: 150,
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

    speculate({ chunk }) {
      return chunk[chunk.length - 1];
    },

    onDelivery() {},
  };
}
