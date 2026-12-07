/**
 * Stage 1 - saliency-aware latent-delta compression with backlog-driven (AIMD) rate control.
 * Contact-salient frames keep more channels at higher precision; the global compression scale backs off
 * multiplicatively when the shared uplink queue builds up and recovers additively when it drains.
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

    schedule({ queue }) {
      return { batch: [queue[0].id] };
    },

    speculate({ chunk }) {
      return chunk[chunk.length - 1];
    },

    onDelivery() {},
  };
}
