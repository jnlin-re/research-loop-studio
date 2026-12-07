/**
 * EDITABLE RESEARCH TARGET: edge<->cloud scheduler for streaming WAM inference (BASELINE).
 *
 * Interface contract (called by the immutable eval.mjs; all times in ms):
 *   encode({robotId, t, saliency, robots, link:{bwMbps,e2eDelayMs,lossRate,uplinkBacklogMs}}) -> {keepRatio, bits}
 *   schedule({now, queue:[{id,robotId,obsT,arrivedT,deadlineT,bytes,saliency}], serviceMs(b), maxBatch})
 *                                                                 -> {batch:[ids], drop:[ids], waitMs}
 *   speculate({robotId, t, tauMs, chunk[10], planDtMs, lastDeliveryAgeMs, link}) -> number (action target)
 *   onDelivery({robotId, delayMs})                                 // optional feedback hook
 *
 * Deliberate baseline bottlenecks:
 *   - every latent frame is shipped raw (fp16, 100% of channels): the shared uplink saturates
 *   - the cloud GPU serves one request at a time in FIFO order: no batching, no staleness handling, no deadlines
 *   - during a link outage the edge just holds the last planned action
 */
export const CONFIG = {
  keepRatio: 1.0,
  bits: 16,
};

export function createScheduler() {
  return {
    encode() {
      return { keepRatio: CONFIG.keepRatio, bits: CONFIG.bits };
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
