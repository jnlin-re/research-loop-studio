/**
 * IMMUTABLE NETWORK / WORKLOAD TRACES (do not edit during AutoResearch runs).
 * Synthetic but realistic-shaped traces: stable LAN, jittery WAN with handover blackouts,
 * bandwidth collapse with loss burst, and a 6-arm contact burst on a shared uplink.
 * Time is in seconds, bandwidth in Mbps, delays in ms.
 */
export const DURATION_S = 8;
export const PLAN_HZ = 30;
export const RAW_BYTES = 98304; // one fp16 latent delta frame (96 KB) with no compression

export const TRACES = [
  {
    id: 'lan-stable-2arm',
    robots: 2, seed: 11,
    bw: () => 300, rttMs: () => 3, jitterSigmaMs: 1, spikeProb: 0, loss: () => 0.001,
    blackouts: [], contactEvents: [2.5, 6.0],
  },
  {
    id: 'wan-jitter-3arm',
    robots: 3, seed: 22,
    bw: (t) => 60 + 20 * Math.sin(2 * Math.PI * t / 5), rttMs: () => 40, jitterSigmaMs: 8,
    spikeProb: 0.03, spikeMeanMs: 70, loss: () => 0.008,
    blackouts: [[3.2, 3.65]], contactEvents: [1.5, 4.5, 6.8],
  },
  {
    id: 'bw-collapse-3arm',
    robots: 3, seed: 33,
    bw: (t) => (t >= 3 && t < 5 ? 6 : 100), rttMs: () => 25, jitterSigmaMs: 5, spikeProb: 0.01, spikeMeanMs: 50,
    loss: (t) => (t >= 3 && t < 5 ? 0.06 : 0.004),
    blackouts: [[5.6, 6.2]], contactEvents: [3.8, 6.8],
  },
  {
    id: 'multi-arm-burst-6arm',
    robots: 6, seed: 44,
    bw: () => 120, rttMs: () => 20, jitterSigmaMs: 4, spikeProb: 0.01, spikeMeanMs: 40, loss: () => 0.005,
    blackouts: [], contactEvents: [2.0, 5.0],
  },
];
