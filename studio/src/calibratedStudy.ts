/**
 * The recorded six-policy calibrated held-out study, transcribed from
 * docs/thesis/calibrated-results.md. This is the ONLY place the studio holds
 * scheduler performance numbers, and tests/calibrated-study.test.ts re-parses
 * the thesis document to prove the transcription matches.
 *
 * Aggregate research results from the recorded dataset — never timings for an
 * individual interactive run.
 */

export const provenance = {
  document: "docs/thesis/calibrated-results.md",
  dataset: "results/publication/calibrated/evaluation-1783953971892665000",
  policies_measured: 6,
  note:
    "HEFT and CPOP are implemented in the compiler with unit tests, but no " +
    "eight-policy measured dataset exists yet. Quoting them here would violate " +
    "the documentation truth policy.",
} as const;

export type PolicyResult = {
  policy: string;
  meanRegret: number;
  medianRegret: number;
  worstRegret: number;
  oracleWins: number;
  wrongDevice: number;
};

/** Ordered as in the thesis table (best mean regret first). */
export const calibratedResults: PolicyResult[] = [
  { policy: "Threshold", meanRegret: 1.029, medianRegret: 1.006, worstRegret: 1.239, oracleWins: 7, wrongDevice: 0 },
  { policy: "Guarded-cost", meanRegret: 1.04, medianRegret: 1.021, worstRegret: 1.445, oracleWins: 4, wrongDevice: 1 },
  { policy: "Locality-aware", meanRegret: 1.044, medianRegret: 1.018, worstRegret: 1.222, oracleWins: 4, wrongDevice: 0 },
  { policy: "CPU-only", meanRegret: 1.052, medianRegret: 1.019, worstRegret: 1.501, oracleWins: 3, wrongDevice: 1 },
  { policy: "Cost-based", meanRegret: 1.055, medianRegret: 1.028, worstRegret: 1.389, oracleWins: 3, wrongDevice: 0 },
  { policy: "GPU-only", meanRegret: 29.136, medianRegret: 9.531, worstRegret: 135.137, oracleWins: 1, wrongDevice: 15 },
];

/** Policies implemented in the compiler but absent from the recorded dataset. */
export const unmeasuredPolicies = ["HEFT", "CPOP"] as const;
