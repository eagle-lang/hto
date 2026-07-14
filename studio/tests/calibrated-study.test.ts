/**
 * Provenance guard: the studio may only show scheduler numbers that match the
 * thesis document, which itself names its recorded dataset. If the thesis
 * table changes (e.g. a new eight-policy study is accepted), this test fails
 * until src/calibratedStudy.ts is retranscribed — and the server's recorded-
 * artifact registry must point at the same dataset.
 */
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { calibratedResults, provenance, unmeasuredPolicies } from "../src/calibratedStudy";
import { recordedDataset } from "../server/hto";

const here = dirname(fileURLToPath(import.meta.url));
const document = readFileSync(resolve(here, "..", "..", provenance.document), "utf8");

type DocumentRow = {
  policy: string;
  meanRegret: number;
  medianRegret: number;
  worstRegret: number;
  oracleWins: number;
  wrongDevice: number;
};

function parseHeldOutTable(markdown: string): DocumentRow[] {
  const sectionStart = markdown.indexOf("## Corrected six-policy held-out comparison");
  expect(sectionStart).toBeGreaterThanOrEqual(0);
  const rows: DocumentRow[] = [];
  for (const line of markdown.slice(sectionStart).split("\n")) {
    const match = line.match(
      /^\|\s*([A-Za-z-]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*$/,
    );
    if (!match) {
      if (rows.length > 0 && line.trim() === "") break;
      continue;
    }
    rows.push({
      policy: match[1],
      meanRegret: Number(match[2]),
      medianRegret: Number(match[3]),
      worstRegret: Number(match[4]),
      oracleWins: Number(match[5]),
      wrongDevice: Number(match[6]),
    });
  }
  return rows;
}

describe("calibrated study transcription", () => {
  const documentRows = parseHeldOutTable(document);

  it("the thesis document still contains a six-policy held-out table", () => {
    expect(documentRows).toHaveLength(6);
  });

  it("the document names the same dataset the server serves artifacts from", () => {
    expect(document).toContain(provenance.dataset);
    expect(recordedDataset).toBe(provenance.dataset);
  });

  it("every UI value matches the document exactly, in the same order", () => {
    expect(calibratedResults).toHaveLength(documentRows.length);
    for (const [index, row] of documentRows.entries()) {
      const ui = calibratedResults[index];
      expect(ui.policy).toBe(row.policy);
      expect(ui.meanRegret).toBe(row.meanRegret);
      expect(ui.medianRegret).toBe(row.medianRegret);
      expect(ui.worstRegret).toBe(row.worstRegret);
      expect(ui.oracleWins).toBe(row.oracleWins);
      expect(ui.wrongDevice).toBe(row.wrongDevice);
    }
  });

  it("policies without measurements never appear in the results table", () => {
    for (const unmeasured of unmeasuredPolicies) {
      expect(calibratedResults.some((row) => row.policy.toUpperCase().includes(unmeasured))).toBe(false);
      expect(documentRows.some((row) => row.policy.toUpperCase().includes(unmeasured))).toBe(false);
    }
  });
});
