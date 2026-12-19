import { describe, expect, it } from "vitest";
import { money, moneyCompact, pct, prob } from "./format";
import { linear, log, niceTicks, logTicks } from "./charts/scales";

describe("format", () => {
  it("formats money with the dataset's symbol", () => {
    expect(money(3711.2, "€")).toBe("€3,711");
    expect(money(-285, "€")).toBe("−€285");
    expect(moneyCompact(16413, "€")).toBe("€16.4K");
  });
  it("keeps significant digits on small shares", () => {
    expect(pct(0.00124)).toBe("0.124%");
    expect(pct(0.814)).toBe("81.4%");
  });
  it("formats probabilities across magnitudes", () => {
    expect(prob(0.012553)).toBe("0.013");
    expect(prob(0.000342)).toBe("0.00034");
    expect(prob(0.000018)).toBe("1.8e-5");
  });
});

describe("scales", () => {
  it("maps linear and log domains", () => {
    const x = linear([0, 10], [0, 100]);
    expect(x(5)).toBe(50);
    const y = log([1e-5, 1e-1], [100, 0]);
    expect(y(1e-3)).toBeCloseTo(50);
  });
  it("makes clean ticks", () => {
    expect(niceTicks(0, 1, 5)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
    expect(niceTicks(0, 16413, 4)).toEqual([0, 5000, 10000, 15000]);
    expect(logTicks(2e-5, 0.02)).toEqual([1e-5, 1e-4, 1e-3, 1e-2, 1e-1]);
  });
});

describe("clock", () => {
  it("formats hours since the start as day and time", async () => {
    const { clock } = await import("./format");
    expect(clock(0)).toBe("Day 1 · 00:00");
    expect(clock(36.0833)).toBe("Day 2 · 12:04");
    expect(clock(47.9999)).toBe("Day 2 · 23:59");
  });
});
