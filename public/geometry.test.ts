import { describe, expect, test } from "bun:test";
import { type DepthMap, distance, formatLength, pointAt, sampleDepth, unproject } from "./geometry";

function flatMap(width: number, height: number, focalPx: number, z: number): DepthMap {
  return { width, height, focalPx, data: new Float32Array(width * height).fill(z) };
}

describe("sampleDepth", () => {
  test("ignores a single outlier and invalid pixels in the window", () => {
    const map = flatMap(10, 10, 100, 2);
    map.data[5 * 10 + 5] = 50;
    map.data[5 * 10 + 6] = NaN;
    map.data[5 * 10 + 4] = 0;
    expect(sampleDepth(map, 5, 5)).toBe(2);
  });

  test("returns NaN when the window has no valid depth", () => {
    expect(sampleDepth(flatMap(3, 3, 100, 0), 1, 1)).toBeNaN();
  });
});

describe("measurement", () => {
  test("pixel offset on a fronto-parallel wall scales with depth / focal length", () => {
    // 200 px apart at 3 m with f = 1000 px is 0.6 m.
    const map = flatMap(1000, 800, 1000, 3);
    const a = pointAt(map, 400, 400)!;
    const b = pointAt(map, 600, 400)!;
    expect(distance(a, b)).toBeCloseTo(0.6, 6);
  });

  test("points on the optical axis at different depths differ by the depth gap", () => {
    const map = flatMap(100, 100, 50, 1);
    const centre = 49.5;
    expect(distance(unproject(map, centre, centre, 1), unproject(map, centre, centre, 4))).toBeCloseTo(3, 6);
  });
});

test.each([
  [2.345, "m", "2.35 m"],
  [2.345, "cm", "235 cm"],
  [1.8288, "ft", "6′ 0″"],
  [2.03, "ft", "6′ 8″"],
  [NaN, "m", "–"],
] as const)("formatLength(%p, %p)", (metres, unit, expected) => {
  expect(formatLength(metres, unit)).toBe(expected);
});
