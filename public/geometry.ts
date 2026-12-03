export type Vec3 = [number, number, number];
export type Unit = "m" | "cm" | "ft";

export interface DepthMap {
  width: number;
  height: number;
  focalPx: number;
  data: Float32Array;
}

/** Median depth in a (2r+1)² window around a pixel, which suppresses single-pixel noise at edges. */
export function sampleDepth(map: DepthMap, x: number, y: number, radius = 2): number {
  const cx = Math.round(x);
  const cy = Math.round(y);
  const values: number[] = [];
  for (let dy = -radius; dy <= radius; dy++) {
    const row = cy + dy;
    if (row < 0 || row >= map.height) continue;
    for (let dx = -radius; dx <= radius; dx++) {
      const col = cx + dx;
      if (col < 0 || col >= map.width) continue;
      const z = map.data[row * map.width + col];
      if (Number.isFinite(z) && z > 0) values.push(z);
    }
  }
  if (values.length === 0) return NaN;
  values.sort((a, b) => a - b);
  const mid = values.length >> 1;
  return values.length % 2 ? values[mid] : (values[mid - 1] + values[mid]) / 2;
}

/** Pinhole back-projection; Depth Pro assumes the principal point is the image centre. */
export function unproject(map: DepthMap, x: number, y: number, z: number): Vec3 {
  const u = x + 0.5 - map.width / 2;
  const v = y + 0.5 - map.height / 2;
  return [(u * z) / map.focalPx, (v * z) / map.focalPx, z];
}

export function pointAt(map: DepthMap, x: number, y: number): Vec3 | null {
  const z = sampleDepth(map, x, y);
  return Number.isNaN(z) ? null : unproject(map, x, y, z);
}

export function distance(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

export function formatLength(metres: number, unit: Unit): string {
  if (!Number.isFinite(metres)) return "–";
  if (unit === "cm") return `${Math.round(metres * 100)} cm`;
  if (unit === "ft") {
    const totalInches = Math.round(metres / 0.0254);
    const feet = Math.floor(totalInches / 12);
    return `${feet}′ ${totalInches % 12}″`;
  }
  return `${metres.toFixed(2)} m`;
}

/** Polynomial fit of Google's Turbo colormap; t in [0, 1], returns 0–255 RGB. */
export function turbo(t: number): Vec3 {
  const x = Math.min(1, Math.max(0, t));
  const r = 0.13572138 + x * (4.6153926 + x * (-42.66032258 + x * (132.13108234 + x * (-152.94239396 + x * 59.28637943))));
  const g = 0.09140261 + x * (2.19418839 + x * (4.84296658 + x * (-14.18503333 + x * (4.27729857 + x * 2.82956604))));
  const b = 0.1066733 + x * (12.64194608 + x * (-60.58204836 + x * (110.36276771 + x * (-89.90310912 + x * 27.34824973))));
  const clamp = (c: number) => Math.round(Math.min(1, Math.max(0, c)) * 255);
  return [clamp(r), clamp(g), clamp(b)];
}
