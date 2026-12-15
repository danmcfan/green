import { describe, expect, test } from "bun:test"
import { layerOf } from "./layers"
import { approximateValue, tilePoint } from "./sample"

describe("map readings", () => {
  const observed = layerOf("observed_ndvi")
  const residual = layerOf("ndvi_residual")
  const pixel = (r: number, g: number, b: number, alpha = 255) =>
    new Uint8ClampedArray([r, g, b, alpha])
  test("matches Web Mercator tile coordinates and fractional pixel positions", () => {
    expect(tilePoint(-90, 0, 2)).toEqual({ x: 1, y: 2, u: 0, v: 0 })
    const point = tilePoint(-93.5, 42, 6)
    expect(point.x).toBe(15)
    expect(point.y).toBe(23)
    expect(point.u).toBeCloseTo(0.378, 2)
    expect(point.v).toBeCloseTo(0.758, 2)
  })
  test("returns no reading on transparent pixels, keeping zero distinct", () => {
    expect(approximateValue(observed, pixel(0, 0, 0, 0))).toBeNull()
    expect(approximateValue(observed, pixel(166, 97, 26))).toBe(0)
    expect(approximateValue(observed, pixel(1, 133, 113))).toBe(1)
    expect(approximateValue(residual, pixel(247, 247, 247))).toBe(0)
  })
  test("interpolates the palette and handles signed scales", () => {
    expect(approximateValue(observed, pixel(176, 200, 159))).toBeCloseTo(0.5, 2)
    expect(approximateValue(residual, pixel(244, 165, 130))).toBeCloseTo(-0.15)
    expect(approximateValue(residual, pixel(146, 197, 222))).toBeCloseTo(0.15)
  })
})
