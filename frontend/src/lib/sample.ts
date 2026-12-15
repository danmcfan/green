import type { PMTiles } from "pmtiles"
import type { LayerDefinition } from "./layers"

/** Inverse of the Web Mercator sampling in tiles.py, at the archive's finest zoom. */
export function tilePoint(lon: number, lat: number, zoom: number) {
  const n = 2 ** zoom
  const x = ((lon + 180) / 360) * n
  const y =
    ((1 - Math.asinh(Math.tan((lat * Math.PI) / 180)) / Math.PI) / 2) * n
  return {
    x: Math.floor(x),
    y: Math.floor(y),
    u: x - Math.floor(x),
    v: y - Math.floor(y),
  }
}

/** Project a palette color onto its nearest segment. Endpoints include clipped values. */
export function approximateValue(
  layer: LayerDefinition,
  pixel: Uint8ClampedArray
) {
  if (pixel[3] === 0) return null
  const stops = layer.colors.map((hex) =>
    [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16))
  )
  const [min, max] = layer.range
  let best = Infinity
  let position = 0
  stops.slice(1).forEach((end, i) => {
    const start = stops[i]
    if (!start) return
    const d = end.map((v, j) => v - (start[j] ?? 0))
    const offset = start.map((v, j) => (pixel[j] ?? 0) - v)
    const dot = (a: number[], b: number[]) =>
      a.reduce((sum, v, j) => sum + v * (b[j] ?? 0), 0)
    const t = Math.max(0, Math.min(1, dot(offset, d) / (dot(d, d) || 1)))
    const error = offset.map((v, j) => v - t * (d[j] ?? 0))
    const distance = dot(error, error)
    if (distance < best) {
      best = distance
      position = (i + t) / (stops.length - 1)
    }
  })
  return min + position * (max - min)
}

/** Read an unblended PNG pixel, never a basemap label or an interpolated screen color. */
export async function sample(
  archive: PMTiles,
  layer: LayerDefinition,
  lon: number,
  lat: number,
  signal: AbortSignal
) {
  const h = await archive.getHeader()
  if (lon < h.minLon || lon > h.maxLon || lat < h.minLat || lat > h.maxLat)
    return null
  const { x, y, u, v } = tilePoint(lon, lat, h.maxZoom)
  const tile = await archive.getZxy(h.maxZoom, x, y, signal)
  if (!tile) return null
  const bitmap = await createImageBitmap(
    new Blob([tile.data], { type: "image/png" })
  )
  try {
    const canvas = document.createElement("canvas")
    canvas.width = canvas.height = 1
    const ctx = canvas.getContext("2d")
    if (!ctx) throw new Error("Pixel reading unavailable")
    ctx.drawImage(
      bitmap,
      -Math.floor(u * bitmap.width),
      -Math.floor(v * bitmap.height)
    )
    return approximateValue(layer, ctx.getImageData(0, 0, 1, 1).data)
  } finally {
    bitmap.close()
  }
}
