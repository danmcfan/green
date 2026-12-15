import { PMTiles, Protocol } from "pmtiles"

export const protocol = new Protocol()

/** Share the first range request with MapLibre, even if its style hasn't loaded. */
export function archiveFor(url: string) {
  const source = url.slice("pmtiles://".length)
  const cached = protocol.get(source)
  if (cached) return cached
  const archive = new PMTiles(source)
  protocol.add(archive)
  return archive
}
