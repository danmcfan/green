import type { Catalog } from "./catalog"

type ReadPoint = (layer: string, name: string) => Promise<number | null>

/** Compare whole weather histories at the same point and time of year. */
export async function weatherExamples(
  catalog: Catalog,
  month: number,
  read: ReadPoint
) {
  const suffix = "-" + String(month).padStart(2, "0")
  const names =
    catalog
      .get("predicted_ndvi")
      ?.names.filter(
        (name) =>
          name.endsWith(suffix) &&
          catalog.get("climate_prcp")?.names.includes(name) === true
      ) ?? []
  if (names.length < 2) return null
  const rainfall = await Promise.all(
    names.map(async (name) => {
      const rain = await read("climate_prcp", name)
      return rain === null ? null : { name, rain: Math.round(rain) }
    })
  )
  const sorted = rainfall
    .filter((r) => r !== null)
    .sort((a, b) => a.rain - b.rain)
  const dry = sorted.at(0)
  const wet = sorted.at(-1)
  if (!dry || !wet || dry.rain === wet.rain) return null
  const pair = await Promise.all(
    [dry, wet].map(async (item) => {
      const value = await read("predicted_ndvi", item.name)
      return value === null
        ? null
        : { year: item.name.slice(0, 4), rain: item.rain, value }
    })
  )
  const [drier, wetter] = pair
  if (!drier || !wetter) return null
  return { drier, wetter }
}
