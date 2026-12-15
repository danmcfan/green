import { expect, test } from "bun:test"
import { readCatalog } from "./catalog"
import { weatherExamples } from "./scenarios"

const catalog = readCatalog(
  ["2008-07", "2010-07", "2010-08", "2011-07", "2012-07"]
    .flatMap((name) =>
      ["predicted_ndvi", "climate_prcp"].map(
        (id) => id + "__" + name + ".pmtiles"
      )
    )
    .concat(["predicted_ndvi__2009-07.pmtiles"])
)

test("compares matched same-month precipitation extremes and samples only those predictions", async () => {
  const requests: string[] = []
  const result = await weatherExamples(catalog, 7, async (id, name) => {
    requests.push(id + name)
    if (id === "predicted_ndvi") return name === "2011-07" ? 0.5 : 0.62
    return (
      (
        {
          "2008-07": 85,
          "2010-07": 55,
          "2011-07": 0,
          "2012-07": null,
        } as Record<string, number | null>
      )[name] ?? null
    )
  })
  expect(requests).toHaveLength(6)
  expect(result).toEqual({
    drier: { year: "2011", rain: 0, value: 0.5 },
    wetter: { year: "2008", rain: 85, value: 0.62 },
  })
})
test("requires two distinct readings and complete predictions", async () => {
  expect(await weatherExamples(catalog, 8, async () => 1)).toBeNull()
  expect(await weatherExamples(catalog, 7, async () => 0)).toBeNull()
  expect(
    await weatherExamples(catalog, 7, async (id, name) =>
      id === "predicted_ndvi" ? null : Number(name.slice(0, 4))
    )
  ).toBeNull()
})
