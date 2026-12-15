import { expect, test } from "bun:test"
import { chapterFor, chapters, guideFor } from "./guide"
import { layerOf, layers } from "./layers"

test("every map layer has a guide and every chapter opens a matching layer", () => {
  for (const layer of layers) {
    expect(chapters[chapterFor(layer)]).toBeDefined()
    expect(guideFor(layer).text.length).toBeGreaterThan(0)
  }
  chapters.forEach(({ layer }, index) =>
    expect(chapterFor(layerOf(layer))).toBe(index)
  )
})
