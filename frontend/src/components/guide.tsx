import {
  ArrowLeft,
  ArrowRight,
  ChevronDown,
  Lightbulb,
  RotateCcw,
} from "lucide-react"
import { useState } from "react"
import observation from "@/art/observation.webp"
import inputs from "@/art/inputs.webp"
import prediction from "@/art/prediction.webp"
import comparison from "@/art/comparison.webp"
import validation from "@/art/validation.webp"
import { chapters, chapterFor, guideFor } from "@/lib/guide"
import type { LayerDefinition } from "@/lib/layers"
import type { Catalog } from "@/lib/catalog"

const scenes = [observation, inputs, prediction, comparison, validation]

export default function Guide({
  layer,
  setLayer,
  catalog,
}: {
  layer: LayerDefinition
  setLayer: (id: string) => void
  catalog: Catalog | null
}) {
  const [expanded, setExpanded] = useState(
    () =>
      !window.matchMedia("(max-height: 700px) and (max-width: 860px)").matches
  )
  const index = chapterFor(layer)
  const chapter = chapters[index]
  const guide = guideFor(layer)
  if (!chapter) return null
  const next = chapters[(index + 1) % chapters.length]
  const previous = chapters[index - 1]
  const available = (id: string) => catalog?.has(id) ?? false
  const move = (id: string) => {
    setLayer(id)
  }
  return (
    <aside className="guide" data-expanded={expanded} aria-label="Map story">
      <img
        className="landscape"
        src={scenes[index]}
        alt=""
        width="880"
        height="440"
      />
      <div className="guide-body">
        <div className="chapter">
          <span>
            0{index + 1} / 0{chapters.length}
          </span>
          <span>{chapter.name}</span>
          <div className="steps">
            {chapters.map((step, i) => (
              <button
                type="button"
                key={step.layer}
                aria-label={step.name}
                title={step.name}
                disabled={!available(step.layer)}
                aria-current={i === index ? "step" : undefined}
                onClick={() => move(step.layer)}
              />
            ))}
          </div>
        </div>
        <h1 aria-live="polite">
          {guide.title}
          <button
            type="button"
            className="expand"
            aria-label={expanded ? "Collapse guide" : "Read guide"}
            aria-expanded={expanded}
            onClick={() => setExpanded(!expanded)}
          >
            <ChevronDown />
          </button>
        </h1>
        <div className="guide-copy">
          <p>{guide.text}</p>
          <div className="tip">
            <Lightbulb aria-hidden="true" />
            <p>{guide.hint}</p>
          </div>
        </div>
        <div className="guide-nav">
          {previous && (
            <button
              type="button"
              aria-label="Previous step"
              disabled={!available(previous.layer)}
              onClick={() => move(previous.layer)}
            >
              <ArrowLeft />
            </button>
          )}
          {next && (
            <button
              type="button"
              disabled={!available(next.layer)}
              onClick={() => move(next.layer)}
            >
              {chapter.next}
              {index === chapters.length - 1 ? <RotateCcw /> : <ArrowRight />}
            </button>
          )}
        </div>
      </div>
    </aside>
  )
}
