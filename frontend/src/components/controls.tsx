import { ChevronDown, Layers, Pause, Play } from "lucide-react"
import { useEffect, useState } from "react"
import Legend from "./legend"
import {
  type Catalog,
  type LayerMaps,
  type Picked,
  type When,
  nextDate,
} from "@/lib/catalog"
import { GROUPS, groupOf, type LayerDefinition, layers } from "@/lib/layers"

const MONTHS = Array.from({ length: 12 }, (_, i) =>
  new Date(2000, i).toLocaleString("en-US", { month: "long" })
)

export function LayersControl({
  catalog,
  layer,
  setLayer,
}: {
  catalog: Catalog
  layer: LayerDefinition
  setLayer: (id: string) => void
}) {
  return (
    <div className="layer-control">
      <label className="picker">
        <Layers aria-hidden="true" />
        <span>{layer.name}</span>
        <ChevronDown aria-hidden="true" />
        <select
          aria-label="Map layer"
          value={layer.id}
          onChange={(event) => setLayer(event.target.value)}
        >
          {GROUPS.map(({ id, label }) => (
            <optgroup key={id} label={label}>
              {layers
                .filter((l) => groupOf(l) === id)
                .map((l) => (
                  <option key={l.id} value={l.id} disabled={!catalog.has(l.id)}>
                    {l.name}
                  </option>
                ))}
            </optgroup>
          ))}
        </select>
      </label>
      <Legend layer={layer} />
    </div>
  )
}

export function Timeline({
  maps,
  picked,
  setWhen,
  ready,
}: {
  maps: LayerMaps
  picked: Picked
  setWhen: (change: When) => void
  ready: boolean
}) {
  const [playing, setPlaying] = useState(false)
  const { year, month } = picked
  useEffect(() => {
    if (!playing || !ready) return
    const timer = window.setTimeout(() => {
      setWhen(nextDate(maps, picked.name))
    }, 950)
    return () => window.clearTimeout(timer)
  }, [playing, ready, maps, picked.name, setWhen])
  if (year === undefined) return null

  return (
    <div className="timeline">
      {maps.names.length > 1 && (
        <button
          type="button"
          className="play"
          aria-label={playing ? "Pause playback" : "Play months"}
          onClick={() => setPlaying(!playing)}
        >
          {playing ? <Pause /> : <Play />}
        </button>
      )}
      <label className="picker date">
        <span>
          {month !== undefined && MONTHS[month - 1]?.slice(0, 3)} {year}
        </span>
        <ChevronDown aria-hidden="true" />
        <select
          aria-label="Year"
          value={year}
          onChange={(event) => {
            setPlaying(false)
            setWhen({ year: Number(event.target.value), month: month ?? 1 })
          }}
        >
          {maps.years.map((y) => (
            <option key={y}>{y}</option>
          ))}
        </select>
      </label>
      {month !== undefined && (
        <div className="months">
          {MONTHS.map((name, i) => (
            <button
              type="button"
              key={name}
              aria-label={name}
              aria-pressed={i + 1 === month}
              disabled={
                !maps.names.includes(
                  `${String(year)}-${String(i + 1).padStart(2, "0")}`
                )
              }
              onClick={() => {
                setPlaying(false)
                setWhen({ year, month: i + 1 })
              }}
            >
              <span>
                {name[0]}
                <span>{name.slice(1, 3)}</span>
              </span>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
