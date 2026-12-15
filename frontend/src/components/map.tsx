import "maplibre-gl/dist/maplibre-gl.css"
import { LocateFixed, Maximize, Minus, Plus } from "lucide-react"
import * as maplibregl from "maplibre-gl"
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?url"
import { useEffect, useRef, useState } from "react"
import { useTheme } from "@/components/theme-provider"
import { archiveFor, protocol } from "@/lib/archives"
import { type LayerDefinition, layerOf } from "@/lib/layers"
import { type Catalog, tileUrl } from "@/lib/catalog"
import { weatherExamples } from "@/lib/scenarios"
import { type Region, regionOutline } from "@/lib/region"
import { sample } from "@/lib/sample"

maplibregl.setWorkerUrl(workerUrl)
maplibregl.addProtocol("pmtiles", protocol.tile)

const SOURCE = "vegetation"
const BASEMAPS = {
  light: "https://tiles.openfreemap.org/styles/positron",
  dark: "https://tiles.openfreemap.org/styles/dark",
}

function fit(map: maplibregl.Map, region: Region, duration = 0) {
  const { clientWidth: w, clientHeight: h } = map.getContainer()
  const small = w < 600
  const top = Math.min(h * 0.24, small ? 88 : 115)
  const bottom = Math.min(h * 0.25, small ? 90 : 125)
  const side = Math.min(w * 0.06, 60)
  map.fitBounds([region.minLon, region.minLat, region.maxLon, region.maxLat], {
    padding: { top, bottom, left: side, right: side },
    duration,
  })
}

type ReadyMap = { map: maplibregl.Map; theme: "light" | "dark" }

export default function MapView({
  url,
  layer,
  onLoaded,
  catalog,
  month,
  site,
}: {
  catalog: Catalog | null
  month: number | undefined
  site: string
  url: string | null
  layer: LayerDefinition
  onLoaded: (url: string | null) => void
}) {
  const container = useRef<HTMLDivElement>(null)
  const { resolved } = useTheme()
  const [ready, setReady] = useState<ReadyMap | null>(null)
  const [failed, setFailed] = useState<string | null>(null)
  const region = useRef<Region | null>(null)
  const theme = useRef(resolved)
  const styleLoading = useRef(true)
  const autoFit = useRef(true)
  const map = ready?.theme === resolved ? ready.map : null

  useEffect(() => {
    if (!ready || theme.current === resolved) return
    styleLoading.current = true
    theme.current = resolved
    ready.map.setStyle(BASEMAPS[resolved], { diff: false })
  }, [ready, resolved])

  useEffect(() => {
    if (!map || url === null) return
    let live = true
    const archive = archiveFor(url)
    let errorSeen = false
    const check = () => {
      if (map.getSource(SOURCE) && map.isSourceLoaded(SOURCE)) {
        map.off("render", check)
        if (!errorSeen) {
          setFailed(null)
          onLoaded(url)
        }
      }
    }
    const failed = () => {
      if (!live) return
      errorSeen = true
      onLoaded(null)
      setFailed(url)
    }
    const error = (event: maplibregl.ErrorEvent) => {
      if ("sourceId" in event && event.sourceId === SOURCE) failed()
    }
    map.on("error", error)
    void archive
      .getHeader()
      .then((h) => {
        if (!live) return
        if (!region.current) {
          region.current = h
          fit(map, h)
        }
        const source = map.getSource<maplibregl.RasterTileSource>(SOURCE)
        if (source) {
          source.setUrl(url)
        } else {
          const label = map
            .getStyle()
            .layers.find((l) => l.type === "symbol")?.id
          map.addSource(SOURCE, { type: "raster", url, tileSize: 256 })
          map.addLayer(
            {
              id: SOURCE,
              type: "raster",
              source: SOURCE,
              paint: {
                "raster-opacity": 0.92,
                "raster-resampling": "nearest",
                "raster-fade-duration": 0,
              },
            },
            label
          )
          // A small study area can have sparse coverage. Show its edges explicitly.
          if (h.maxLon - h.minLon < 30) {
            map.addLayer(
              {
                id: "study-area",
                type: "line",
                source: { type: "geojson", data: regionOutline(h) },
                paint: {
                  "line-color": resolved === "dark" ? "#fafafa" : "#16392f",
                  "line-opacity": 0.55,
                  "line-width": 1.5,
                  "line-dasharray": [2, 2],
                },
              },
              label
            )
          }
        }
        map.on("render", check)
      })
      .catch(failed)
    return () => {
      live = false
      map.off("error", error)
      map.off("render", check)
    }
  }, [map, url, resolved, onLoaded])

  useEffect(() => {
    if (!map || url === null) return
    const popup = new maplibregl.Popup({ offset: 0, maxWidth: "235px" })
    let request: AbortController | undefined
    popup.on("close", () => request?.abort())
    function inspect({ lngLat }: maplibregl.MapMouseEvent) {
      if (!map || url === null) return
      popup.remove()
      request?.abort()
      request = new AbortController()
      const { signal } = request
      const { lng, lat } = lngLat.wrap()
      const content = document.createElement("div")
      const title = document.createElement("strong")
      title.textContent = layer.name
      const result = document.createElement("div")
      result.textContent = "Reading map…"
      const coords = document.createElement("small")
      coords.textContent = `${lat.toFixed(2)}°, ${lng.toFixed(2)}°`
      content.append(title, result, coords)
      popup.setLngLat(lngLat).setDOMContent(content).addTo(map)
      void sample(archiveFor(url), layer, lng, lat, signal)
        .then((value) => {
          if (signal.aborted) return
          if (value === null) {
            result.textContent = "No value here"
            return
          }
          const [low, high] = layer.range
          const sign = value === low ? "≤" : value === high ? "≥" : "≈"
          const digits = high - low > 100 ? 0 : 2
          result.textContent = `${sign} ${value.toFixed(digits)} ${layer.units}`
          if (
            !catalog ||
            month === undefined ||
            !["observed_ndvi", "predicted_ndvi"].includes(layer.id)
          )
            return
          const button = document.createElement("button")
          const name = new Date(2000, month - 1, 1).toLocaleString("en-US", {
            month: "long",
          })
          button.className = "weather-examples"
          button.textContent = `What if ${name} were wetter?`
          button.type = "button"
          content.append(button)
          const compare = async () => {
            button.disabled = true
            button.textContent = "Comparing past weather…"
            try {
              const examples = await weatherExamples(
                catalog,
                month,
                async (id, date) => {
                  signal.throwIfAborted()
                  return sample(
                    archiveFor(tileUrl(site, id, date)),
                    layerOf(id),
                    lng,
                    lat,
                    signal
                  )
                }
              )
              if (signal.aborted) return
              if (!examples) {
                button.textContent = "No contrasting weather here"
                return
              }
              const panel = document.createElement("div")
              panel.className = "scenario"
              panel.setAttribute("role", "status")
              const heading = document.createElement("strong")
              heading.textContent = `${name} · What if weather repeats?`
              panel.append(heading)
              for (const item of [examples.drier, examples.wetter]) {
                const row = document.createElement("div")
                const rain = item.rain >= 300 ? "≥300" : item.rain
                const value =
                  item.value === 0
                    ? "≤0"
                    : item.value === 1
                      ? "≥1"
                      : item.value.toFixed(2)
                row.textContent = `${item.year} · ${rain} mm → ${value} NDVI`
                panel.append(row)
              }
              const note = document.createElement("small")
              note.textContent =
                "Estimated natural greenness under each year’s full weather pattern. Historical scenarios only."
              panel.append(note)
              button.replaceWith(panel)
              popup.setLngLat(lngLat)
            } catch {
              if (signal.aborted) return
              button.disabled = false
              button.textContent = "Retry weather comparison"
            }
          }
          button.addEventListener("click", () => void compare())
          popup.setLngLat(lngLat)
        })
        .catch(() => {
          result.textContent = "Reading unavailable"
        })
    }
    map.on("click", inspect)
    return () => {
      map.off("click", inspect)
      request?.abort()
      popup.remove()
    }
  }, [map, layer, url, catalog, month, site])

  useEffect(() => {
    const element = container.current
    if (!element) return
    const map = new maplibregl.Map({
      container: element,
      style: BASEMAPS[theme.current],
      center: [-96, 38],
      zoom: 3,
      attributionControl: false,
      dragRotate: false,
      pitchWithRotate: false,
      touchPitch: false,
      renderWorldCopies: false,
    })
    map.touchZoomRotate.disableRotation()
    map.keyboard.disableRotation()
    map.addControl(
      new maplibregl.AttributionControl({ compact: false }),
      "bottom-right"
    )
    map.on("movestart", (event) => {
      if (event.originalEvent) autoFit.current = false
    })
    map.on("resize", () => {
      if (region.current && autoFit.current) fit(map, region.current)
    })
    map.on("style.load", () => {
      styleLoading.current = false
      // Keep city names legible over both ends of the palette.
      for (const layer of map.getStyle().layers) {
        if (layer.type !== "symbol") continue
        if (layer.id.includes("country")) {
          map.setLayoutProperty(layer.id, "visibility", "none")
        } else if (theme.current === "dark" && layer.id.startsWith("place_")) {
          map.setPaintProperty(layer.id, "text-color", "#f8faf5")
          map.setPaintProperty(layer.id, "text-halo-color", "#172d28")
          map.setPaintProperty(layer.id, "text-halo-width", 1.2)
        }
      }
      setReady({ map, theme: theme.current })
    })
    map.on("error", () => {
      // Even without a basemap, a local archive is enough to explore the data.
      if (styleLoading.current) {
        styleLoading.current = false
        map.setStyle({ version: 8, sources: {}, layers: [] }, { diff: false })
      }
    })
    return () => {
      map.remove()
    }
  }, [])

  return (
    <>
      <div ref={container} className="h-full w-full" />
      {map && (
        <MapControls
          map={map}
          manual={() => {
            autoFit.current = false
          }}
          reset={() => {
            autoFit.current = true
            if (region.current) fit(map, region.current, 500)
          }}
        />
      )}
      {url !== null && failed === url && (
        <div role="alert" className="notice">
          Couldn’t load this map.{" "}
          <button type="button" onClick={() => window.location.reload()}>
            Retry
          </button>
        </div>
      )}
    </>
  )
}

function MapControls({
  map,
  reset,
  manual,
}: {
  map: maplibregl.Map
  reset: () => void
  manual: () => void
}) {
  const [locating, setLocating] = useState(false)
  const [denied, setDenied] = useState(false)
  const marker = useRef<maplibregl.Marker | null>(null)
  useEffect(
    () => () => {
      marker.current?.remove()
    },
    []
  )
  const locate = () => {
    setLocating(true)
    setDenied(false)
    navigator.geolocation.getCurrentPosition(
      ({ coords }) => {
        setLocating(false)
        const here: [number, number] = [coords.longitude, coords.latitude]
        marker.current ??= new maplibregl.Marker()
        marker.current.setLngLat(here).addTo(map)
        manual()
        map.flyTo({ center: here, zoom: Math.max(map.getZoom(), 8) })
      },
      () => {
        setLocating(false)
        setDenied(true)
      },
      { timeout: 10000 }
    )
  }
  return (
    <div className="map-tools">
      <div>
        <button
          type="button"
          title="Zoom in"
          aria-label="Zoom in"
          onClick={() => {
            manual()
            map.zoomIn()
          }}
        >
          <Plus />
        </button>
        <button
          type="button"
          title="Zoom out"
          aria-label="Zoom out"
          onClick={() => {
            manual()
            map.zoomOut()
          }}
        >
          <Minus />
        </button>
      </div>
      <div>
        <button
          type="button"
          title="Reset map"
          aria-label="Reset map"
          onClick={() => {
            setDenied(false)
            reset()
          }}
        >
          <Maximize />
        </button>
        {"geolocation" in navigator && (
          <button
            type="button"
            title="Show my location"
            aria-label="Show my location"
            disabled={locating}
            onClick={locate}
          >
            <LocateFixed />
          </button>
        )}
      </div>
      {denied && (
        <button type="button" onClick={() => setDenied(false)}>
          Location unavailable ×
        </button>
      )}
    </div>
  )
}
