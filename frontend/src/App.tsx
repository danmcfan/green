import { ArrowUpRight, LoaderCircle } from "lucide-react"
import { lazy, Suspense, useEffect, useState } from "react"
import { z } from "zod"
import { LayersControl, Timeline } from "@/components/controls"
import Guide from "@/components/guide"
import Method, { REPO } from "@/components/method"
import ModeToggle from "@/components/mode-toggle"
import { archiveFor } from "@/lib/archives"
import {
  type Catalog,
  pickMap,
  readCatalog,
  tileUrl,
  type When,
} from "@/lib/catalog"
import { layerOf, layers } from "@/lib/layers"
import { guideFor } from "@/lib/guide"

const MapView = lazy(async () => import("@/components/map"))
const SITE = new URL(import.meta.env.BASE_URL, window.location.href).href
const DEFAULT = "observed_ndvi"
const initialCatalog = loadCatalog()

export default function App() {
  const [catalog, setCatalog] = useState<Catalog | null>(null)
  const [layerId, setLayerId] = useState(DEFAULT)
  const [when, setWhen] = useState<When>({ year: 0, month: 7 })
  const [loaded, setLoaded] = useState<string | null>(null)
  useEffect(() => {
    void initialCatalog.then((data) => {
      setCatalog(data)
      const first = data.has(DEFAULT)
        ? DEFAULT
        : layers.find((l) => data.has(l.id))?.id
      if (first !== undefined) setLayerId(first)
      setWhen({
        year: Math.max(0, ...[...data.values()].flatMap((m) => m.years)),
        month: 7,
      })
    })
  }, [])

  const layer = layerOf(layerId)
  const maps = catalog?.get(layerId)
  const picked = maps ? pickMap(maps, when) : null
  const url = picked ? tileUrl(SITE, layerId, picked.name) : null
  useEffect(() => {
    if (url !== null)
      void archiveFor(url)
        .getHeader()
        .catch(() => {
          /* MapView reports archive errors. */
        })
  }, [url])
  const empty = catalog !== null && !maps

  return (
    <div className="atlas">
      <header className="masthead">
        <div className="brand">
          <img
            width="40"
            height="40"
            alt=""
            src={import.meta.env.BASE_URL + "favicon.svg"}
          />
          Oh Green World
        </div>
        <span className="subtitle">Vegetation atlas</span>
        <nav aria-label="About Oh Green World">
          <Method />
          <a href={REPO} target="_blank" rel="noreferrer">
            GitHub <ArrowUpRight />
          </a>
          <ModeToggle />
        </nav>
      </header>
      <main className="workspace">
        <Guide layer={layer} catalog={catalog} setLayer={setLayerId} />
        <section className="map-stage" aria-label="Vegetation map">
          <Suspense>
            <MapView
              url={url}
              onLoaded={setLoaded}
              layer={layer}
              catalog={catalog}
              month={picked?.month}
              site={SITE}
            />
          </Suspense>
          {empty ? (
            <div role="status" className="notice">
              <strong>No maps available</strong>
              <p>
                Check your connection and reload. For a local run, stage the
                maps with <code>task tiles:local</code>.
              </p>
              <button type="button" onClick={() => window.location.reload()}>
                Retry
              </button>
            </div>
          ) : (
            <>
              {catalog && (
                <LayersControl
                  catalog={catalog}
                  layer={layer}
                  setLayer={setLayerId}
                />
              )}
              <div className="map-footer">
                <div className="source">
                  {(url === null || loaded !== url) && (
                    <LoaderCircle
                      aria-label="Loading map"
                      className="motion-safe:animate-spin"
                    />
                  )}
                  {guideFor(layer).source}
                </div>
                {maps && picked && (
                  <Timeline
                    key={layer.id}
                    maps={maps}
                    picked={picked}
                    setWhen={setWhen}
                    ready={loaded === url}
                  />
                )}
              </div>
            </>
          )}
        </section>
      </main>
    </div>
  )
}

async function loadCatalog(): Promise<Catalog> {
  try {
    const response = await fetch(`${SITE}tiles/index.json`)
    const files: unknown = response.ok ? await response.json() : []
    return readCatalog(z.array(z.string()).catch([]).parse(files))
  } catch {
    return readCatalog([])
  }
}
