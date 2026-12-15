import { useRef } from "react"
import { ArrowUpRight, BookOpen } from "lucide-react"
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
  SheetTrigger,
} from "./ui/sheet"

export const REPO = "https://github.com/danmcfan/green"

export default function Method() {
  const title = useRef<HTMLHeadingElement>(null)
  return (
    <Sheet>
      <SheetTrigger aria-label="How it works">
        <span className="method-trigger">
          <BookOpen aria-hidden="true" /> <span>How it works</span>
        </span>
      </SheetTrigger>
      <SheetContent initialFocus={title}>
        <article className="method">
          <SheetHeader className="p-0">
            <SheetTitle ref={title} tabIndex={-1}>
              From orbit to a prediction
            </SheetTitle>
            <SheetDescription>
              How green would this place be under natural vegetation?
            </SheetDescription>
          </SheetHeader>
          <h2>01 · Measure reflected light</h2>
          <p>
            Plants absorb red light and reflect near-infrared light. The
            normalized difference vegetation index (NDVI) compares the two.
            Higher values generally mean denser green vegetation.
          </p>
          <p>
            For the 2008–2013 US maps, we use Google Earth Engine to group 500 m
            MODIS Terra readings by observation date. We keep good and marginal
            readings, take each pixel’s monthly median and average those medians
            inside a 4 km cell. If fewer than half the pixels are valid, the
            cell stays blank.
          </p>
          <h2>02 · Match the growing conditions</h2>
          <p>
            Two places can get the same July rainfall but start the month with
            very different amounts of water in the soil. A dry spring can leave
            a mark even after the rain returns.
          </p>
          <p>
            Each cell gets 31 inputs. We combine OpenLandMap soils and Daymet
            weather with recent conditions, the time of year, elevation and
            terrain variation from USGS, and four TerraClimate estimates of
            water supply, drought and atmospheric demand.
          </p>
          <h2>03 · Learn from natural land</h2>
          <p>
            We use US land cover maps (NLCD) to find cells where at least 75% of
            the area had natural cover in both 2001 and 2021. Better satellite
            readings get more weight in training.
          </p>
          <p>
            We trained two models on 16.1 million monthly readings. XGBoost
            builds 500 decision trees, each learning from earlier mistakes. A
            neural network learns how the inputs interact through three hidden
            layers. We give their estimates equal weight. If one predicts 0.52
            and the other 0.60, the map shows 0.56.
          </p>
          <h2>04 · Subtract the prediction</h2>
          <p>
            Suppose the satellite reads 0.72 and the model predicts 0.56. The
            difference is +0.16 NDVI. On natural land we call it the NDVI
            residual. On farm land we call it the Crop effect.
          </p>
          <p>
            Farm land means pasture, hay or crops were the main cover in 2021.
            Earlier land use may differ. This comparison alone can’t establish
            cause and effect.
          </p>
          <h2>05 · Test on withheld data</h2>
          <p>
            We hid one year and a group of 200 km blocks, then tested places
            inside those blocks in the hidden year. We repeated this for all six
            years. Compared with the previous XGBoost model, the blend reduced
            average error by <strong>10.3%</strong> and by{" "}
            <strong>11.3%</strong> on natural land next to farms.
          </p>
          <p>
            We then tested both models on 2.77 million readings from 2014, a
            year beyond the maps. Error fell <strong>10.5%</strong>, from 0.0449
            to 0.0401 NDVI. We used the weather that actually occurred that
            year.
          </p>
          <p>
            The error layer shows the largest root mean squared error (RMSE)
            next to farms in each block across three tests. We withheld places,
            a year, or both. RMSE gives extra weight to big misses.
          </p>
          <a
            href={REPO + "/blob/main/docs/research/six-year-comparison.md"}
            target="_blank"
            rel="noreferrer"
          >
            Read the experiment <ArrowUpRight />
          </a>
          <h2>What if the weather repeats?</h2>
          <p>
            Select a point on Observed or Predicted NDVI to compare the same
            month in two years with contrasting precipitation. Each estimate
            uses that year’s weather, including the preceding months. Other
            conditions change too, so the difference cannot be attributed to
            rain alone. These examples don’t predict next year’s weather.
          </p>
          <h2>How the map loads</h2>
          <p>
            Python draws the maps ahead of time. Your browser reads tiles for
            the current view from PMTiles archives. When you select a point, we
            match its color on the most detailed tile to the legend. Readings
            are approximate. The ends of the scale include values beyond the
            displayed range.
          </p>
          <a
            href={REPO + "/tree/main/backend/src/green"}
            target="_blank"
            rel="noreferrer"
          >
            Explore the pipeline <ArrowUpRight />
          </a>
        </article>
      </SheetContent>
    </Sheet>
  )
}
