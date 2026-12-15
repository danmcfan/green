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
              What can soil and weather tell us about the greenness of a place?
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
          <h2>02 · Match soil and weather</h2>
          <p>
            We align 12 OpenLandMap soil layers and seven Daymet weather layers
            to that grid. The model also gets recent rain, temperature and vapor
            pressure, plus two numbers that put December next to January on a
            seasonal cycle.
          </p>
          <h2>03 · Learn from natural land</h2>
          <p>
            We use US land cover maps (NLCD) to find cells where at least 75% of
            the area had natural cover in both 2001 and 2021. Better satellite
            readings get more weight in training.
          </p>
          <p>
            A decision tree groups similar conditions using questions like “Was
            the month warmer than this?” Each new tree corrects the errors left
            by the earlier trees. We add up the corrections to get Predicted
            NDVI.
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
            For the US map we held back 200 km blocks, whole years and then
            both. Near farms we report the largest root mean squared error
            (RMSE) across those tests for each block. Large misses count more in
            RMSE.
          </p>
          <p>
            Seasonal patterns are easier to learn than unusual years. In a
            separate test on 18.4 million observations, the model explained
            about 12% of the variation from a place’s usual month in unseen
            years.
          </p>
          <a
            href={REPO + "/blob/main/docs/research/departure-skill.md"}
            target="_blank"
            rel="noreferrer"
          >
            Read the experiment <ArrowUpRight />
          </a>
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
