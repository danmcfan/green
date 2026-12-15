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
            The model, XGBoost, asks questions such as “Was the month warmer
            than this?” It builds 500 decision trees. Each tree learns from the
            previous trees’ mistakes. Together they estimate how green natural
            vegetation would be in those conditions.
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
            We held back groups of 200 km blocks, then all of 2013, then both.
            Near farms we report the largest root mean squared error (RMSE)
            across those tests for each block. Large misses count more in RMSE.
          </p>
          <p>
            Compared with the previous release, error fell{" "}
            <strong>22.8%</strong>
            on 2.66 million qualifying readings in 2013. What if the model had
            never seen those places either? Error fell <strong>17.6%</strong>,
            from 0.0617 to 0.0509 NDVI across five groups of regions.
          </p>
          <p>
            We changed the model and corrected the treatment of missing
            readings. The comparison includes both changes and covers one test
            year.
          </p>
          <a
            href={REPO + "/blob/main/docs/research/atlas-xgboost.md"}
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
