import { groupOf, type LayerDefinition } from "./layers"

export const chapters = [
  { layer: "observed_ndvi", name: "Observation", next: "Explore the inputs" },
  { layer: "climate_prcp", name: "Inputs", next: "See the prediction" },
  { layer: "predicted_ndvi", name: "Prediction", next: "Compare on farm land" },
  { layer: "crop_effect", name: "Comparison", next: "Check the error" },
  {
    layer: "crop_effect_error",
    name: "Validation",
    next: "Back to observation",
  },
]

export function chapterFor(layer: LayerDefinition) {
  if (layer.kind === "input") return 1
  if (layer.id === "ndvi_residual") return 3
  return chapters.findIndex((step) => step.layer === layer.id)
}

export function guideFor(layer: LayerDefinition) {
  switch (layer.id) {
    case "observed_ndvi":
      return {
        title: "How green is the land?",
        text: "A satellite measures light reflected by plants. We use that signal to map greenness (NDVI) every month, then ask how much soil, terrain and weather can explain.",
        hint: "Select a point to read its value, or press play to watch spring move north.",
        source: "MODIS Terra",
      }
    case "predicted_ndvi":
      return {
        title: "How green should it be?",
        text: "A neural network and 500 decision trees each estimate how green natural vegetation would be here. They use the same soil, terrain and weather data. The map averages their answers.",
        hint: "Select a point to compare a drier and a wetter version of this month.",
        source: "XGBoost + neural network",
      }
    case "ndvi_residual":
      return {
        title: "Where did it miss?",
        text: "On natural land, subtract Predicted NDVI from Observed NDVI. Blue means the model expected less green. Red means it expected more. White means the two are close.",
        hint: "These are differences on the fitted map. The next step checks how well the model works on places and years it never saw.",
        source: "Observed − predicted",
      }
    case "crop_effect":
      return {
        title: "What changes on farms?",
        text: "We apply the natural vegetation model to farm land, then subtract its prediction from the satellite reading. Blue means greener, red means less green. The map alone can’t prove farming caused the difference.",
        hint: "Compare the difference with the model’s error nearby. A small gap may just be noise.",
        source: "Observed − predicted",
      }
    case "crop_effect_error":
      return {
        title: "How big is the error?",
        text: "We held out places, then a year, then both. Each block shows the largest error on natural land next to farms. Darker red means more uncertainty.",
        hint: "Across six tests in unfamiliar regions and years, the blend cut error by 10.3%. A small local difference can still be hard to interpret.",
        source: "Held-out predictions · RMSE",
      }
    default:
      return groupOf(layer) === "soil"
        ? {
            title: "What lies beneath?",
            text: "Soil helps determine how much water plants can reach. We sample six properties at the surface and 30 cm down, then average them onto the same grid as the satellite observations.",
            hint: "Compare clay and sand at the same depth. The model uses these soil maps in every month.",
            source: "OpenLandMap",
          }
        : {
            title: "What feeds the green?",
            text: "We match daily weather to the same 4 km grid. We total the rain and snow each month and average the other readings. Plants take time to respond, so we also look back up to three months.",
            hint: "Choose a soil layer in the map menu. Rain drains differently through sand and clay.",
            source: "Daymet · daily weather",
          }
  }
}
