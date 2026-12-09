export {
  SubstrateSystem,
  resolveSubstrateProfile,
  type SubstrateMaterialProfile,
  type SubstrateSurfacePreset,
  type SubstrateSystemOptions,
  type SubstrateVizMode,
  type SubstrateWeatherState,
} from './SubstrateSystem';

export {
  SURFACE_FIELD_CHANNELS,
  WorldSurfaceField,
  type Point2D,
  type SurfaceFieldChannel,
  type WorldSurfaceFieldOptions,
  type WorldSurfaceFieldResources,
} from './fields/WorldSurfaceField';

export {
  blendViewNormals,
  heightLerp,
  horizontalBlend,
  verticalLayer,
  type SubstrateSlab,
  type VerticalLayerOptions,
} from './core/operators';

export {
  gradientToViewNormal,
  substrateCrackMask,
  substrateFbm3,
  substrateHash21,
  substrateRainRipples,
  substrateSnowDriftHeight,
  substrateValueNoise,
} from './core/noise';

export {
  evaluateRoadWear,
  type RoadWearEvaluation,
  type RoadWearParams,
} from './modifiers/roadWear';

export {
  evaluateWetnessAndPuddles,
  type WetnessEvaluation,
  type WetnessParams,
} from './modifiers/wetness';

export {
  evaluateSnowAccumulation,
  evaluateSnowDisplacementY,
  evaluateSnowFieldMetrics,
  type SnowEvaluation,
  type SnowParams,
} from './modifiers/snow';

export {
  SNOW_EDGE_WEIGHT_ATTR,
  applySnowEdgeTaper,
  type SnowEdgeTaperOptions,
} from './geometry/snowMound';
