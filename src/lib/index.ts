export {
  DEFAULT_SUBSTRATE_LOD,
  SubstrateSystem,
  resolveSubstrateProfile,
  type SubstrateLodConfig,
  type SubstrateMaterialProfile,
  type SubstrateSnowTextures,
  type SubstrateSurfacePreset,
  type SubstrateSystemOptions,
  type SubstrateVizMode,
  type SubstrateWeatherState,
} from './SubstrateSystem';

export {
  WorldDecalSystem,
  makeGridAtlasRect,
  type DecalAtlasRect,
  type DecalRibbonOptions,
  type DecalSurfaceMask,
  type ProjectedDecalDesc,
  type SubstrateDecalAtlas,
  type WallDecalDesc,
  type WorldDecalResources,
  type WorldDecalSystemOptions,
} from './fields/WorldDecalSystem';

export {
  evaluateProjectedDecals,
  type DecalEvalParams,
  type DecalEvaluation,
} from './modifiers/decals';

export {
  WorldSnowEnvelope,
  type SnowEnvelopeCaptureOptions,
  type WorldSnowEnvelopeOptions,
  type WorldSnowEnvelopeResources,
} from './fields/WorldSnowEnvelope';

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
  buildStochasticTiling,
  sampleStochastic,
  sampleStochasticNormal,
  sampleStochasticNormalTS,
  type StochasticLodOptions,
  type StochasticTilingNodes,
} from './core/stochastic';

export {
  evaluateRoadWear,
  type RoadWearEvaluation,
  type RoadWearParams,
} from './modifiers/roadWear';

export {
  evaluateBuildingWeathering,
  evaluateBuildingWeatheringNormalView,
  type BuildingColorInput,
  type BuildingMasonryStyle,
  type BuildingWeatheringEvaluation,
  type BuildingWeatheringOptions,
  type BuildingWeatheringParams,
} from './modifiers/buildingWeathering';

export {
  evaluateSidewalkJoints,
  evaluateSidewalkJointsNormalView,
  type SidewalkJointEvaluation,
  type SidewalkJointOptions,
  type SidewalkJointParams,
} from './modifiers/sidewalk';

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
  SNOW_MOUND_GRAD_ATTR,
  applySnowEdgeTaper,
  type SnowEdgeTaperOptions,
} from './geometry/snowMound';

export {
  CROWD_ANIM_ATTR,
  CROWD_SKIN_INDEX_ATTR,
  CROWD_SKIN_WEIGHT_ATTR,
  buildGpuSkinningNodes,
  createGpuBoneAnimTexture,
  packBoneMatricesRow,
  type GpuBoneAnimTextureData,
  type GpuSkinningGraphHandle,
} from './core/gpuSkinning';

export {
  CROWD_PALETTE_BYTES_PER_INSTANCE,
  CROWD_PALETTE_SLOTS,
  CROWD_PART_ATTR,
  SKIN_MASK_ATTR,
  STRAND_AO_ATTR,
  STRAND_GUIDE_ATTR,
  STRAND_PARAMS_ATTR,
  STRAND_TANGENT_ATTR,
  copyCrowdInstancePaletteBytes,
  createCrowdPaletteTexture,
  createSubstrateCaruncleMaterial,
  createSubstrateClothMaterial,
  createSubstrateCrowdMaterial,
  createSubstrateEyeMaterial,
  createSubstrateEyeOcclusionMaterial,
  createSubstrateHairMaterial,
  createSubstrateSkinMaterial,
  createSubstrateStrandHairMaterial,
  createSubstrateTearMeniscusMaterial,
  encodeCrowdPaletteBytes,
  setCrowdInstancePalette,
  type ClothPatternType,
  type ClothWeaveType,
  type CrowdPaletteTextureData,
  type SubstrateCaruncleHandle,
  type SubstrateCaruncleParams,
  type SubstrateClothFabricMaps,
  type SubstrateClothMaterialHandle,
  type SubstrateClothParams,
  type SubstrateCrowdMaterialHandle,
  type SubstrateCrowdMaterialParams,
  type SubstrateEyeMaterialHandle,
  type SubstrateEyeOcclusionHandle,
  type SubstrateEyeOcclusionParams,
  type SubstrateEyeParams,
  type SubstrateHairMaterialHandle,
  type SubstrateHairParams,
  type SubstrateSkinMaterialHandle,
  type SubstrateSkinParams,
  type SubstrateStrandHairMaterialHandle,
  type SubstrateStrandHairParams,
  type SubstrateTearMeniscusHandle,
  type SubstrateTearMeniscusParams,
} from './slabs';
