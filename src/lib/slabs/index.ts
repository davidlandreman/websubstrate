export {
  SKIN_MASK_ATTR,
  createSubstrateSkinMaterial,
  type SubstrateSkinMaterialHandle,
  type SubstrateSkinParams,
} from './skin';

export {
  createSubstrateCaruncleMaterial,
  createSubstrateEyeMaterial,
  createSubstrateEyeOcclusionMaterial,
  createSubstrateTearMeniscusMaterial,
  type SubstrateCaruncleHandle,
  type SubstrateCaruncleParams,
  type SubstrateEyeMaterialHandle,
  type SubstrateEyeOcclusionHandle,
  type SubstrateEyeOcclusionParams,
  type SubstrateEyeParams,
  type SubstrateTearMeniscusHandle,
  type SubstrateTearMeniscusParams,
} from './eye';

export {
  createSubstrateHairMaterial,
  type SubstrateHairMaterialHandle,
  type SubstrateHairParams,
} from './hair';

export {
  STRAND_AO_ATTR,
  STRAND_GUIDE_ATTR,
  STRAND_PARAMS_ATTR,
  STRAND_TANGENT_ATTR,
  createSubstrateStrandHairMaterial,
  type SubstrateStrandHairMaterialHandle,
  type SubstrateStrandHairParams,
} from './strandHair';

export {
  createSubstrateClothMaterial,
  type ClothPatternType,
  type ClothWeaveType,
  type SubstrateClothFabricMaps,
  type SubstrateClothMaterialHandle,
  type SubstrateClothParams,
} from './cloth';
