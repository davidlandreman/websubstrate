import * as THREE from 'three';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import {
  SNOW_EDGE_WEIGHT_ATTR,
  SNOW_MOUND_GRAD_ATTR,
  SURFACE_FIELD_CHANNELS,
  SubstrateSystem,
  WorldDecalSystem,
  WorldSnowEnvelope,
  WorldSurfaceField,
  applySnowEdgeTaper,
  buildStochasticTiling,
  makeGridAtlasRect,
  resolveSubstrateProfile,
  sampleStochastic,
  sampleStochasticNormal,
} from '../src/lib';
import { texture, uv } from 'three/tsl';

describe('WebSubstrate Core & Surface Fields', () => {
  it('stamps plowed lanes, tire tracks, puddle basins, and shelter polygons accurately into WorldSurfaceField', () => {
    const field = new WorldSurfaceField({ resolution: 128, minX: -50, minZ: -50, spanMeters: 100 });
    field.clear();

    // Stamp a plowed horizontal lane along z = 0 from x = -20..20
    field.stampPolyline(
      [
        { x: -20, z: 0 },
        { x: 20, z: 0 },
      ],
      3.0,
      SURFACE_FIELD_CHANNELS.PLOWED,
      1.0,
      0.35,
    );
    // Stamp tire wear track along z = -0.8
    field.stampPolyline(
      [
        { x: -20, z: -0.8 },
        { x: 20, z: -0.8 },
      ],
      0.7,
      SURFACE_FIELD_CHANNELS.TIRE_WEAR,
      0.9,
      0.4,
    );
    // Stamp puddle basin at (5, 2)
    field.stampCircle(5, 2, 2.5, SURFACE_FIELD_CHANNELS.PUDDLE_BASIN, 0.95, 0.4);
    // Stamp shelter canopy polygon at [10..18] x [10..18] with smooth 1.6m feather
    field.stampPolygon(
      [
        { x: 10, z: 10 },
        { x: 18, z: 10 },
        { x: 18, z: 18 },
        { x: 10, z: 18 },
      ],
      SURFACE_FIELD_CHANNELS.SHELTER,
      1.0,
      1.6,
    );
    field.commit();

    expect(field.sampleCPU(0, 0).plowed).toBeGreaterThan(0.9);
    expect(field.sampleCPU(0, 12).plowed).toBe(0);
    expect(field.sampleCPU(0, -0.8).tireWear).toBeGreaterThan(0.75);
    expect(field.sampleCPU(5, 2).puddleBasin).toBeGreaterThan(0.85);
    expect(field.sampleCPU(14, 14).shelter).toBeCloseTo(1.0, 1);
    expect(field.sampleCPU(10, 14).shelter).toBeGreaterThan(0.05);
    expect(field.sampleCPU(10, 14).shelter).toBeLessThan(0.95);
    expect(field.sampleCPU(-14, -14).shelter).toBe(0);

    field.dispose();
  });

  it('enhances Three.js WebGPU materials and Webnite customizers cleanly with zero-recompile uniforms', () => {
    const substrate = new SubstrateSystem({
      initialState: {
        snowAmount: 0.75,
        snowThicknessMeters: 0.22,
        wetness: 0.4,
        rainIntensity: 0.2,
        puddleAmount: 0.5,
        roadWear: 0.8,
      },
    });

    const roadMat = new MeshStandardNodeMaterial({ color: '#3b4047', roughness: 0.85 });
    substrate.enhanceMaterial(roadMat, { preset: 'asphalt_road' });
    expect(roadMat.colorNode).not.toBeNull();
    expect(roadMat.roughnessNode).not.toBeNull();
    expect(roadMat.normalNode).not.toBeNull();
    expect(roadMat.positionNode).not.toBeNull(); // 3D snow displacement active!

    const wallMat = new MeshStandardNodeMaterial({ color: '#b4725a', roughness: 0.88 });
    substrate.enhanceMaterial(wallMat, { preset: 'building_wall' });
    expect(wallMat.positionNode).toBeNull(); // Vertical walls keep zero displacement!

    const webniteMat = new MeshStandardNodeMaterial({ color: '#88929b', roughness: 0.5 });
    const customizer = substrate.createWebniteCustomizer({ preset: 'metal_prop' });
    customizer(webniteMat, {});
    expect(webniteMat.colorNode).not.toBeNull();
    expect(substrate.getEnhancedMaterialCount()).toBe(3);

    // State & visualization toggles mutate persistent uniforms cleanly
    substrate.setState({ snowAmount: 1.5, snowThicknessMeters: -0.5 });
    expect(substrate.getState().snowAmount).toBe(1);
    expect(substrate.getState().snowThicknessMeters).toBe(0);

    substrate.setVisualizationMode('snow_displacement');
    expect(substrate.getVisualizationMode()).toBe('snow_displacement');
    expect(substrate.uVizMode.value).toBe(2);

    substrate.setEnabled(false);
    expect(substrate.uEnabled.value).toBe(0);
    substrate.setEnabled(true);
    expect(substrate.uEnabled.value).toBe(1);

    substrate.update(0.016);
    expect(substrate.uTime.value).toBeCloseTo(0.016, 4);

    // Verify preset defaults & useEdgeTaper ergonomics
    expect(resolveSubstrateProfile({ preset: 'asphalt_road' }).respectPlowedLanes).toBe(true);
    expect(resolveSubstrateProfile({ preset: 'asphalt_road' }).snowHeightInfluence).toBeLessThan(
      resolveSubstrateProfile({ preset: 'roof' }).snowHeightInfluence,
    );
    expect(resolveSubstrateProfile({ preset: 'roof' }).allowSnowDisplacement).toBe(true);
    expect(resolveSubstrateProfile({ preset: 'roof' }).respectShelter).toBe(false);
    expect(resolveSubstrateProfile({ preset: 'concrete_sidewalk' }).respectShelter).toBe(true);
    expect(resolveSubstrateProfile({ preset: 'terrain_turf' }).snowDisplacementScale).toBeLessThanOrEqual(
      resolveSubstrateProfile({ preset: 'asphalt_road' }).snowDisplacementScale,
    );
    expect(resolveSubstrateProfile({ preset: 'vehicle_body' }).allowSnowDisplacement).toBe(false);
    const taperedVehicle = resolveSubstrateProfile({ preset: 'vehicle_body', useEdgeTaper: true });
    expect(taperedVehicle.allowSnowDisplacement).toBe(true);
    expect(taperedVehicle.snowDisplacementScale).toBeGreaterThan(0);
    expect(
      resolveSubstrateProfile({ preset: 'vehicle_body', useEdgeTaper: true, allowSnowDisplacement: false })
        .allowSnowDisplacement,
    ).toBe(false);

    // Opt-in sidewalkJoints modifier compiles cleanly without affecting default presets
    expect(resolveSubstrateProfile({ preset: 'concrete_sidewalk' }).sidewalkJoints).toBeUndefined();
    const swJointMat = new MeshStandardNodeMaterial({ color: '#d8d6d0', roughness: 0.8 });
    substrate.enhanceMaterial(swJointMat, {
      preset: 'concrete_sidewalk',
      sidewalkJoints: { slabLengthMeters: 1.55, curbWidthMeters: 0.22 },
    });
    expect(swJointMat.colorNode).not.toBeNull();
    expect(swJointMat.normalNode).not.toBeNull();
    swJointMat.dispose();

    const carMat = new MeshStandardNodeMaterial({ color: '#b83b32', roughness: 0.3 });
    substrate.enhanceMaterial(carMat, { preset: 'vehicle_body', useEdgeTaper: true });
    expect(carMat.positionNode).not.toBeNull();

    // Binding & clearing optional 4K snow PBR textures (both separate and packed RH!) works without rebuilding nodes
    const dummySnow = new THREE.DataTexture(new Uint8Array([240, 244, 250, 255]), 1, 1);
    const prevRoadColor = roadMat.colorNode;
    const prevRoadNormal = roadMat.normalNode;
    substrate.setSnowTextures({
      albedo: dummySnow,
      normal: dummySnow,
      roughnessHeight: dummySnow,
      tileMeters: 3.4,
      normalScale: 1.4,
    });
    expect(roadMat.colorNode).toBe(prevRoadColor);
    expect(roadMat.normalNode).toBe(prevRoadNormal);
    substrate.setSnowTextures({
      albedo: dummySnow,
      normal: dummySnow,
      roughness: dummySnow,
      height: dummySnow,
    });
    expect(roadMat.colorNode).toBe(prevRoadColor);
    substrate.setSnowTextures(null);

    // Exported hexagonal stochastic tiling utilities compose cleanly into TSL graphs
    const stochTex = texture(dummySnow);
    const tile = buildStochasticTiling(uv());
    expect(sampleStochastic(stochTex, tile)).toBeDefined();
    expect(sampleStochasticNormal(stochTex, tile)).toBeDefined();
    dummySnow.dispose();

    expect(resolveSubstrateProfile({ preset: 'asphalt_road' }).receiveDecals).toBe(true);
    expect(resolveSubstrateProfile({ preset: 'vehicle_body' }).receiveDecals).toBe(false);
    expect(resolveSubstrateProfile({ preset: 'roof' }).receiveDecals).toBe(false);

    // Projected PBR decal registry & ribbon stamper
    const decals = new WorldDecalSystem({ maxDecals: 16 });
    const dummyAtlas = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
    decals.setAtlas({ albedo: dummyAtlas, normal: dummyAtlas, rmh: dummyAtlas });
    expect(decals.resources.uHasAtlas.value).toBe(1);
    expect(decals.resources.uHasNormalAtlas.value).toBe(1);
    expect(decals.resources.uHasRmhAtlas.value).toBe(1);

    const rect = makeGridAtlasRect(2, 1, 4, 2, 0.004);
    expect(rect.u).toBeCloseTo(0.504, 3);
    expect(rect.v).toBeCloseTo(0.004, 3);
    expect(rect.w).toBeCloseTo(0.242, 3);
    expect(rect.h).toBeCloseTo(0.492, 3);

    const stamped = decals.stampRibbon(
      [
        { x: 0, z: 0 },
        { x: 0, z: 10 },
      ],
      { y: 0.05, width: 0.4, dashLength: 2.0, gapLength: 0.5, atlasRect: rect },
    );
    expect(stamped).toBeGreaterThanOrEqual(4);
    decals.commit();
    expect(decals.resources.uDecalCount.value).toBe(stamped);
    decals.clear();
    decals.commit();
    expect(decals.resources.uDecalCount.value).toBe(0);
    decals.dispose();
    dummyAtlas.dispose();

    substrate.setVisualizationMode('decals');
    expect(substrate.getVisualizationMode()).toBe('decals');
    expect(substrate.uVizMode.value).toBe(5);

    carMat.dispose();

    roadMat.dispose();
    wallMat.dispose();
    webniteMat.dispose();
    substrate.dispose();
  });

  it('pins boundary/crease vertices to 0 and mounds interior vertices smoothly via applySnowEdgeTaper', () => {
    // 1. Wide flat box (single-quad top face): interior subdivision inserts mound vertices while pinning outer edges!
    const box = new THREE.BoxGeometry(8, 3, 6);
    applySnowEdgeTaper(box, {
      taperDistanceMeters: 0.9,
      subdivideUpward: true,
      maxInteriorEdgeMeters: 2.2,
    });
    const pos = box.getAttribute('position') as THREE.BufferAttribute;
    const weights = box.getAttribute(SNOW_EDGE_WEIGHT_ATTR) as THREE.BufferAttribute;
    const grads = box.getAttribute(SNOW_MOUND_GRAD_ATTR) as THREE.BufferAttribute;
    expect(weights).toBeDefined();
    expect(weights.count).toBe(pos.count);
    expect(grads).toBeDefined();
    expect(grads.count).toBe(pos.count);
    expect(grads.itemSize).toBe(3);

    let maxInteriorWeight = 0;
    let boundaryVertsChecked = 0;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      const w = weights.getX(i);
      expect(Number.isFinite(w)).toBe(true);
      expect(w).toBeGreaterThanOrEqual(0);
      expect(w).toBeLessThanOrEqual(1);
      // Every vertex on the outer roof perimeter (|x|==4 or |z|==3) must stay pinned at exactly 0!
      if (y > 1.4 && (Math.abs(Math.abs(x) - 4) < 0.01 || Math.abs(Math.abs(z) - 3) < 0.01)) {
        expect(w).toBe(0);
        boundaryVertsChecked++;
      } else if (y > 1.4) {
        if (w > maxInteriorWeight) maxInteriorWeight = w;
      }
    }
    expect(boundaryVertsChecked).toBeGreaterThanOrEqual(4);
    expect(maxInteriorWeight).toBeGreaterThan(0.8);

    // 2. Narrow parapet trim strip (0.25m wide): all perimeter edges stay pinned at 0,
    //    and any interior centerline vertex stays gently capped (< 0.1)!
    const trim = new THREE.BoxGeometry(0.25, 0.2, 6);
    applySnowEdgeTaper(trim, { taperDistanceMeters: 0.85, subdivideUpward: true });
    const trimP = trim.getAttribute('position') as THREE.BufferAttribute;
    const trimW = trim.getAttribute(SNOW_EDGE_WEIGHT_ATTR) as THREE.BufferAttribute;
    for (let i = 0; i < trimW.count; i++) {
      const onEdge = Math.abs(Math.abs(trimP.getX(i)) - 0.125) < 0.005 || Math.abs(Math.abs(trimP.getZ(i)) - 3) < 0.005;
      if (onEdge) expect(trimW.getX(i)).toBe(0);
      else expect(trimW.getX(i)).toBeLessThan(0.1);
    }

    box.dispose();
    trim.dispose();
  });

  it('captures surface heights and progressively averages rigid steps via WorldSnowEnvelope', () => {
    const env = new WorldSnowEnvelope({ resolution: 64, minX: -10, minZ: -10, spanMeters: 20 });

    // Ground plane at y = 0 + raised 0.30m curb/sidewalk slab on x in [0, 4]
    const groundGeo = new THREE.PlaneGeometry(20, 20, 4, 4);
    groundGeo.rotateX(-Math.PI / 2);
    const ground = new THREE.Mesh(groundGeo);

    const curbGeo = new THREE.BoxGeometry(4, 0.3, 16);
    const curb = new THREE.Mesh(curbGeo);
    curb.position.set(2, 0.15, 0);

    // Tall 4m wall far away on x in [-8, -6] should NOT smear onto the adjacent ground (exceeds maxStepMeters)
    const wallGeo = new THREE.BoxGeometry(2, 4.0, 10);
    const wall = new THREE.Mesh(wallGeo);
    wall.position.set(-7, 2.0, 0);

    env.captureFromObjects([ground, curb, wall], {
      maxStepMeters: 1.0,
      mediumBlurMeters: 0.7,
      wideBlurMeters: 1.8,
    });

    expect(env.resources.uHasEnvelope.value).toBe(1);
    const onCurb = env.sampleCPU(2.0, 0);
    const justOutsideCurb = env.sampleCPU(-0.2, 0);
    const farGround = env.sampleCPU(8.0, 0);
    const nextToTallWall = env.sampleCPU(-5.6, 0);

    expect(onCurb.valid).toBe(1);
    expect(onCurb.base).toBeCloseTo(0.3, 2);
    expect(justOutsideCurb.base).toBeCloseTo(0.0, 2);
    // Medium & wide diffusion progressively lift the ground just outside the 30cm curb!
    expect(justOutsideCurb.medium).toBeGreaterThan(0.05);
    expect(justOutsideCurb.wide).toBeGreaterThan(justOutsideCurb.medium * 0.8);
    expect(farGround.wide).toBeCloseTo(0.0, 2);
    // Bilateral clamp prevents the 4m tall wall from pulling adjacent ground upward
    expect(nextToTallWall.wide).toBeLessThan(0.05);

    groundGeo.dispose();
    curbGeo.dispose();
    wallGeo.dispose();
    env.dispose();
  });

  it('bins projected decals into the 64x64 spatial acceleration grid with exact overflow handling', () => {
    const decals = new WorldDecalSystem({ maxDecals: 64 });
    const rect = makeGridAtlasRect(0, 0, 4, 2);

    // Stamp a curved road centerline ribbon + two sparse decals
    const pts = Array.from({ length: 16 }, (_, i) => ({ x: Math.sin(i * 0.2) * 2, z: -15 + i * 2 }));
    const ribbonCount = decals.stampRibbon(pts, {
      y: 0.05,
      width: 0.4,
      dashLength: 2.0,
      gapLength: 1.0,
      atlasRect: rect,
    });
    expect(ribbonCount).toBeGreaterThan(5);
    decals.addDecal({ x: 3.5, y: 0.05, z: 4.0, width: 1.0, length: 1.0, atlasRect: rect });
    decals.commit();

    const stats = decals.getSpatialGridStats();
    expect(stats.totalCells).toBe(64 * 64);
    expect(stats.occupiedCells).toBeGreaterThan(0);
    // Most cells remain empty so fragments execute 0 decal iterations
    expect(stats.occupiedCells).toBeLessThan(stats.totalCells * 0.35);
    expect(stats.overflowCells).toBe(0);
    expect(stats.maxPerCell).toBeGreaterThanOrEqual(1);
    expect(stats.maxPerCell).toBeLessThanOrEqual(4);

    // Tight world-XZ bounds cover the decals with positive inverse spans
    const gb = decals.resources.uGridBounds.value;
    expect(gb.z).toBeGreaterThan(0);
    expect(gb.w).toBeGreaterThan(0);

    // Stack 5 decals on the exact same spot -> triggers exact overflow sentinel (-2.0) on those cells
    for (let k = 0; k < 5; k++) {
      decals.addDecal({ x: 0.0, y: 0.05, z: 0.0, width: 1.2, length: 1.2, atlasRect: rect });
    }
    decals.commit();
    const overflowStats = decals.getSpatialGridStats();
    expect(overflowStats.overflowCells).toBeGreaterThan(0);

    decals.clear();
    decals.commit();
    expect(decals.getCount()).toBe(0);
    expect(decals.getSpatialGridStats().occupiedCells).toBe(0);

    decals.dispose();
  });

  it('supports runtime distance-LOD uniform tuning and per-decal maxDistance / wearHardCut encoding', () => {
    const sub = new SubstrateSystem({
      lod: {
        stochasticSingleTapMeters: 48,
        decalReliefMaxMeters: 30,
        decalNormalMaxMeters: 60,
        decalCullMaxMeters: 140,
        rippleMaxMeters: 45,
        snowMicroNormalMaxMeters: 55,
      },
    });
    expect(sub.uStochasticLodMeters.value).toBe(48);
    expect(sub.uDecalReliefMax.value).toBe(30);
    expect(sub.uDecalNormalMax.value).toBe(60);
    expect(sub.uDecalCullMax.value).toBe(140);
    expect(sub.uRippleMax.value).toBe(45);
    expect(sub.uSnowMicroNormalMax.value).toBe(55);

    sub.setLodConfig({ decalCullMaxMeters: 200, rippleMaxMeters: 60 });
    expect(sub.getLodConfig().decalCullMaxMeters).toBe(200);
    expect(sub.uDecalCullMax.value).toBe(200);
    expect(sub.uRippleMax.value).toBe(60);

    // Verify binary wearHardCut encodes negative signed threshold & maxDistance in Texel 5
    const idx = sub.decals.addDecal({
      x: 1,
      y: 0,
      z: 2,
      width: 2,
      length: 2,
      wearThreshold: 0.45,
      wearHardCut: true,
      maxDistance: 75,
    });
    expect(idx).toBe(0);
    sub.decals.commit();
    const raw = sub.decals.resources.dataTexture.image.data as Float32Array;
    const texel5Offset = (sub.decals.resources.gridRes * sub.decals.resources.gridRes + 5) * 4;
    expect(raw[texel5Offset + 2]).toBeCloseTo(-0.45, 4);
    expect(raw[texel5Offset + 3]).toBeCloseTo(75, 4);

    sub.dispose();
  });

  it('supports buildingWeathering masonry styles, cracks, roof patina, and vertical addWallDecal projection', () => {
    const sub = new SubstrateSystem();

    const rawBrickMat = new MeshStandardNodeMaterial({ color: '#9c4b39', roughness: 0.85 });
    sub.enhanceMaterial(rawBrickMat, {
      preset: 'building_wall',
      buildingWeathering: {
        masonryStyle: 'raw_brick',
        mortarColor: '#a8a296',
        dirtStrength: 0.65,
        rainStreakStrength: 0.35,
        crackStrength: 0.3,
      },
    });
    expect(rawBrickMat.colorNode).not.toBeNull();
    expect(rawBrickMat.normalNode).not.toBeNull();

    const paintedBrickMat = new MeshStandardNodeMaterial({ color: '#c4b8a4', roughness: 0.72 });
    sub.enhanceMaterial(paintedBrickMat, {
      preset: 'building_wall',
      buildingWeathering: {
        masonryStyle: 'painted_brick',
        paintWearStrength: 0.25,
        undercoatColor: '#8d4c3b',
        dirtStrength: 0.5,
      },
    });
    expect(paintedBrickMat.colorNode).not.toBeNull();
    expect(paintedBrickMat.normalNode).not.toBeNull();

    const roofMat = new MeshStandardNodeMaterial({ color: '#50565c', roughness: 0.8 });
    sub.enhanceMaterial(roofMat, {
      preset: 'roof',
      buildingWeathering: {
        dirtStrength: 0,
        rainStreakStrength: 0,
        roofPatinaStrength: 0.55,
      },
    });
    expect(roofMat.colorNode).not.toBeNull();

    // Vertical wall decal encodes surfaceMask === 1.0, yaw from outward normal, and halfHeightY = height / 2
    const wallIdx = sub.decals.addWallDecal({
      x: 4,
      y: 2.2,
      z: -3,
      width: 2.4,
      height: 3.0,
      depth: 0.5,
      normalX: 1,
      normalZ: 0,
      opacity: 0.8,
      normalStrength: 0.9,
      heightBias: -0.2,
    });
    expect(wallIdx).toBe(0);
    sub.decals.commit();
    const raw = sub.decals.resources.dataTexture.image.data as Float32Array;
    const baseOff = sub.decals.resources.gridRes * sub.decals.resources.gridRes * 4;
    // Texel 0.w = 1 / halfHeightY = 1 / 1.5
    expect(raw[baseOff + 3]).toBeCloseTo(1 / 1.5, 4);
    // Texel 1: (2/width, 2/depth, cos(PI/2), sin(PI/2))
    expect(raw[baseOff + 4]).toBeCloseTo(2 / 2.4, 4);
    expect(raw[baseOff + 5]).toBeCloseTo(2 / 0.5, 4);
    expect(raw[baseOff + 6]).toBeCloseTo(0, 4);
    expect(raw[baseOff + 7]).toBeCloseTo(1, 4);
    // Texel 4.z = surfaceMask (1.0 = wall)
    expect(raw[baseOff + 18]).toBeCloseTo(1.0, 4);

    rawBrickMat.dispose();
    paintedBrickMat.dispose();
    roofMat.dispose();
    sub.dispose();
  });
});
