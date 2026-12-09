import * as THREE from 'three';
import { MeshStandardNodeMaterial } from 'three/webgpu';
import { describe, expect, it } from 'vitest';
import {
  SNOW_EDGE_WEIGHT_ATTR,
  SURFACE_FIELD_CHANNELS,
  SubstrateSystem,
  WorldSurfaceField,
  applySnowEdgeTaper,
  resolveSubstrateProfile,
} from '../src/lib';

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
    // Stamp shelter canopy polygon at [10..18] x [10..18]
    field.stampPolygon(
      [
        { x: 10, z: 10 },
        { x: 18, z: 10 },
        { x: 18, z: 18 },
        { x: 10, z: 18 },
      ],
      SURFACE_FIELD_CHANNELS.SHELTER,
      1.0,
    );
    field.commit();

    expect(field.sampleCPU(0, 0).plowed).toBeGreaterThan(0.9);
    expect(field.sampleCPU(0, 12).plowed).toBe(0);
    expect(field.sampleCPU(0, -0.8).tireWear).toBeGreaterThan(0.75);
    expect(field.sampleCPU(5, 2).puddleBasin).toBeGreaterThan(0.85);
    expect(field.sampleCPU(14, 14).shelter).toBeCloseTo(1.0, 1);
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

    // Verify preset defaults
    expect(resolveSubstrateProfile({ preset: 'asphalt_road' }).respectPlowedLanes).toBe(true);
    expect(resolveSubstrateProfile({ preset: 'roof' }).allowSnowDisplacement).toBe(true);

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
    expect(weights).toBeDefined();
    expect(weights.count).toBe(pos.count);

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
});
