import * as THREE from 'three';

export const SNOW_EDGE_WEIGHT_ATTR = 'aSnowEdgeWeight';
export const SNOW_MOUND_GRAD_ATTR = 'aSnowMoundGrad';

export interface SnowEdgeTaperOptions {
  /** Minimum upward triangle face normal Y to qualify as snow-bearing (default 0.55). */
  readonly minNormalY?: number;
  /** Cosine threshold below which two adjacent upward faces count as a sharp crease (default 0.72). */
  readonly creaseCos?: number;
  /** Distance in meters from a pinned boundary/crease edge to reach full mound height (default 0.85). */
  readonly taperDistanceMeters?: number;
  /**
   * Subdivide wide interior upward triangles (without ever splitting boundary edges) so coarse
   * roofs, medians, sidewalks & boxes form smooth, watertight 3D snow mounds (default true).
   */
  readonly subdivideUpward?: boolean;
  /** Target maximum interior edge length in meters during interior bisection (default 2.4). */
  readonly maxInteriorEdgeMeters?: number;
  /** Minimum upward triangle area (m^2) eligible for centroid mound insertion (default 0.85). */
  readonly minSubdivideArea?: number;
  /** Maximum interior refinement passes (default 2). */
  readonly maxSubdividePasses?: number;
}

interface Vec3Like {
  x: number;
  y: number;
  z: number;
}

interface BoundarySeg {
  ax: number;
  ay: number;
  az: number;
  bx: number;
  by: number;
  bz: number;
}

function quantizePosKey(x: number, y: number, z: number): string {
  const qx = Math.round(x * 200);
  const qy = Math.round(y * 200);
  const qz = Math.round(z * 200);
  return `${qx},${qy},${qz}`;
}

function makeEdgeKey(a: number, b: number): string {
  return a < b ? `${a}_${b}` : `${b}_${a}`;
}

interface ClosestSegResult {
  distSq: number;
  dx: number;
  dy: number;
  dz: number;
}

function closestPointOnSegment3D(
  px: number,
  py: number,
  pz: number,
  s: BoundarySeg,
  out: ClosestSegResult,
): void {
  const sdx = s.bx - s.ax;
  const sdy = s.by - s.ay;
  const sdz = s.bz - s.az;
  const lenSq = sdx * sdx + sdy * sdy + sdz * sdz;
  if (lenSq < 1e-10) {
    const ex = px - s.ax;
    const ey = py - s.ay;
    const ez = pz - s.az;
    out.distSq = ex * ex + ey * ey + ez * ez;
    out.dx = ex;
    out.dy = ey;
    out.dz = ez;
    return;
  }
  let t = ((px - s.ax) * sdx + (py - s.ay) * sdy + (pz - s.az) * sdz) / lenSq;
  if (t < 0) t = 0;
  else if (t > 1) t = 1;
  const ex = px - (s.ax + sdx * t);
  const ey = py - (s.ay + sdy * t);
  const ez = pz - (s.az + sdz * t);
  out.distSq = ex * ex + ey * ey + ez * ez;
  out.dx = ex;
  out.dy = ey;
  out.dz = ez;
}

/**
 * Prepares any Three.js `BufferGeometry` (buildings, pitched/flat roofs, sidewalks, medians,
 * terrain, boxes, or props) for watertight, edge-tapered 3D snow mound deformation!
 *
 * - Detects every upward-facing boundary edge, vertical-wall seam, and sharp ridge crease using
 *   quantized 3D positions (so even split-normal / hard-edged architectural meshes stay sealed!).
 * - Optionally refines wide upward-facing surfaces strictly in their interior (never splitting
 *   boundary edges, so zero T-junctions can ever form against vertical walls or curbs).
 * - Writes a per-vertex `aSnowEdgeWeight` attribute in `[0, 1]`:
 *     - `0.0` at every boundary, curb, roof edge, trim strip, and vertical-wall seam
 *     - Smoothly ramping up to `1.0` toward the interior over `taperDistanceMeters` so snow
 *       mounds organically on top of whatever surface it sits on without floating or tearing!
 *
 * Mutates `geometry` in place and returns it for convenient chaining.
 */
export function applySnowEdgeTaper<T extends THREE.BufferGeometry>(
  geometry: T,
  options: SnowEdgeTaperOptions = {},
): T {
  const posAttr = geometry.getAttribute('position') as THREE.BufferAttribute | undefined;
  if (!posAttr || posAttr.count < 3) {
    if (posAttr) {
      geometry.setAttribute(
        SNOW_EDGE_WEIGHT_ATTR,
        new THREE.BufferAttribute(new Float32Array(posAttr.count), 1),
      );
      geometry.setAttribute(
        SNOW_MOUND_GRAD_ATTR,
        new THREE.BufferAttribute(new Float32Array(posAttr.count * 3), 3),
      );
    }
    return geometry;
  }

  const minNormalY = options.minNormalY ?? 0.55;
  const creaseCos = options.creaseCos ?? 0.72;
  const taperDist = Math.max(0.08, options.taperDistanceMeters ?? 0.85);
  const subdivideUpward = options.subdivideUpward ?? true;
  const maxInteriorEdge = Math.max(0.4, options.maxInteriorEdgeMeters ?? 2.4);
  const minSubdivideArea = Math.max(0.05, options.minSubdivideArea ?? 0.85);
  const maxPasses = Math.max(0, Math.min(3, options.maxSubdividePasses ?? 2));

  // Extract indexed triangles (preserving multi-material groups cleanly!)
  const origIdx = geometry.getIndex();
  const normAttr = geometry.getAttribute('normal') as THREE.BufferAttribute | undefined;
  const uvAttr = geometry.getAttribute('uv') as THREE.BufferAttribute | undefined;
  const colAttr = geometry.getAttribute('color') as THREE.BufferAttribute | undefined;
  const colItemSize = colAttr ? colAttr.itemSize : 0;

  const vertCount0 = posAttr.count;
  const posArr: number[] = [];
  const normArr: number[] = [];
  const uvArr: number[] = [];
  const colArr: number[] = [];

  for (let i = 0; i < vertCount0; i++) {
    posArr.push(posAttr.getX(i), posAttr.getY(i), posAttr.getZ(i));
    if (normAttr) {
      normArr.push(normAttr.getX(i), normAttr.getY(i), normAttr.getZ(i));
    }
    if (uvAttr) {
      uvArr.push(uvAttr.getX(i), uvAttr.getY(i));
    }
    if (colAttr) {
      colArr.push(colAttr.getX(i), colAttr.getY(i), colAttr.getZ(i));
      if (colItemSize === 4) colArr.push(colAttr.getW(i));
    }
  }

  // Group triangles by original material group so we reconstruct exact groups afterward
  interface TriGroup {
    materialIndex: number;
    indices: number[];
  }
  const origGroups = geometry.groups;
  const totalIdxCount = origIdx ? origIdx.count : vertCount0;
  const triGroups: TriGroup[] = [];

  if (origGroups.length > 0) {
    for (const g of origGroups) {
      const indices: number[] = [];
      const start = Math.max(0, g.start);
      const end = Math.min(totalIdxCount, g.start + g.count);
      for (let k = start; k + 2 < end; k += 3) {
        const a = origIdx ? origIdx.getX(k) : k;
        const b = origIdx ? origIdx.getX(k + 1) : k + 1;
        const c = origIdx ? origIdx.getX(k + 2) : k + 2;
        indices.push(a, b, c);
      }
      triGroups.push({ materialIndex: g.materialIndex ?? 0, indices });
    }
  } else {
    const indices: number[] = [];
    for (let k = 0; k + 2 < totalIdxCount; k += 3) {
      const a = origIdx ? origIdx.getX(k) : k;
      const b = origIdx ? origIdx.getX(k + 1) : k + 1;
      const c = origIdx ? origIdx.getX(k + 2) : k + 2;
      indices.push(a, b, c);
    }
    triGroups.push({ materialIndex: 0, indices });
  }

  // Map every vertex index to a canonical quantized 3D position ID (merges split-normal seams!)
  const posKeyToCanon = new Map<string, number>();
  const canonPositions: Vec3Like[] = [];
  const vertToCanon: number[] = [];

  const getCanon = (vi: number): number => {
    const existing = vertToCanon[vi];
    if (existing !== undefined) return existing;
    const x = posArr[vi * 3];
    const y = posArr[vi * 3 + 1];
    const z = posArr[vi * 3 + 2];
    const key = quantizePosKey(x, y, z);
    let cid = posKeyToCanon.get(key);
    if (cid === undefined) {
      cid = canonPositions.length;
      posKeyToCanon.set(key, cid);
      canonPositions.push({ x, y, z });
    }
    vertToCanon[vi] = cid;
    return cid;
  };

  for (let i = 0; i < vertCount0; i++) getCanon(i);

  const appendLerpedVert = (a: number, b: number, t: number): number => {
    const idx = posArr.length / 3;
    const inv = 1 - t;
    const x = posArr[a * 3] * inv + posArr[b * 3] * t;
    const y = posArr[a * 3 + 1] * inv + posArr[b * 3 + 1] * t;
    const z = posArr[a * 3 + 2] * inv + posArr[b * 3 + 2] * t;
    posArr.push(x, y, z);
    if (normAttr) {
      const nx = normArr[a * 3] * inv + normArr[b * 3] * t;
      const ny = normArr[a * 3 + 1] * inv + normArr[b * 3 + 1] * t;
      const nz = normArr[a * 3 + 2] * inv + normArr[b * 3 + 2] * t;
      const len = Math.hypot(nx, ny, nz) || 1;
      normArr.push(nx / len, ny / len, nz / len);
    }
    if (uvAttr) {
      uvArr.push(
        uvArr[a * 2] * inv + uvArr[b * 2] * t,
        uvArr[a * 2 + 1] * inv + uvArr[b * 2 + 1] * t,
      );
    }
    if (colAttr) {
      for (let c = 0; c < colItemSize; c++) {
        colArr.push(colArr[a * colItemSize + c] * inv + colArr[b * colItemSize + c] * t);
      }
    }
    getCanon(idx);
    return idx;
  };

  const appendCentroidVert = (a: number, b: number, c: number): number => {
    const idx = posArr.length / 3;
    const third = 1 / 3;
    posArr.push(
      (posArr[a * 3] + posArr[b * 3] + posArr[c * 3]) * third,
      (posArr[a * 3 + 1] + posArr[b * 3 + 1] + posArr[c * 3 + 1]) * third,
      (posArr[a * 3 + 2] + posArr[b * 3 + 2] + posArr[c * 3 + 2]) * third,
    );
    if (normAttr) {
      const nx = normArr[a * 3] + normArr[b * 3] + normArr[c * 3];
      const ny = normArr[a * 3 + 1] + normArr[b * 3 + 1] + normArr[c * 3 + 1];
      const nz = normArr[a * 3 + 2] + normArr[b * 3 + 2] + normArr[c * 3 + 2];
      const len = Math.hypot(nx, ny, nz) || 1;
      normArr.push(nx / len, ny / len, nz / len);
    }
    if (uvAttr) {
      uvArr.push(
        (uvArr[a * 2] + uvArr[b * 2] + uvArr[c * 2]) * third,
        (uvArr[a * 2 + 1] + uvArr[b * 2 + 1] + uvArr[c * 2 + 1]) * third,
      );
    }
    if (colAttr) {
      for (let k = 0; k < colItemSize; k++) {
        colArr.push(
          (colArr[a * colItemSize + k] +
            colArr[b * colItemSize + k] +
            colArr[c * colItemSize + k]) *
            third,
        );
      }
    }
    getCanon(idx);
    return idx;
  };

  // Helper: classify every canonical edge across all triangles (pinned boundary/crease vs smooth interior)
  interface EdgeInfo {
    ca: number;
    cb: number;
    upCount: number;
    nonUpCount: number;
    firstNx: number;
    firstNy: number;
    firstNz: number;
    hasCrease: boolean;
  }

  const analyzeEdges = (): {
    edges: Map<string, EdgeInfo>;
    pinnedCanons: Set<number>;
    boundarySegs: BoundarySeg[];
  } => {
    const edges = new Map<string, EdgeInfo>();

    for (const grp of triGroups) {
      const ind = grp.indices;
      for (let i = 0; i + 2 < ind.length; i += 3) {
        const a = ind[i];
        const b = ind[i + 1];
        const c = ind[i + 2];
        const ax = posArr[a * 3], ay = posArr[a * 3 + 1], az = posArr[a * 3 + 2];
        const bx = posArr[b * 3], by = posArr[b * 3 + 1], bz = posArr[b * 3 + 2];
        const cx = posArr[c * 3], cy = posArr[c * 3 + 1], cz = posArr[c * 3 + 2];
        const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
        const nx = e1y * e2z - e1z * e2y;
        const ny = e1z * e2x - e1x * e2z;
        const nz = e1x * e2y - e1y * e2x;
        const len = Math.hypot(nx, ny, nz);
        if (len < 1e-8) continue;
        const invL = 1 / len;
        const fnx = nx * invL, fny = ny * invL, fnz = nz * invL;
        const isUp = fny >= minNormalY;

        const ca = vertToCanon[a];
        const cb = vertToCanon[b];
        const cc = vertToCanon[c];
        const pairs: [number, number][] = [
          [ca, cb],
          [cb, cc],
          [cc, ca],
        ];
        for (const [p0, p1] of pairs) {
          if (p0 === p1) continue;
          const ek = makeEdgeKey(p0, p1);
          let info = edges.get(ek);
          if (!info) {
            info = {
              ca: p0 < p1 ? p0 : p1,
              cb: p0 < p1 ? p1 : p0,
              upCount: 0,
              nonUpCount: 0,
              firstNx: fnx,
              firstNy: fny,
              firstNz: fnz,
              hasCrease: false,
            };
            edges.set(ek, info);
          } else {
            const dot = info.firstNx * fnx + info.firstNy * fny + info.firstNz * fnz;
            if (dot < creaseCos) info.hasCrease = true;
          }
          if (isUp) info.upCount++;
          else info.nonUpCount++;
        }
      }
    }

    const pinnedCanons = new Set<number>();
    const boundarySegs: BoundarySeg[] = [];
    for (const info of edges.values()) {
      if (info.upCount === 0) continue;
      // An upward surface edge is a pinned boundary/crease if it borders a vertical/steep face,
      // is an open mesh perimeter edge (upCount < 2), or forms a sharp crease!
      if (info.nonUpCount > 0 || info.upCount < 2 || info.hasCrease) {
        pinnedCanons.add(info.ca);
        pinnedCanons.add(info.cb);
        const pa = canonPositions[info.ca];
        const pb = canonPositions[info.cb];
        boundarySegs.push({
          ax: pa.x,
          ay: pa.y,
          az: pa.z,
          bx: pb.x,
          by: pb.y,
          bz: pb.z,
        });
      }
    }
    return { edges, pinnedCanons, boundarySegs };
  };

  let modifiedTopology = false;

  // Step 1: Interior-only subdivision of wide upward surfaces (never splits boundary edges!)
  if (subdivideUpward && maxPasses > 0) {
    const maxEdgeSq = maxInteriorEdge * maxInteriorEdge;

    for (let pass = 0; pass < maxPasses; pass++) {
      const { edges } = analyzeEdges();
      // Cache shared midpoint vertices by vertex-index pair AND canonical edge key
      // so adjacent triangles splitting the same smooth interior edge stay 100% conformant!
      const splitMidpoint = new Map<string, number>();
      let didSplit = false;

      const isSmoothInteriorEdge = (va: number, vb: number): boolean => {
        const ca = vertToCanon[va];
        const cb = vertToCanon[vb];
        if (ca === cb) return false;
        const info = edges.get(makeEdgeKey(ca, cb));
        if (!info) return false;
        return info.upCount === 2 && info.nonUpCount === 0 && !info.hasCrease;
      };

      const edgeLenSq = (va: number, vb: number): number => {
        const dx = posArr[vb * 3] - posArr[va * 3];
        const dy = posArr[vb * 3 + 1] - posArr[va * 3 + 1];
        const dz = posArr[vb * 3 + 2] - posArr[va * 3 + 2];
        return dx * dx + dy * dy + dz * dz;
      };

      const getOrCreateMid = (va: number, vb: number): number => {
        const key = makeEdgeKey(va, vb);
        const existing = splitMidpoint.get(key);
        if (existing !== undefined) return existing;
        const m = appendLerpedVert(va, vb, 0.5);
        splitMidpoint.set(key, m);
        return m;
      };

      for (const grp of triGroups) {
        const ind = grp.indices;
        const nextInd: number[] = [];
        for (let i = 0; i + 2 < ind.length; i += 3) {
          const a = ind[i];
          const b = ind[i + 1];
          const c = ind[i + 2];

          const ax = posArr[a * 3], ay = posArr[a * 3 + 1], az = posArr[a * 3 + 2];
          const bx = posArr[b * 3], by = posArr[b * 3 + 1], bz = posArr[b * 3 + 2];
          const cx = posArr[c * 3], cy = posArr[c * 3 + 1], cz = posArr[c * 3 + 2];
          const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
          const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
          const nx = e1y * e2z - e1z * e2y;
          const ny = e1z * e2x - e1x * e2z;
          const nz = e1x * e2y - e1y * e2x;
          const doubleArea = Math.hypot(nx, ny, nz);
          const isUp = doubleArea > 1e-8 && ny / doubleArea >= minNormalY;

          if (!isUp) {
            nextInd.push(a, b, c);
            continue;
          }

          const sAB = isSmoothInteriorEdge(a, b) && edgeLenSq(a, b) > maxEdgeSq;
          const sBC = isSmoothInteriorEdge(b, c) && edgeLenSq(b, c) > maxEdgeSq;
          const sCA = isSmoothInteriorEdge(c, a) && edgeLenSq(c, a) > maxEdgeSq;
          const count = (sAB ? 1 : 0) + (sBC ? 1 : 0) + (sCA ? 1 : 0);

          if (count === 0) {
            nextInd.push(a, b, c);
          } else if (count === 3) {
            const mAB = getOrCreateMid(a, b);
            const mBC = getOrCreateMid(b, c);
            const mCA = getOrCreateMid(c, a);
            nextInd.push(a, mAB, mCA, mAB, b, mBC, mCA, mBC, c, mAB, mBC, mCA);
            didSplit = true;
          } else if (count === 2) {
            // Rotate so the unsplit edge is (v0, v1) and split edges are (v1, v2) and (v2, v0)
            let v0 = a, v1 = b, v2 = c;
            if (!sBC) {
              v0 = b; v1 = c; v2 = a;
            } else if (!sCA) {
              v0 = c; v1 = a; v2 = b;
            }
            const m12 = getOrCreateMid(v1, v2);
            const m20 = getOrCreateMid(v2, v0);
            nextInd.push(v2, m20, m12, v0, v1, m12, v0, m12, m20);
            didSplit = true;
          } else {
            // Exactly 1 interior edge split: bisect into 2 conformant triangles
            let v0 = a, v1 = b, v2 = c;
            if (sBC) {
              v0 = b; v1 = c; v2 = a;
            } else if (sCA) {
              v0 = c; v1 = a; v2 = b;
            }
            const m01 = getOrCreateMid(v0, v1);
            nextInd.push(v0, m01, v2, m01, v1, v2);
            didSplit = true;
          }
        }
        grp.indices = nextInd;
      }

      if (didSplit) modifiedTopology = true;
      else break;
    }

    // Step 1b: For wide upward triangles whose 3 vertices ALL sit on pinned boundary edges
    // (e.g. a narrow roof wing or sidewalk strip), insert an interior centroid mound vertex
    // (splitting 1 tri -> 3 tris without touching any boundary edge!)
    const { pinnedCanons } = analyzeEdges();
    for (const grp of triGroups) {
      const ind = grp.indices;
      const nextInd: number[] = [];
      for (let i = 0; i + 2 < ind.length; i += 3) {
        const a = ind[i];
        const b = ind[i + 1];
        const c = ind[i + 2];
        const ax = posArr[a * 3], ay = posArr[a * 3 + 1], az = posArr[a * 3 + 2];
        const bx = posArr[b * 3], by = posArr[b * 3 + 1], bz = posArr[b * 3 + 2];
        const cx = posArr[c * 3], cy = posArr[c * 3 + 1], cz = posArr[c * 3 + 2];
        const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
        const nx = e1y * e2z - e1z * e2y;
        const ny = e1z * e2x - e1x * e2z;
        const nz = e1x * e2y - e1y * e2x;
        const doubleArea = Math.hypot(nx, ny, nz);
        const area = doubleArea * 0.5;
        const isUp = doubleArea > 1e-8 && ny / doubleArea >= minNormalY;

        if (
          isUp &&
          area >= minSubdivideArea &&
          pinnedCanons.has(vertToCanon[a]) &&
          pinnedCanons.has(vertToCanon[b]) &&
          pinnedCanons.has(vertToCanon[c])
        ) {
          // Only insert centroid if triangle has real width (inradius > 0.28m) so thin trim stays untouched
          const perim =
            Math.hypot(bx - ax, by - ay, bz - az) +
            Math.hypot(cx - bx, cy - by, cz - bz) +
            Math.hypot(ax - cx, ay - cy, az - cz);
          const inradius = perim > 1e-5 ? (2 * area) / perim : 0;
          if (inradius > 0.28) {
            const m = appendCentroidVert(a, b, c);
            nextInd.push(a, b, m, b, c, m, c, a, m);
            modifiedTopology = true;
            continue;
          }
        }
        nextInd.push(a, b, c);
      }
      grp.indices = nextInd;
    }
  }

  // Step 2: Re-analyze final topology and compute exact per-vertex aSnowEdgeWeight in [0, 1]
  const { pinnedCanons, boundarySegs } = analyzeEdges();
  const finalVertCount = posArr.length / 3;
  const weights = new Float32Array(finalVertCount);
  const grads = new Float32Array(finalVertCount * 3);

  // Build fast 2D XZ spatial grid of boundary segments for O(1) nearest-edge queries
  const cellSize = Math.max(taperDist * 1.25, 1.0);
  const invCell = 1 / cellSize;
  const segGrid = new Map<string, BoundarySeg[]>();
  const addToCell = (gx: number, gz: number, seg: BoundarySeg) => {
    const key = `${gx},${gz}`;
    let bucket = segGrid.get(key);
    if (!bucket) {
      bucket = [];
      segGrid.set(key, bucket);
    }
    bucket.push(seg);
  };
  for (const seg of boundarySegs) {
    const x0 = Math.floor((Math.min(seg.ax, seg.bx) - taperDist) * invCell);
    const x1 = Math.floor((Math.max(seg.ax, seg.bx) + taperDist) * invCell);
    const z0 = Math.floor((Math.min(seg.az, seg.bz) - taperDist) * invCell);
    const z1 = Math.floor((Math.max(seg.az, seg.bz) + taperDist) * invCell);
    for (let gx = x0; gx <= x1; gx++) {
      for (let gz = z0; gz <= z1; gz++) {
        addToCell(gx, gz, seg);
      }
    }
  }

  const taperSq = taperDist * taperDist;
  const tmpClosest: ClosestSegResult = { distSq: 0, dx: 0, dy: 0, dz: 0 };

  for (let i = 0; i < finalVertCount; i++) {
    if (normAttr && normArr[i * 3 + 1] < minNormalY * 0.85) {
      weights[i] = 0;
      continue;
    }
    const cid = vertToCanon[i];
    if (pinnedCanons.has(cid)) {
      weights[i] = 0;
      continue;
    }
    if (boundarySegs.length === 0) {
      weights[i] = 1;
      continue;
    }

    const px = posArr[i * 3];
    const py = posArr[i * 3 + 1];
    const pz = posArr[i * 3 + 2];
    const gx = Math.floor(px * invCell);
    const gz = Math.floor(pz * invCell);
    const bucket = segGrid.get(`${gx},${gz}`);
    if (!bucket) {
      weights[i] = 1;
      continue;
    }

    let minDistSq = taperSq;
    for (let s = 0; s < bucket.length; s++) {
      closestPointOnSegment3D(px, py, pz, bucket[s], tmpClosest);
      if (tmpClosest.distSq < minDistSq) {
        minDistSq = tmpClosest.distSq;
      }
    }
    const dist = Math.sqrt(minDistSq);
    const t = Math.min(1, dist / taperDist);
    // Smooth cubic ease-out dome profile (0 at edge -> pillowy mound shoulder -> 1 in interior)
    weights[i] = t * t * (3 - 2 * t);
  }

  // Compute smooth, crease-free per-vertex mound gradient by area-weighting each upward
  // triangle's exact in-plane scalar gradient of `weights` (avoids 45° corner discontinuities!).
  const vertArea = new Float32Array(finalVertCount);
  for (const grp of triGroups) {
    const ind = grp.indices;
    for (let i = 0; i + 2 < ind.length; i += 3) {
      const a = ind[i];
      const b = ind[i + 1];
      const c = ind[i + 2];
      const ax = posArr[a * 3], ay = posArr[a * 3 + 1], az = posArr[a * 3 + 2];
      const bx = posArr[b * 3], by = posArr[b * 3 + 1], bz = posArr[b * 3 + 2];
      const cx = posArr[c * 3], cy = posArr[c * 3 + 1], cz = posArr[c * 3 + 2];
      const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
      const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
      const nx = e1y * e2z - e1z * e2y;
      const ny = e1z * e2x - e1x * e2z;
      const nz = e1x * e2y - e1y * e2x;
      const doubleArea = Math.hypot(nx, ny, nz);
      if (doubleArea < 1e-8 || ny / doubleArea < minNormalY) continue;
      const invDA = 1 / doubleArea;
      const fnx = nx * invDA, fny = ny * invDA, fnz = nz * invDA;
      const area = doubleArea * 0.5;

      const dwB = weights[b] - weights[a];
      const dwC = weights[c] - weights[a];
      // Area-weighted in-plane gradient: 0.5 * (dwB * (e2 x nHat) + dwC * (nHat x e1))
      const c2x = e2y * fnz - e2z * fny;
      const c2y = e2z * fnx - e2x * fnz;
      const c2z = e2x * fny - e2y * fnx;
      const c1x = fny * e1z - fnz * e1y;
      const c1y = fnz * e1x - fnx * e1z;
      const c1z = fnx * e1y - fny * e1x;
      const gx = 0.5 * (dwB * c2x + dwC * c1x);
      const gy = 0.5 * (dwB * c2y + dwC * c1y);
      const gz = 0.5 * (dwB * c2z + dwC * c1z);

      for (const vi of [a, b, c]) {
        grads[vi * 3 + 0] += gx;
        grads[vi * 3 + 1] += gy;
        grads[vi * 3 + 2] += gz;
        vertArea[vi] += area;
      }
    }
  }
  for (let i = 0; i < finalVertCount; i++) {
    const a = vertArea[i];
    if (a > 1e-8) {
      const invA = 1 / a;
      grads[i * 3 + 0] *= invA;
      grads[i * 3 + 1] *= invA;
      grads[i * 3 + 2] *= invA;
    }
  }

  // Write updated geometry buffers if interior subdivision ran
  if (modifiedTopology) {
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(posArr), 3));
    if (normAttr) {
      geometry.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(normArr), 3));
    }
    if (uvAttr) {
      geometry.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(uvArr), 2));
    }
    if (colAttr) {
      geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(colArr), colItemSize));
    }

    const flatIndices: number[] = [];
    geometry.clearGroups();
    for (const grp of triGroups) {
      const start = flatIndices.length;
      for (let k = 0; k < grp.indices.length; k++) {
        flatIndices.push(grp.indices[k]);
      }
      if (origGroups.length > 0 && grp.indices.length > 0) {
        geometry.addGroup(start, grp.indices.length, grp.materialIndex);
      }
    }
    const IndexArray = finalVertCount > 65535 ? Uint32Array : Uint16Array;
    geometry.setIndex(new THREE.BufferAttribute(new IndexArray(flatIndices), 1));
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();
  }

  geometry.setAttribute(SNOW_EDGE_WEIGHT_ATTR, new THREE.BufferAttribute(weights, 1));
  geometry.setAttribute(SNOW_MOUND_GRAD_ATTR, new THREE.BufferAttribute(grads, 3));
  return geometry;
}
