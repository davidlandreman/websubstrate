# WebSubstrate

UE5 Substrate-inspired composable PBR material layering, world-space surface fields, **3D snow accumulation & drift deformation**, **rain wetness & animated puddles**, and **procedural road variability/wear** for Three.js WebGPU. Designed as a partner library to [`webnite`](https://github.com/davidlandreman/webnite), [`weblumen`](https://github.com/davidlandreman/weblumen), and [`web-architect`](https://github.com/davidlandreman/web-architect).

---

## WebGPU Demo Showcase

![WebSubstrate — Deep 3D Snow Deformation & Plowed Street Berms](docs/images/01-deep-snow-berms.png)
***Deep Snow + Berms** (60 FPS in Chrome WebGPU): 3D vertex-displaced snow accumulation, plowed curb snow berms, sheltered snow-free awning shadows, and worn asphalt road lanes.*

| Rainstorm Wetness & Standing Puddles | Dry Worn Street & Asphalt Patches | Thaw & Wet Slush Transition |
| :---: | :---: | :---: |
| ![Rainstorm Puddles](docs/images/02-rainstorm-puddles.png) | ![Dry Worn Street](docs/images/03-dry-worn-street.png) | ![Thaw and Wet Slush](docs/images/04-thaw-wet-slush.png) |
| *Porosity-based darkening, reflective puddles & raindrop ripples* | *Aggregate repair patches, wheel tracks & tar-sealed cracks* | *Real-time zero-recompile weather blending from snow to slush* |

---

## Features
- **Composable BSDF Slabs & Operators:** `verticalLayer`, `horizontalBlend`, and `heightLerp` in TSL.
- **3D Snow Accumulation & Deformation:** Vertex-stage snow drift puffing + plowed road snow berms combined with analytical drift-gradient normals and crystalline sunlit sparkle.
- **Rain Wetness & Standing Puddles:** Porosity-dependent Beer-Lambert albedo darkening, wet film specular sheen, height-lerped reflective puddles, and animated concentric raindrop ripples.
- **Road Variability & Wear:** World-space aggregate repair patches, driving-lane tire tracks, tar-sealed hairline cracks, and shoulder oil spotting.
- **WorldSurfaceField (4-channel RVT):** Headless-safe `DataTexture` stamping polylines, circles, and polygons (`R` plowed lanes, `G` tire tracks, `B` puddle basins, `A` overhead shelter).
- **Zero-Recompile Runtime Controls:** Persistent TSL uniforms for instant weather sliders, diagnostic visualization modes, and Cartoon ↔ Realism toggling.

## Scripts
- `npm run dev` — Launch the interactive WebGPU demo on `http://localhost:5176`
- `npm test` — Run Vitest unit tests
- `npm run build:lib` — Build ES module bundle + `.d.ts` declarations to `dist/lib/`
- `npm run build` — Type-check and build the demo app

---

## WebGPU Ecosystem

Part of a suite of modular Three.js WebGPU (`three/webgpu` + `three/tsl`) libraries designed to compose together for high-fidelity browser worlds and city simulators:

| Library | Role |
| :--- | :--- |
| **[`webnite`](https://github.com/davidlandreman/webnite)** | Nanite-style virtualized micro-polygon Cluster-DAG geometry, GPU frustum/backface culling & exact runtime triangle-budget solver |
| **[`weblumen`](https://github.com/davidlandreman/weblumen)** | Lumen-style real-time 3D Radiance Cascades Global Illumination, hybrid reflections & tiled many-light direct lighting |
| **[`websubstrate`](https://github.com/davidlandreman/websubstrate)** *(this repo)* | Substrate-style composable PBR material layering, 3D snow accumulation & drift deformation, rain puddles & procedural road wear |
| **[`web-architect`](https://github.com/davidlandreman/web-architect)** | Deterministic procedural micro-polygon architecture compiler, 194-piece architectural catalog & stitched city street corridors |
