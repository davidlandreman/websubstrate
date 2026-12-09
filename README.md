# WebSubstrate

UE5 Substrate-inspired composable PBR material layering, world-space surface fields, **3D snow accumulation & drift deformation**, **rain wetness & animated puddles**, and **procedural road variability/wear** for Three.js WebGPU. Designed as a partner library to [`webnite`](https://github.com/davidlandreman/webnite) and [`weblumen`](https://github.com/davidlandreman/weblumen).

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
