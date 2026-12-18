# gaea-plugin-flito

Apple's **FLiTo** ([apple/FLiTo](https://huggingface.co/apple/FLiTo)) as a [Gaea](https://github.com/xocialize-code/gaea)
**research plugin** on MES Mesh 0.1's `mesh.generate`. It turns one picture of an object into a vertex-coloured 3D mesh
(GLB) in about 6 seconds on an M5 Max.

It is built on [GaeaPluginKit](https://github.com/xocialize-code/gaea-plugin-kit) over
[mlx-flito-swift](https://github.com/xocialize/mlx-flito-swift), runs in its own process, and speaks the Gaea Plugin
Protocol v1. Add it to Gaea by its repo URL:

```bash
gaea plugins add https://github.com/xocialize-code/gaea-plugin-flito
```

## A research plugin: named-only and opt-in

FLiTo is an **Apple Machine Learning Research Model**: research use only, non-commercial, and revocable by Apple. It
comes to Gaea as an opt-in, named-only research plugin (AB-D-0259, AB-D-0341), never as part of a shipping app.

- **Opt-in and named-only.** Nothing runs the model by default. The operator enables it
  (`gaea models enable flito-1step`), which accepts the licence. A request reaches the model only by naming it
  (`"model": "flito-1step"`).
- **Each user accepts the licence too.** The offer says `user_accept_required`, so a request runs only when its
  `policy.accepted` lists `LicenseRef-Apple-AMLR`.
- **The terms travel with the offer**: the licence, `commercial_use: false`, the terms link, and the attribution
  sentence the licence requires: *Apple Machine Learning Research Model is licensed under the Apple Machine Learning
  Research Model License Agreement.* Gaea writes the attribution into every GLB's `asset.copyright`.

## What it offers

| Model | MES operation | Lane | Notes |
|---|---|---|---|
| `flito-1step` | `mesh.generate` | `fp32` (12.1 GB charged with BiRefNet) | One picture to a vertex-coloured GLB, 1,000–2,000,000 faces (300,000 by default) |

- **The object.** A picture with transparency is used as it is cut out (`effective.background: alpha`). An opaque picture is
  cut out with BiRefNet first (`background: remove`, the default), composed as Apple's demo does: the picture's own
  colours with the matte as alpha. Apple's demo uses BRIA RMBG, which is non-commercial. With `background: keep`, the
  whole frame is the object. A picture in which BiRefNet finds nothing fails as `invalid_request`.
- **Colour.** `texture: vertex_colors` (the default) or `none`. There is no texture atlas, so `texture: atlas` and
  `texture_size` are refused.
- **Detail.** FLiTo works at one resolution (FlexiCubes at 256³). `resolution` other than 256 is refused. `quality` has
  no effect. `max_faces` cuts the mesh to at most that many faces.
- **Frame.** The mesh is +Y up in the picture's view, with the camera on +Z. FLiTo makes no gravity correction, so a
  picture taken from above comes back tilted. Gaea places and scales the mesh, writes the disclosure, and renders the
  preview.
- **Seeds.** The same seed makes the same mesh, byte for byte (`supports.deterministic`).
- **Not offered.** FLiTo's native output is 3D Gaussians. MES Mesh 0.1 has no place for them yet (asked of Gaea as
  AB-A-0417). The 4-step models aren't ported.

## Weights

Four sources, all fetched by the engine into the models root that Gaea sends. **Apple's files come from Apple's own repo and
are never mirrored.** On the first run, Apple's PyTorch checkpoints are converted on the Mac by a reader that runs no pickle
code (4–5 s, under 0.5 GB). The conversion is stored beside them in the models root.

| Role | Repo @ revision | Licence |
|---|---|---|
| FLiTo (`flito_1step.ckpt`, `lito_new_ft_voxel.ckpt`, 3.6 GB) | [`apple/FLiTo`](https://huggingface.co/apple/FLiTo) @ `20563cd` | Apple Machine Learning Research Model License |
| DINOv2 ViT-L/14 + registers (1.2 GB) | [`facebook/dinov2-with-registers-large`](https://huggingface.co/facebook/dinov2-with-registers-large) @ `e4c89a4` | Apache-2.0 |
| TRELLIS's sparse-structure decoder | [`microsoft/TRELLIS-image-large`](https://huggingface.co/microsoft/TRELLIS-image-large) @ `25e0d31` | MIT |
| BiRefNet | [`mlx-community/BiRefNet-fp16`](https://huggingface.co/mlx-community/BiRefNet-fp16) | MIT |

## Checked

Measured on 2026-12-18 on an M5 Max (128 GB, macOS 27.4) with Gaea 1.17.0, using the local signed bundle through Gaea's
release stand-in (`tools/acceptance-flito.sh`), starting from an **empty models root**: **26 passed, 0 failed.** The
evidence is in `/Volumes/DEV_VOL1/Evidence/flito-0.1.0-fresh/`. The notarized v0.1.0 release, installed from GitHub (`REPO_FROM=github`), also passed
26 of 26 (`/Volumes/DEV_VOL1/Evidence/flito-0.1.0-github/`).

- Gaea downloaded every source. The signed worker converted Apple's checkpoints itself, and its conversion is byte-identical
  to the reference conversion.
- The offer is named-only and carries the AMLR licence and attribution. A request naming it is refused until the operator
  enables it. Without the licence accepted, a request is refused with `terms_not_accepted`.
- The fox photo (background removed), TRELLIS's elephant (already cut out) and the fox with `background: keep` each
  give a GLB whose model buffers are **byte for byte** `flito-inproc`'s. `flito-inproc` runs the same packages,
  cut-out step and request in-process.
- `flito-inproc`'s GLB is byte-identical to mlx-flito-swift's own gated build (`flito-smoke e2e`, the elephant at seed
  7), so the chain from Apple's goldens to Gaea is unbroken.
- A request without `max_faces` gets 300,000. The same request twice gives the same bytes. `texture: none` writes no colours. A uniform grey picture fails as a bad
  request, and the next job is unaffected.
- An atlas, a texture size, another resolution, and too few or too many faces are each refused at submit.
- Every GPP session passes `tools/validate.py`.
- A job takes 6.2–6.8 s in the worker, BiRefNet included. A kept whole frame has more cells and takes 11.3 s. One
  first job after a fresh install took 12.2 s.

`scripts/check-plugin.sh` drives the signed bundle over GPP with every build folder hidden. The job gives a GLB, the
session validates, and a control proves that the metallib comes from the bundle. The worker reports 4.9 GB resident (FLiTo
4.0, BiRefNet 0.9) and a 6.2 GB footprint after a job.

## Build, check, release

See the [plugin authoring guide](https://github.com/xocialize-code/gaea-plugin-demo/blob/main/AUTHORING.md).

```bash
scripts/build-plugin.sh
```

```bash
CHECK_MODELS_ROOT=<a models root with the four sources> scripts/check-plugin.sh
```

```bash
tools/acceptance-flito.sh <short-work-dir> <evidence-dir>
```

- `build-plugin.sh` builds the worker, then writes and validates `manifest.json`. It assembles and signs the bundle, and
  zips it into `dist/`.
- `check-plugin.sh` drives the signed bundle over GPP the way Gaea does.
- `acceptance-flito.sh` runs the bundle through a headless Gaea, comparing it against `flito-inproc`. `REPO_FROM=github`
  takes the published release.
- `release.sh` (or the `release` workflow on a `v*` tag) builds, checks, notarizes and publishes the release assets.

`FLITO_SWIFT_PATH` and `GAEA_PLUGIN_KIT_PATH` build against local checkouts.

## CI secrets

The release workflow signs with Developer ID and notarizes. It reads four organization secrets on xocialize-code (visible
to every repo): `DEVELOPER_ID_P12_BASE64`, `DEVELOPER_ID_P12_PASSWORD`, `NOTARY_APPLE_ID` and `NOTARY_APP_PASSWORD`
(Gaea's `Docs/Signing secrets.md`).

## Notarization

`release.sh` notarizes with the notarytool keychain profile `mlx-notary` (`NOTARY_PROFILE`). The workflow stores that
profile in its temporary keychain. Run locally without the profile, `release.sh` publishes a pre-release marked
"signed, not notarized".

## Versions

mlx-flito-swift 0.1.0, mlx-engine-swift 0.83.0 (pinned exactly), GaeaPluginKit 0.16.1, mlx-swift 0.33.2 (the fleet
fork), mlx-birefnet-swift 0.4.3. Needs Gaea 1.17.0 or later.

## Licence

The plugin's code is Apache-2.0 (`LICENSE`). It links mlx-flito-swift, a translation of Apple's FLiTo inference code
under the Apple Sample Code License. The weights carry their own licences (above). This plugin is not affiliated with
or endorsed by Apple.
