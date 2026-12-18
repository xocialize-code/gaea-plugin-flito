import CoreGraphics
import FLiTo
import Foundation
import GaeaPluginKit
import GaeaProtocol
import ImageIO
import MLXBiRefNet
import MLXFLiTo
import MLXToolKit
import UniformTypeIdentifiers

// gaea-plugin-flito: Apple's FLiTo (apple/FLiTo v1.0, flito_1step; mlx-flito-swift) as a Gaea research plugin on MES
// Mesh 0.1's mesh.generate: one picture of an object to a vertex-coloured GLB in about 5 to 8 seconds.
//
// - One model, one lane (fp32: the DiT runs fp16 as Apple's demo does, everything else exact fp32). A one-step
//   MeanFlow DiT turns DINOv2 features of the picture into LiTo tokens; FLiTo's voxel decoder and TRELLIS's
//   sparse-structure decoder find the occupied cells; 64 Gaussians per cell give the colour; the tokenizer's SDF head
//   and FlexiCubes give the surface at 256³, cut to max_faces and coloured per vertex from the Gaussians.
// - Licence: FLiTo is an Apple Machine Learning Research Model (research only, non-commercial, revocable). AB-D-0259
//   and AB-D-0341 admit it to Gaea as an opt-in, named-only research plugin, never a shipping app: the offer is
//   `named_only` and its licence must be accepted by the operator and by each user.
// - Weights: Apple's checkpoints come from Apple's own repo (apple/FLiTo, pinned), never a mirror, and are converted on
//   the user's Mac by a reader that runs no pickle code; DINOv2 from facebook/dinov2-with-registers-large; TRELLIS's
//   sparse-structure decoder from microsoft/TRELLIS-image-large. The engine downloads what the models root lacks.
// - Background removal: an opaque picture is cut out with BiRefNet (a companion model; Apple's demo uses BRIA RMBG,
//   which is non-commercial and not in the fleet) and composed as Apple's demo composes it: the picture's own colours
//   with the matte as alpha. A picture with transparency is used as cut out; `background: keep` uses the whole frame.
// - The GLB is +Y up in the picture's view: +Z points at the camera, so a picture taken from above comes back tilted
//   (no gravity correction, as in Apple's demo). Gaea places it, writes the disclosure and licences, and renders the
//   preview (GPP-1 §3.3.4).
// - FLiTo's native output is 3D Gaussians; MES Mesh 0.1 has no place for them yet (Gaea AB-A-0417).

public let modelID = "flito-1step", modelTitle = "FLiTo"
public let birefnetID = "birefnet"
/// The faces a mesh gets when the request doesn't say, and the range a request may ask for.
public let defaultFaces = 300_000, minFaces = 1_000, maxFaces = 2_000_000
/// FlexiCubes' grid: FLiTo's one working resolution.
public let resolution = 256

/// The lane's package configuration (the engine stamps the models root).
public func configuration() -> FLiToConfiguration { FLiToConfiguration() }
public func birefnetConfiguration() -> BiRefNetConfiguration { BiRefNetConfiguration() }

// MARK: - What a job asks

public struct Ask: Sendable, Equatable {
    public var seed: UInt64
    public var faces: Int
    /// `vertex_colors` or `none`.
    public var texture: String
    /// `alpha` (Gaea saw transparency), `remove` or `keep`; what runs is decided by the picture (`cutOut`).
    public var background: String

    public init(seed: UInt64, faces: Int, texture: String, background: String) {
        self.seed = seed; self.faces = faces; self.texture = texture; self.background = background
    }
}

public func ask(_ job: Job) throws -> Ask {
    let texture = job.param("texture")?.stringValue ?? "vertex_colors"
    guard ["vertex_colors", "none"].contains(texture) else {
        throw GPPError(.invalidRequest, "FLiTo colours the mesh per vertex (texture: vertex_colors) or not at all (none).",
                       detail: ["param": "texture"])
    }
    if job.param("texture_size") != nil {
        throw GPPError(.invalidRequest, "FLiTo writes no texture atlas, so it takes no texture_size.", detail: ["param": "texture_size"])
    }
    if let r = job.param("resolution")?.intValue, r != resolution {
        throw GPPError(.invalidRequest, "FLiTo works at \(resolution) only.", detail: ["param": "resolution"])
    }
    let faces = job.param("max_faces")?.intValue ?? defaultFaces
    guard (minFaces...maxFaces).contains(faces) else {
        throw GPPError(.invalidRequest, "FLiTo makes \(minFaces) to \(maxFaces) faces.", detail: ["param": "max_faces"])
    }
    // Gaea decides `alpha` itself, for a picture with transparency (GPP-1 §3.3.4); a client asks remove or keep.
    let background = job.param("background")?.stringValue ?? "remove"
    guard ["alpha", "remove", "keep"].contains(background) else {
        throw GPPError(.invalidRequest, "background is alpha, remove or keep.", detail: ["param": "background"])
    }
    return Ask(seed: job.seed ?? 0, faces: faces, texture: texture, background: background)
}

/// The engine request: FLiToPackage's metaData keys.
public func request(image: Image, ask: Ask) -> ImageTo3DRequest {
    ImageTo3DRequest(image: image, metaData: [
        "seed": .int(Int(truncatingIfNeeded: ask.seed)), "decimateFaces": .int(ask.faces), "yUp": .bool(true),
        "vertexColors": .bool(ask.texture == "vertex_colors"),
    ])
}

// MARK: - The picture

/// What the worker hands FLiTo: the picture as it came (transparency: `alpha`; `keep`: the whole frame), or cut out with
/// the matte (`remove`).
public enum Cutout {
    /// Whether any pixel is less than opaque (Apple's demo: `not np.all(alpha == 255)`).
    public static func hasTransparency(_ img: RGBAImage) -> Bool {
        stride(from: 3, to: img.pixels.count, by: 4).contains { img.pixels[$0] < 255 }
    }

    /// Apple's composition: the picture's own straight colours, the matte (resized to the picture if it isn't) as alpha.
    public static func compose(_ img: RGBAImage, matte: Matte) throws -> RGBAImage {
        guard let src = CGImageSourceCreateWithData(matte.data as CFData, nil), let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            throw GPPError(.modelError, "BiRefNet's matte can't be read.")
        }
        var alpha = [UInt8](repeating: 0, count: img.width * img.height)
        let ok = alpha.withUnsafeMutableBytes { buf -> Bool in
            guard let ctx = CGContext(data: buf.baseAddress, width: img.width, height: img.height, bitsPerComponent: 8,
                                      bytesPerRow: img.width, space: CGColorSpaceCreateDeviceGray(),
                                      bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return false }
            ctx.interpolationQuality = .high
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: img.width, height: img.height))
            return true
        }
        guard ok else { throw GPPError(.modelError, "BiRefNet's matte can't be read.") }
        var out = img
        for i in 0 ..< alpha.count { out.pixels[i * 4 + 3] = alpha[i] }
        return out
    }

    /// Straight RGBA8 as a PNG (no premultiplication on the way: FLiToPackage reads the same bytes back).
    public static func png(_ img: RGBAImage) throws -> Data {
        guard let provider = CGDataProvider(data: Data(img.pixels) as CFData),
              let cg = CGImage(width: img.width, height: img.height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: img.width * 4,
                               space: CGColorSpace(name: CGColorSpace.sRGB)!,
                               bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue), provider: provider,
                               decode: nil, shouldInterpolate: false, intent: .defaultIntent) else {
            throw GPPError(.internal, "Couldn't make the cut-out.")
        }
        let out = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(out, UTType.png.identifier as CFString, 1, nil) else {
            throw GPPError(.internal, "Couldn't make the cut-out.")
        }
        CGImageDestinationAddImage(dest, cg, nil)
        guard CGImageDestinationFinalize(dest) else { throw GPPError(.internal, "Couldn't make the cut-out.") }
        return out as Data
    }
}

/// The picture as Gaea sent it (an upright PNG or JPEG): the engine's image, and its pixels.
public func readImage(_ url: URL) throws -> (Image, RGBAImage) {
    let data = try Data(contentsOf: url)
    let format: Image.Format = url.pathExtension.lowercased() == "png" ? .png : .jpeg
    guard let src = CGImageSourceCreateWithData(data as CFData, nil), let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        throw GPPError(.invalidRequest, "The image can't be read.", detail: ["param": "image"])
    }
    let rgba = try RGBAImage(cgImage: cg)
    return (Image(format: format, data: data, width: rgba.width, height: rgba.height), rgba)
}

/// What FLiTo is given, and `effective.background`: a picture with transparency as it is (`alpha`); an opaque one whole
/// (`keep`), or cut out with the matte (`remove`). The worker mattes through its session, flito-inproc through its engine.
public func cutOut(_ image: Image, _ rgba: RGBAImage, background: String,
                   matte: (Image) async throws -> Matte) async throws -> (Image, String) {
    if Cutout.hasTransparency(rgba) { return (image, "alpha") }
    guard background == "remove" else { return (image, "keep") }
    let cut = try Cutout.compose(rgba, matte: try await matte(image))
    // FLiTo crops to what is more than 80 % opaque (Apple's th_alpha); with nothing there it has no object.
    guard stride(from: 3, to: cut.pixels.count, by: 4).contains(where: { cut.pixels[$0] > 204 }) else {
        throw GPPError(.invalidRequest, "BiRefNet found no object in the picture (nothing more than 80 % opaque).",
                       detail: ["param": "image"])
    }
    return (Image(format: .png, data: try Cutout.png(cut), width: cut.width, height: cut.height), "remove")
}

let generate = EngineOperation("mesh.generate") { job, session in
    guard let url = job.input("image") else {
        throw GPPError(.invalidRequest, "mesh.generate needs the image.", detail: ["param": "image"])
    }
    let ask = try ask(job)
    let (image, rgba) = try readImage(url)
    let (picture, used) = try await cutOut(image, rgba, background: ask.background) { frame in
        guard let response = try await session.run(MattingRequest(image: frame), model: birefnetID) as? MattingResponse else {
            throw GPPError(.modelError, "BiRefNet returned no matte.")
        }
        return response.matte
    }
    let response = try await session.run(request(image: picture, ask: ask))
    guard let mesh = (response as? ImageTo3DResponse)?.mesh else { throw GPPError(.modelError, "FLiTo returned no mesh.") }
    let file = session.outputDir.appending(path: "mesh-0.glb")
    try mesh.data.write(to: file)
    let effective: [String: JSONValue] = [
        "seed": .int(Int64(bitPattern: ask.seed)), "max_faces": .int(Int64(ask.faces)), "texture": .string(ask.texture),
        "background": .string(used), "resolution": .int(Int64(resolution)),
    ]
    return RunResult(outputs: [.file("mesh", file, mediaType: "model/gltf-binary")], effective: effective)
}

// MARK: - The plugin

/// The Apple Machine Learning Research Model License: research use only, non-commercial, revocable. It binds each
/// user, so a client's user is shown the notice and accepts it too (`user_accept_required`), and the operator accepts
/// it before the model runs (`accepted_required`, which with `named_only` makes the offer opt-in). The notice carries
/// the attribution sentence the licence requires.
public let attribution = "Apple Machine Learning Research Model is licensed under the Apple Machine Learning Research Model "
    + "License Agreement."
public let licenseNotice = "FLiTo is an Apple Machine Learning Research Model: " + attribution
    + " Research use only, non-commercial. Apple may terminate the licence, after which every copy must be deleted. The "
    + "weights are fetched from Apple's own repository (apple/FLiTo) and converted on this Mac, never redistributed. "
    + "DINOv2 (Meta) and FlexiCubes (NVIDIA) are Apache-2.0; TRELLIS's sparse-structure decoder (Microsoft) is MIT."

public let license: JSONValue = [
    "spdx": .string(SPDXLicense.appleAMLR.identifier), "commercial_use": false, "accepted_required": true,
    "user_accept_required": true, "terms_url": "https://huggingface.co/apple/FLiTo/blob/main/LICENSE",
    "attribution": .string(attribution), "notice": .string(licenseNotice),
]

public let offer = PluginManifest.Offer(
    operation: "mesh.generate", profile: "mesh",
    model: [
        "id": .string(modelID), "title": .string(modelTitle), "license": license,
        "memory_class": "medium", "speed_class": "fast", "quality_tiers": ["draft", "standard"], "named_only": true,
        "notes": .string("Research plugin, named-only and opt-in (Apple Machine Learning Research Model License: research "
            + "only, non-commercial). Apple's one-step FLiTo: a vertex-coloured mesh of the object in one picture in about 5 "
            + "to 8 s on an M5 Max, in the picture's view (a picture from above comes back tilted)."),
        "supports": [
            "seed": true, "background_removal": true, "resolutions": [.int(Int64(resolution))],
            "textures": ["vertex_colors", "none"], "maps": ["base_color"], "deterministic": true,
        ],
        "limits": ["min_faces": .int(Int64(minFaces)), "max_faces": .int(Int64(maxFaces))],
    ],
    defaults: ["max_faces": .int(Int64(defaultFaces)), "texture": "vertex_colors"])

func model() -> ModelDefinition {
    // FLiTo's footprint was measured without BiRefNet, so its lane carries BiRefNet's memory too.
    .engine(FLiToPackage.self, id: modelID, title: modelTitle,
            lanes: [LaneDefinition(id: "fp32", default: true, configuration: configuration())], operations: [generate])
        .composing([birefnetID], charged: true)
}

let birefnet = ModelDefinition.engine(BiRefNetPackage.self, id: birefnetID, title: "BiRefNet (background removal for FLiTo)",
                                      lanes: [LaneDefinition(id: "fp16", default: true, configuration: birefnetConfiguration())],
                                      operations: [])

public let flitoPlugin = GaeaPluginDefinition(
    id: "com.xocialize.gaea.flito", version: "0.1.0", minGaea: "1.17.0", team: "CFZS6RXUCP",
    repo: "https://github.com/xocialize-code/gaea-plugin-flito", title: "FLiTo",
    summary: "Apple's FLiTo (Apple Machine Learning Research Model License: research only, non-commercial): a "
        + "vertex-coloured 3D mesh (GLB) of the object in one picture in seconds (MES mesh.generate). A research plugin: "
        + "named-only and opt-in.",
    license: "Apache-2.0", executable: "gaea-flito-worker",
    models: [model(), birefnet], offers: [offer])
