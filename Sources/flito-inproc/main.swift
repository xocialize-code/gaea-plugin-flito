import FLiToMLX
import FLiToPlugin
import Foundation
import GaeaProtocol
import MLXBiRefNet
import MLXFLiTo
import MLXServeCore
import MLXToolKit

// flito-inproc: the reference a run through Gaea is compared against. It runs the plugin's own cut-out step and
// request through MLXServeEngine in-process, with the same packages, lane configurations and dependency resolution
// as the worker, and prints what it made as JSON.
//
//   flito-inproc --image <png|jpg> [--seed 0] [--faces 300000] [--texture vertex_colors|none]
//                [--background remove|keep] [--models-root <dir>] [--out mesh.glb]
FLiTo.disableTF32()

var args = Array(CommandLine.arguments.dropFirst())
@MainActor func option(_ name: String) -> String? {
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    defer { args.removeSubrange(i...(i + 1)) }
    return args[i + 1]
}
func seconds(since start: ContinuousClock.Instant) -> Double {
    let d = ContinuousClock.now - start
    return Double(d.components.seconds) + Double(d.components.attoseconds) / 1e18
}

let modelsRoot = URL(fileURLWithPath: option("--models-root")
                     ?? NSHomeDirectory() + "/Library/Application Support/MLXEngine/Models", isDirectory: true)
guard let imagePath = option("--image") else { fatalError("flito-inproc needs --image") }
let ask = Ask(seed: UInt64(option("--seed") ?? "") ?? 0, faces: Int(option("--faces") ?? "") ?? defaultFaces,
              texture: option("--texture") ?? "vertex_colors", background: option("--background") ?? "remove")
let out = option("--out")

let engine = MLXServeEngine(workerBudget: WorkerBudget(ceilingBytes: 64_000_000_000, wiresWeights: false))
await engine.useModelStore(ModelStore(root: modelsRoot))
let matteID = PackageID(birefnetID), id = PackageID(modelID)
_ = try await engine.register(BiRefNetPackage.registration, configuration: birefnetConfiguration(), id: matteID)
_ = try await engine.register(FLiToPackage.registration, configuration: configuration(), id: id)
var clock = ContinuousClock.now
_ = try await engine.prepare(.matting, package: matteID)
_ = try await engine.prepare(.imageTo3D, package: id)
var result: [String: Any] = ["model": modelID, "seed": ask.seed, "faces": ask.faces, "texture": ask.texture,
                             "prepare_s": seconds(since: clock)]
clock = ContinuousClock.now
let (image, rgba) = try readImage(URL(fileURLWithPath: imagePath))
let (picture, used) = try await cutOut(image, rgba, background: ask.background) { frame in
    guard let response = try await engine.run(MattingRequest(image: frame), package: matteID) as? MattingResponse else {
        fatalError("BiRefNet returned no matte")
    }
    return response.matte
}
let response = try await engine.run(request(image: picture, ask: ask), package: id)
guard let mesh = (response as? ImageTo3DResponse)?.mesh else { fatalError("FLiTo returned no mesh") }
result["background"] = used
result["run_s"] = seconds(since: clock)
result["faces_made"] = mesh.faceCount ?? 0
result["vertices"] = mesh.vertexCount ?? 0
if let out { try mesh.data.write(to: URL(fileURLWithPath: out)) }
var usage = rusage()
getrusage(RUSAGE_SELF, &usage)
result["max_rss_gb"] = Double(usage.ru_maxrss) / 1e9
print(String(decoding: try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys]), as: UTF8.self))
