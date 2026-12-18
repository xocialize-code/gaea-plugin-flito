// swift-tools-version: 6.2
import PackageDescription

// gaea-plugin-flito: Apple's FLiTo (apple/FLiTo v1.0, flito_1step; Apple Machine Learning Research Model License,
// research only, non-commercial) as a Gaea research plugin on MES Mesh 0.1's mesh.generate: one picture to a
// vertex-coloured GLB. One worker executable built on GaeaPluginKit over mlx-flito-swift's FLiToPackage, with BiRefNet
// (mlx-birefnet-swift) for cutting the object out of an opaque picture; packaged as a signed .gaeaplugin by
// scripts/build-plugin.sh. AB-D-0341: named-only and opt-in, weights fetched from Apple's own repo and converted on the
// user's Mac.
//
// GAEA_PLUGIN_KIT_PATH and FLITO_SWIFT_PATH point at local checkouts while you work on them.
let kitPath = Context.environment["GAEA_PLUGIN_KIT_PATH"]
let flitoPath = Context.environment["FLITO_SWIFT_PATH"]

let package = Package(
    name: "gaea-plugin-flito",
    platforms: [.macOS(.v26)], // mlx-engine-swift's MLXToolKit requires macOS 26
    dependencies: [
        kitPath.map { .package(path: $0) }
            ?? .package(url: "https://github.com/xocialize-code/gaea-plugin-kit.git", from: "0.16.1"),
        flitoPath.map { .package(path: $0) }
            ?? .package(url: "https://github.com/xocialize/mlx-flito-swift.git", exact: "0.1.0"),
        .package(url: "https://github.com/xocialize/mlx-birefnet-swift.git", from: "0.4.3"),
        // mlx-engine-swift 0.83.0, the fleet's Gaea plugins' (contract 1.67.0), pinned exactly: a later 0.x could add
        // fields to the worker's memory report that GPP v1's closed schema doesn't carry.
        .package(url: "https://github.com/xocialize/mlx-engine-swift.git", exact: "0.83.0"),
        // The fleet's mlx-swift fork (AB-D-0264 dsplit off; 0.33.2 adds GPU pad past 2^31 elements, AB-A-0332). A root
        // line naming ml-explore's URL would win and drop the patch.
        .package(url: "https://github.com/xocialize/mlx-swift", exact: "0.33.2"),
    ],
    targets: [
        .target(
            name: "FLiToPlugin",
            dependencies: [
                .product(name: "GaeaPluginKit", package: "gaea-plugin-kit"),
                .product(name: "MLXFLiTo", package: "mlx-flito-swift"),
                .product(name: "FLiTo", package: "mlx-flito-swift"),
                .product(name: "MLXBiRefNet", package: "mlx-birefnet-swift"),
                .product(name: "MLXToolKit", package: "mlx-engine-swift"),
            ]
        ),
        .executableTarget(
            name: "gaea-flito-worker",
            dependencies: [
                "FLiToPlugin",
                .product(name: "GaeaPluginKit", package: "gaea-plugin-kit"),
                .product(name: "FLiToMLX", package: "mlx-flito-swift"),
            ]
        ),
        // flito-inproc is not part of the plugin: it runs the same packages, cut-out step and requests in-process
        // through MLXServeEngine, as the reference a run through Gaea is compared against.
        .executableTarget(
            name: "flito-inproc",
            dependencies: [
                "FLiToPlugin",
                .product(name: "MLXFLiTo", package: "mlx-flito-swift"),
                .product(name: "FLiToMLX", package: "mlx-flito-swift"),
                .product(name: "MLXBiRefNet", package: "mlx-birefnet-swift"),
                .product(name: "MLXToolKit", package: "mlx-engine-swift"),
                .product(name: "MLXServeCore", package: "mlx-engine-swift"),
                .product(name: "GaeaProtocol", package: "gaea-plugin-kit"),
            ]
        ),
        .testTarget(
            name: "FLiToPluginTests",
            dependencies: [
                "FLiToPlugin",
                .product(name: "GaeaProtocol", package: "gaea-plugin-kit"),
                .product(name: "GaeaPluginKit", package: "gaea-plugin-kit"),
                .product(name: "MLXToolKit", package: "mlx-engine-swift"),
                .product(name: "FLiTo", package: "mlx-flito-swift"),
            ]
        ),
    ]
)
