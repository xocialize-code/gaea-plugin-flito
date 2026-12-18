import FLiTo
import Foundation
@testable import FLiToPlugin
@testable import GaeaPluginKit
import GaeaProtocol
import ImageIO
import MLXToolKit
import Testing

@Suite struct FLiToPluginTests {
    func job(_ params: [String: JSONValue] = [:], seed: UInt64? = 7) -> Job {
        Job(requestID: "r", job: "job_1", operation: "mesh.generate", model: modelID, lane: "fp32",
            inputs: ["image": [URL(fileURLWithPath: "/tmp/x.png")]], params: params, modelParams: [:], adapters: [],
            seed: seed, outputDir: URL(fileURLWithPath: "/tmp"))
    }

    @Test func aBareRequestTakesTheDefaults() throws {
        let a = try ask(job())
        #expect(a == Ask(seed: 7, faces: 300_000, texture: "vertex_colors", background: "remove"))
        let r = request(image: Image(format: .png, data: Data()), ask: a)
        #expect(r.mode == nil && r.cameras == nil && r.additionalViews == nil)
        #expect(r.metaData == ["seed": .int(7), "decimateFaces": .int(300_000), "yUp": .bool(true), "vertexColors": .bool(true)])
    }

    @Test func theParamsMapToTheEngineRequest() throws {
        let a = try ask(job(["max_faces": 20_000, "texture": "none", "background": "keep"], seed: nil))
        #expect(a == Ask(seed: 0, faces: 20_000, texture: "none", background: "keep"))
        #expect(request(image: Image(format: .png, data: Data()), ask: a).metaData["vertexColors"] == .bool(false))
    }

    @Test func whatFLiToCantDoIsRefused() throws {
        for params: [String: JSONValue] in [["texture": "atlas"], ["texture_size": 1024], ["resolution": 512],
                                            ["max_faces": 10], ["max_faces": 3_000_000], ["background": "transparent"]] {
            #expect(throws: GPPError.self) { try ask(job(params)) }
        }
        #expect(throws: Never.self) { try ask(job(["resolution": 256])) }
        // Gaea sends `alpha` for a picture with transparency (GPP-1 §3.3.4).
        #expect(try ask(job(["background": "alpha"])).background == "alpha")
    }

    @Test func theOfferIsNamedOnlyAndCarriesTheAMLR() throws {
        guard case .object(let model) = offer.model, case .object(let lic)? = model["license"] else {
            Issue.record("no model or licence"); return
        }
        #expect(model["named_only"] == true && model["id"] == "flito-1step")
        #expect(lic["spdx"] == "LicenseRef-Apple-AMLR" && lic["commercial_use"] == false)
        #expect(lic["accepted_required"] == true && lic["user_accept_required"] == true)
        #expect(lic["attribution"]?.stringValue?.contains("Apple Machine Learning Research Model is licensed under") == true)
        #expect(offer.operation == "mesh.generate" && offer.profile == "mesh")
    }

    /// The cut-out goes to FLiToPackage as a PNG: its straight colours under partial alpha must come back bit for bit.
    @Test func theCutoutPNGRoundTripsExactly() throws {
        let w = 37, h = 23
        var px = [UInt8](repeating: 0, count: w * h * 4)
        for i in 0 ..< w * h { px[i * 4] = UInt8(i % 256); px[i * 4 + 1] = UInt8((i * 7) % 256); px[i * 4 + 2] = UInt8((i * 13) % 256); px[i * 4 + 3] = UInt8((i * 29) % 256) }
        let img = RGBAImage(width: w, height: h, pixels: px)
        let data = try Cutout.png(img)
        let src = try #require(CGImageSourceCreateWithData(data as CFData, nil))
        let back = try RGBAImage(cgImage: try #require(CGImageSourceCreateImageAtIndex(src, 0, nil)))
        #expect(back.width == w && back.height == h && back.pixels == px)
        #expect(Cutout.hasTransparency(img))
        #expect(!Cutout.hasTransparency(RGBAImage(width: 1, height: 1, pixels: [1, 2, 3, 255])))
    }

    /// The three ways a picture reaches FLiTo, with a stand-in matte: transparency is used as it is, keep takes the whole
    /// frame, remove takes the picture's colours under the matte, and a matte with nothing in it is a bad request.
    @Test func theCutOutStepFollowsThePicture() async throws {
        let w = 8, h = 8
        let opaque = RGBAImage(width: w, height: h, pixels: (0 ..< w * h).flatMap { [UInt8($0), 9, 200, 255] })
        var holed = opaque; holed.pixels[3] = 0
        let image = Image(format: .png, data: try Cutout.png(opaque))
        func matte(_ a: UInt8) throws -> Matte {
            let m = RGBAImage(width: w, height: h, pixels: (0 ..< w * h).flatMap { _ in [a, a, a, 255] })
            return Matte(data: try Cutout.png(m), width: w, height: h, kind: .softAlpha)
        }
        var matted = 0
        let (asIs, a) = try await cutOut(Image(format: .png, data: try Cutout.png(holed)), holed, background: "remove") { _ in
            matted += 1; return try matte(255)
        }
        let holedPNG = try Cutout.png(holed)
        #expect(a == "alpha" && matted == 0 && asIs.data == holedPNG)
        let (whole, k) = try await cutOut(image, opaque, background: "keep") { _ in matted += 1; return try matte(255) }
        #expect(k == "keep" && matted == 0 && whole.data == image.data)
        let (cut, r) = try await cutOut(image, opaque, background: "remove") { _ in matted += 1; return try matte(230) }
        #expect(r == "remove" && matted == 1)
        let src = try #require(CGImageSourceCreateWithData(cut.data as CFData, nil))
        let back = try RGBAImage(cgImage: try #require(CGImageSourceCreateImageAtIndex(src, 0, nil)))
        #expect(back.pixels == opaque.pixels.enumerated().map { $0.offset % 4 == 3 ? 230 : $0.element })
        await #expect(throws: GPPError.self) {
            _ = try await cutOut(image, opaque, background: "remove") { _ in try matte(0) }
        }
    }
}
