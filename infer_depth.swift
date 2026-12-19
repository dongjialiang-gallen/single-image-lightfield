import CoreML
import CoreVideo
import Foundation
import Vision

let args = CommandLine.arguments
guard args.count == 4 else {
    fatalError("Usage: infer_depth.swift model.mlpackage input.png depth.bin")
}
let package = URL(fileURLWithPath: args[1])
let configuration = MLModelConfiguration()
let compiled = try MLModel.compileModel(at: package)
let model = try VNCoreMLModel(for: MLModel(contentsOf: compiled, configuration: configuration))
let request = VNCoreMLRequest(model: model)
request.imageCropAndScaleOption = .scaleFill
let handler = VNImageRequestHandler(url: URL(fileURLWithPath: args[2]))
let start = ContinuousClock.now
try handler.perform([request])
let duration = start.duration(to: .now)
var values: [Float32] = []
var width = 0
var height = 0

if let feature = request.results?.first as? VNCoreMLFeatureValueObservation,
   let array = feature.featureValue.multiArrayValue {
    let shape = array.shape.map(\.intValue)
    width = shape.last!
    height = shape[shape.count-2]
    guard array.count == width * height else { fatalError("Unexpected shape: \(shape)") }
    values = (0..<array.count).map { array[$0].floatValue }
} else if let feature = request.results?.first as? VNPixelBufferObservation {
    let buffer = feature.pixelBuffer
    width = CVPixelBufferGetWidth(buffer)
    height = CVPixelBufferGetHeight(buffer)
    CVPixelBufferLockBaseAddress(buffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
    let base = CVPixelBufferGetBaseAddress(buffer)!
    let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
    let format = CVPixelBufferGetPixelFormatType(buffer)
    for y in 0..<height {
        let row = base.advanced(by: y*rowBytes)
        switch format {
        case kCVPixelFormatType_OneComponent16Half:
            let samples = row.assumingMemoryBound(to: Float16.self)
            values.append(contentsOf: (0..<width).map { Float32(samples[$0]) })
        case kCVPixelFormatType_OneComponent32Float:
            let samples = row.assumingMemoryBound(to: Float32.self)
            values.append(contentsOf: (0..<width).map { samples[$0] })
        default:
            fatalError("Unexpected pixel format \(format)")
        }
    }
} else {
    fatalError("Model did not return a depth image")
}
let output = URL(fileURLWithPath: args[3])
var dimensions = [UInt32(width).littleEndian, UInt32(height).littleEndian]
var data = dimensions.withUnsafeBytes { Data($0) }
data.append(values.withUnsafeBytes { Data($0) })
try data.write(to: output, options: .atomic)
print("Depth output \(width)x\(height), Vision request \(duration)")
