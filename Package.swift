// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "swift-gbench",
    platforms: [.macOS(.v15), .iOS(.v18)],
    products: [
        .library(name: "GBench", targets: ["GBench"]),
    ],
    dependencies: [
        .package(url: "https://github.com/huggingface/swift-transformers.git", from: "1.4.0"),
    ],
    targets: [
        .target(
            name: "GBench",
            dependencies: [.product(name: "Tokenizers", package: "swift-transformers")],
            resources: [.copy("Resources/GoldenSet")]
        ),
        .testTarget(
            name: "GBenchTests",
            dependencies: ["GBench"],
            resources: [.copy("Fixtures")]
        ),
    ]
)
