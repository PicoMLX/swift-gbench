import CryptoKit
import Foundation
import Testing
@testable import GBench

/// What the real Python gBench computed for one tokenizer, recorded by
/// `Tools/record_fixtures.py`.
struct TokenizerFixture: Decodable, Sendable {
    struct File: Decodable, Sendable {
        let path: String
        let sha256: String
    }

    struct LeakCheck: Decodable, Sendable {
        let tokens: [String]
        let excluded: [ChatTemplateTokens.Exclusion]
        let chatTemplateFound: Bool
    }

    struct PromptCase: Decodable, Sendable {
        let phase: String
        let index: Int
        let nonce: String
        let rotation: Int
        let text: String
        let mismatch: Int
        let ids: [Int]
    }

    struct Roundtrip: Decodable, Sendable {
        let text: String
        let ids: [Int]
        let decoded: String
    }

    let slug: String
    let repo: String
    let revision: String
    let files: [File]
    let recordedWith: [String: String]
    let specialTokens: [String]
    let addedTokens: [String]
    let leakCheck: LeakCheck
    let plannedLength: Int
    let outputLength: Int
    let directive: String
    let prompts: [PromptCase]
    let roundtrips: [Roundtrip]

    static let slugs = ["qwen3", "llama3", "gemma3"]

    static func named(_ slug: String) throws -> TokenizerFixture {
        let url = try #require(Bundle.module.url(forResource: slug, withExtension: "json", subdirectory: "Fixtures/tokenizers"))
        return try JSONDecoder().decode(TokenizerFixture.self, from: Data(contentsOf: url))
    }

    /// The fixture and its tokenizer, downloaded once per test run at the pinned revision.
    static func load(_ slug: String) async throws -> (TokenizerFixture, BenchmarkTokenizer) {
        let fixture = try named(slug)
        return (fixture, try await TokenizerCache.shared.tokenizer(for: fixture))
    }
}

/// Downloads each fixture's tokenizer files from the Hugging Face Hub at the recorded commit,
/// checks every file against its recorded SHA-256, and loads the tokenizer once.
///
/// Files are kept in `.build/tokenizer-cache` of this package (or `GBENCH_TOKENIZER_CACHE`),
/// so only the first run needs the network.
actor TokenizerCache {
    static let shared = TokenizerCache()

    private var loads: [String: Task<BenchmarkTokenizer, Error>] = [:]

    func tokenizer(for fixture: TokenizerFixture) async throws -> BenchmarkTokenizer {
        if let load = loads[fixture.slug] {
            return try await load.value
        }
        let load = Task { try await BenchmarkTokenizer.load(folder: Self.download(fixture)) }
        loads[fixture.slug] = load
        return try await load.value
    }

    private static func download(_ fixture: TokenizerFixture) async throws -> URL {
        let folder = cacheRoot.appending(path: "\(fixture.slug)@\(fixture.revision)")
        for file in fixture.files {
            let destination = folder.appending(path: file.path)
            if let data = try? Data(contentsOf: destination), sha256(data) == file.sha256 {
                continue
            }
            let source = URL(string: "https://huggingface.co/\(fixture.repo)/resolve/\(fixture.revision)/\(file.path)")!
            let (data, response) = try await URLSession.shared.data(from: source)
            guard (response as? HTTPURLResponse)?.statusCode == 200, sha256(data) == file.sha256 else {
                throw FixtureError.download("\(fixture.repo)@\(fixture.revision)/\(file.path) is unavailable or changed")
            }
            try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: destination, options: .atomic)
        }
        return folder
    }

    private static var cacheRoot: URL {
        if let path = ProcessInfo.processInfo.environment["GBENCH_TOKENIZER_CACHE"] {
            return URL(filePath: path)
        }
        // Tests/GBenchTests/TokenizerFixture.swift -> the package root.
        let root = URL(filePath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        return root.appending(path: ".build/tokenizer-cache")
    }

    private static func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}

enum FixtureError: Error, CustomStringConvertible {
    case download(String)

    var description: String {
        switch self {
        case let .download(message): message
        }
    }
}
