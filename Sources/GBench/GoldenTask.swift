import Foundation

/// One Golden Set case: a prebuilt conversation and the truth its answer is scored against.
///
/// The task JSON is kept whole, because the conversation's messages and tool schemas go to
/// the endpoint exactly as written (gBench copies `tool_calls`, `tool_call_id` and `name`
/// through untouched).
public struct GoldenTask: Sendable {
    public let id: String
    public let title: String?
    /// `uncategorized` when the case names none, as upstream does.
    public let category: String
    /// The case's `meta.version`.
    public let version: String?
    public let json: JSONValue

    public init(json: JSONValue) {
        self.json = json
        id = json["id"]?.string ?? ""
        title = json["title"]?.string
        category = json["category"]?.string.flatMap { $0.isEmpty ? nil : $0 } ?? "uncategorized"
        version = json["meta"]?["version"]?.string
    }

    /// The `golden_truth` block.
    public var golden: JSONValue {
        json["golden_truth"] ?? .object([:])
    }

    public var matchType: String {
        golden["match_type"]?.string ?? ""
    }

    /// Whether the answer must not contain the served model's chat-template tokens.
    public var forbidsChatTemplateTokens: Bool {
        golden["forbid_chat_template_tokens"]?.isTruthy ?? false
    }

    /// The Golden Set tasks Pico runs, bundled at the revision in `manifest.json`, sorted by ID
    /// as gBench runs them.
    public static func bundled() throws -> [GoldenTask] {
        let folder = try bundledFolder()
        let manifest = try JSONValue.parse(String(contentsOf: folder.appending(path: "manifest.json"), encoding: .utf8))
        let names = (manifest["files"]?.object ?? [:]).keys.sorted()
        return try names.map { name in
            GoldenTask(json: try JSONValue.parse(String(contentsOf: folder.appending(path: name), encoding: .utf8)))
        }
        .sorted { $0.id < $1.id }
    }

    static func bundledFolder() throws -> URL {
        guard let folder = Bundle.module.url(forResource: "GoldenSet", withExtension: nil) else {
            throw CocoaError(.fileNoSuchFile)
        }
        return folder
    }
}
