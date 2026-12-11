import CryptoKit
import Foundation
import Testing
@testable import GBench

/// Scores the replies `Tools/record_golden_fixtures.py` scored with gBench's own
/// `evaluate_task_response`, and compares the verdicts.
@Suite("Golden Set scoring parity with Python gBench")
struct GoldenScoringTests {
    nonisolated(unsafe) static let fixture: [String: Any] = {
        let url = Bundle.module.url(forResource: "scoring", withExtension: "json", subdirectory: "Fixtures/golden")!
        return try! JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
    }()

    static var cases: [[String: Any]] { fixture["cases"] as! [[String: Any]] }
    static var synthetic: [[String: Any]] { fixture["synthetic"] as! [[String: Any]] }

    @Test("The bundled tasks are upstream's files at the pinned revision")
    func bundledTasks() throws {
        let folder = try GoldenTask.bundledFolder()
        let manifest = try JSONValue.parse(String(contentsOf: folder.appending(path: "manifest.json"), encoding: .utf8))
        #expect(manifest["gbenchRevision"]?.string == Upstream.revision)
        #expect(manifest["gbenchVersion"]?.string == Upstream.version)
        let files = try #require(manifest["files"]?.object)
        #expect(files.count == 13)
        for (name, hash) in files {
            let data = try Data(contentsOf: folder.appending(path: name))
            #expect(SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() == hash.string, "\(name)")
        }
        let tasks = try GoldenTask.bundled()
        #expect(tasks.map(\.id) == files.keys.map { String($0.dropLast(5)) }.sorted())
        #expect(tasks.allSatisfy { $0.matchType != "python_exec" })
        #expect(Self.fixture["scoringVersion"] as? Int == GoldenScoring.scoringVersion)
    }

    @Test("Every scripted reply to a bundled task gets gBench's verdict", arguments: GoldenScoringTests.cases.indices)
    func taskReplies(index: Int) throws {
        let tasks = Dictionary(uniqueKeysWithValues: try GoldenTask.bundled().map { ($0.id, $0) })
        let testCase = Self.cases[index]
        let task = try #require(tasks[testCase["taskID"] as! String])
        expectVerdict(task: task, testCase: testCase)
    }

    @Test("Malformed cases and the other match types get gBench's verdict", arguments: GoldenScoringTests.synthetic.indices)
    func syntheticTasks(index: Int) {
        let testCase = Self.synthetic[index]
        expectVerdict(task: GoldenTask(json: JSONValue(foundationObject: testCase["task"]!)), testCase: testCase)
    }

    private func expectVerdict(task: GoldenTask, testCase: [String: Any]) {
        let content = testCase["content"] as! String
        let rawToolCalls = testCase["toolCalls"].flatMap { $0 is NSNull ? nil : JSONValue(foundationObject: $0) }
        let tokens = testCase["templateTokens"] as? [String]
        let result = GoldenScoring.evaluate(task, content: content, toolCalls: ToolCall.parse(rawToolCalls), templateTokens: tokens)
        #expect(result.status.rawValue == testCase["status"] as? String,
                "\(task.id): \(content.debugDescription) — gBench: \(testCase["details"] ?? "")")
    }

    @Test("The run verdict matches gBench's")
    func verdicts() {
        for verdict in Self.fixture["verdicts"] as! [[String: Any]] {
            let counts = verdict["counts"] as! [String: Int]
            let result = GoldenScoring.verdict(
                passed: counts["passed"] ?? 0, failed: counts["failed"] ?? 0, errors: counts["error"] ?? 0,
                notApplicable: counts["not_applicable"] ?? 0, total: verdict["total"] as! Int)
            #expect(result.status.rawValue == verdict["status"] as? String, "\(counts)")
            #expect(result.accuracyPercent == verdict["accuracyPercent"] as? Double, "\(counts)")
            #expect(result.applicable == verdict["applicable"] as? Int, "\(counts)")
        }
    }

    @Test("Scoring fixtures cover all bundled tasks and include synthetic cases")
    func fixtureCoverage() throws {
        let taskIDs = Set(try GoldenTask.bundled().map(\.id))
        #expect(Set(Self.cases.compactMap { $0["taskID"] as? String }) == taskIDs)
        #expect(!Self.synthetic.isEmpty)
        #expect((Self.fixture["recordedWith"] as? [String: String])?["gbench"] == Upstream.version)
    }

    @Test("A reply whose JSON exceeds the nesting limit is a harness error")
    func nestedJSONReply() throws {
        let task = try #require(GoldenTask.bundled().first { $0.id == "structured_json" })
        let expectedAnswer = try #require(task.golden["canonical_answer"]?.string)
        let depth = JSONValue.maximumNestingDepth + 1
        let extraJSON = String(repeating: "[", count: depth) + "0" + String(repeating: "]", count: depth)
        let result = GoldenScoring.evaluate(task, content: "\(expectedAnswer)\n\(extraJSON)", toolCalls: [],
                                            templateTokens: nil)
        #expect(result.status == .error)
    }

    @Test("A tool call whose JSON arguments exceed the nesting limit is a harness error")
    func nestedToolCallArguments() throws {
        let task = try #require(GoldenTask.bundled().first { $0.id == "tool_call_minimal" })
        let depth = JSONValue.maximumNestingDepth
        let nestedValue = String(repeating: "[", count: depth) + "0" + String(repeating: "]", count: depth)
        let calls = ToolCall.parse(.array([.object(["function": .object([
            "name": .string("get_current_time"),
            "arguments": .string(#"{"nested":"# + nestedValue + "}"),
        ])])]))
        let result = GoldenScoring.evaluate(task, content: "", toolCalls: calls, templateTokens: nil)
        #expect(result.status == .error)
    }
}

@Suite("Python-compatible JSON")
struct JSONValueTests {
    @Test("json.loads accepts what Python accepts")
    func parsing() throws {
        #expect(try JSONValue.parse(" {\"a\": [1, 2.5, -0, true, null]} ").pythonEquals(
            .object(["a": .array([.integer(1), .float(2.5), .integer(0), .bool(true), .null])])))
        #expect(try JSONValue.parse("NaN").isNaN)
        #expect(try JSONValue.parse("-Infinity").pythonEquals(.float(-.infinity)))
        #expect(try JSONValue.parse(#""😀 é""#).string == "😀 é")
        #expect(try JSONValue.parse("2e2").pythonEquals(.integer(200)))
        for invalid in ["", "{", "[1,]", "{\"a\":1,}", "01", "1.", "\"a\nb\"", "{'a': 1}", "tru", "1 2"] {
            #expect(throws: (any Error).self, "\(invalid)") { try JSONValue.parse(invalid) }
        }
    }

    @Test("raw_decode stops after one value")
    func rawDecode() throws {
        let scalars = Array("x{\"a\": {\"b\": 1}} tail".unicodeScalars)
        let (value, end) = try JSONValue.rawDecode(scalars, at: 1)
        #expect(value["a"]?["b"]?.pythonEquals(.integer(1)) == true)
        #expect(end == 16)
        #expect(try GoldenScoring.lastJSONValue(in: "a [1] b {\"c\": 2} d")?["c"]?.pythonEquals(.integer(2)) == true)
        #expect(try GoldenScoring.lastJSONValue(in: "{\"c\": [1, 2]}")?["c"] != nil)
        #expect(try GoldenScoring.lastJSONValue(in: "no json") == nil)
    }

    @Test("JSON containers can nest up to the supported limit")
    func nestingLimit() throws {
        for (opening, closing) in [("[", "]"), (#"{"nested":"#, "}")] {
            let depth = JSONValue.maximumNestingDepth
            let supported = String(repeating: opening, count: depth) + "0" + String(repeating: closing, count: depth)
            _ = try JSONValue.parse(supported)
            #expect(throws: JSONValue.NestingLimitError.self) {
                try JSONValue.parse(opening + supported + closing)
            }
        }
    }

    @Test("Equality is Python's ==")
    func equality() {
        #expect(JSONValue.integer(1).pythonEquals(.float(1.0)))
        #expect(JSONValue.bool(true).pythonEquals(.integer(1)))
        #expect(JSONValue.bool(false).pythonEquals(.float(0)))
        #expect(!JSONValue.string("1").pythonEquals(.integer(1)))
        #expect(!JSONValue.float(.nan).pythonEquals(.float(.nan)))
        #expect(!JSONValue.string("é").pythonEquals(.string("e\u{301}")))
        #expect(JSONValue.object(["a": .integer(1), "b": .null]).pythonEquals(.object(["b": .null, "a": .float(1)])))
        #expect(!JSONValue.array([.integer(1), .integer(2)]).pythonEquals(.array([.integer(2), .integer(1)])))
    }

    @Test("A \\u escape needs four hexadecimal digits")
    func unicodeEscapeDigits() throws {
        // Python's json.loads rejects "\u+065"; UInt32(_:radix:) alone would accept it.
        #expect(throws: (any Error).self) { try JSONValue.parse(#""succ\u+065ss""#) }
        #expect(throws: (any Error).self) { try JSONValue.parse(#""\u-041""#) }
        #expect(try JSONValue.parse(#""succ\u0065ss""#).string == "success")
    }

    @Test("Integers compare exactly, beyond Double and beyond Int64, as in Python")
    func exactIntegers() throws {
        let big = try JSONValue.parse("9007199254740993")
        #expect(!big.pythonEquals(try JSONValue.parse("9007199254740992.0")))
        #expect(!big.pythonEquals(try JSONValue.parse("9007199254740992")))
        #expect(try JSONValue.parse("9007199254740992").pythonEquals(try JSONValue.parse("9007199254740992.0")))
        let huge = try JSONValue.parse("9223372036854775808")
        #expect(!huge.pythonEquals(try JSONValue.parse("9223372036854775809")))
        #expect(huge.pythonEquals(try JSONValue.parse("9.223372036854775808e18")))
        #expect(!huge.pythonEquals(try JSONValue.parse("-9223372036854775808")))
        #expect(try JSONValue.parse("-9223372036854775808").pythonEquals(.integer(.min)))
        #expect(try JSONValue.parse("100").pythonEquals(try JSONValue.parse("1e2")))
        #expect(!JSONValue.integer(1).pythonEquals(.float(1.5)))
        #expect(huge.isTruthy)
    }

    @Test("Python's round to two places")
    func rounding() {
        #expect(GoldenScoring.pythonRound(12.0 / 13.0 * 100, places: 2) == 92.31)
        #expect(GoldenScoring.pythonRound(2.675, places: 2) == 2.67)
        #expect(GoldenScoring.pythonRound(0.125, places: 2) == 0.12)
    }
}

private extension JSONValue {
    var isNaN: Bool {
        if case let .float(value) = self {
            return value.isNaN
        }
        return false
    }
}
