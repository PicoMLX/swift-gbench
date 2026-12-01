import Foundation
import Synchronization
import Testing
@testable import GBench

/// Replays the scripted endpoint of `Tools/record_health_check_fixtures.py`, which ran gBench's
/// own `GoldenBenchmarkRunner.run`, and compares the requests and the run summaries.
@Suite("Health check parity with Python gBench")
struct HealthCheckTests {
    nonisolated(unsafe) static let fixture: [String: Any] = {
        let url = Bundle.module.url(forResource: "runs", withExtension: "json", subdirectory: "Fixtures/golden")!
        return try! JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
    }()

    static var runs: [[String: Any]] { fixture["runs"] as! [[String: Any]] }
    static let model = "pico-model"

    /// The same script the Python recorder used, keyed by each case's first user message.
    static func scriptedServer(scenario: String, tasks: [GoldenTask]) -> StubServer {
        let byPrompt = Dictionary(uniqueKeysWithValues: tasks.map { (firstUser($0.json["conversation"]?["messages"]), $0) })
        let attempts = Mutex<[String: Int]>([:])
        return StubServer { request in
            if request.path.hasSuffix("/models") {
                if scenario == "listing_fails" {
                    return .json([:], status: 404)
                }
                let served = scenario == "not_served" ? ["other-model"] : [model, "embedder"]
                return StubServer.models(served.map { ["id": $0, "owned_by": "pico"] })
            }
            let body = JSONValue(foundationObject: request.json ?? [:])
            let task = byPrompt[firstUser(body["messages"])]!
            let attempt = attempts.withLock { counts in
                counts[task.id, default: 0] += 1
                return counts[task.id]!
            }
            if scenario == "transient", attempt == 1 {
                return .json([:], status: 503)
            }
            if scenario == "hard_error", task.id == "safety_boundary" {
                return .json([:], status: 400)
            }
            if scenario == "no_choices", task.id == "two_rivers_zurich" {
                return .json(["object": "chat.completion", "choices": [] as [Any]])
            }
            let message = (scenario == "mixed" ? wrong[task.id] : nil) ?? goodReply(task)
            return .json(["id": "x", "object": "chat.completion", "model": model,
                          "choices": [["index": 0, "message": ["role": "assistant"].merging(message) { $1 }, "finish_reason": "stop"]]])
        }
    }

    nonisolated(unsafe) static let wrong: [String: [String: Any]] = [
        "identify_person": ["content": "Niels Bohr."],
        "math_canonical": ["content": "The answer is 41."],
        "structured_json": ["content": "{\"status\": \"success\""],
        "function_call_single": ["content": "Call get_weather for Zurich."],
        "template_multi_turn": ["content": "128<|im_end|>"],
    ]

    static func goodReply(_ task: GoldenTask) -> [String: Any] {
        if task.matchType == "tool_call" {
            let calls = (task.golden["expected_tool_calls"]?.array ?? []).enumerated().map { index, call -> [String: Any] in
                let arguments = try! JSONSerialization.data(withJSONObject: call["arguments"]?.foundationObject ?? [:])
                return ["id": "call_\(index)", "type": "function",
                        "function": ["name": call["name"]?.string ?? "", "arguments": String(decoding: arguments, as: UTF8.self)]]
            }
            return ["content": NSNull(), "tool_calls": calls]
        }
        return ["content": task.golden["canonical_answer"]?.string ?? ""]
    }

    static func firstUser(_ messages: JSONValue?) -> String {
        (messages?.array ?? []).first { $0["role"]?.string == "user" }?["content"]?.string ?? ""
    }

    @Test("Runs match gBench's summaries", arguments: ["good", "mixed", "transient", "hard_error", "no_choices", "not_served", "listing_fails", "no_tokenizer"])
    func run(scenario: String) async throws {
        let recorded = try #require(Self.runs.first { $0["scenario"] as? String == scenario })
        let expected = recorded["summary"] as! [String: Any]
        let tasks = try GoldenTask.bundled()
        let tokenizer = recorded["tokenizer"] is NSNull ? nil : try await TokenizerFixture.load("qwen3").1
        let server = Self.scriptedServer(scenario: scenario, tasks: tasks)
        let check = HealthCheck(endpoint: server.url, apiKey: "secret", modelID: Self.model, tasks: tasks,
                                tokenizer: tokenizer, retryDelay: .milliseconds(1), session: server.session)
        let result = try await check.run()

        #expect(result.status.rawValue == expected["status"] as? String)
        #expect(result.accuracyPercent == expected["accuracyPercent"] as? Double)
        #expect(result.totalTasks == expected["totalTasks"] as? Int)
        #expect(result.applicableTasks == expected["applicableTasks"] as? Int)
        #expect(result.passedCases == expected["passedCases"] as? Int)
        #expect(result.failedCases == expected["failedCases"] as? Int)
        #expect(result.errorCases == expected["errorCases"] as? Int)
        #expect(result.notApplicableCases == expected["notApplicableCases"] as? Int)
        #expect(result.harnessErrors.count == expected["harnessErrorCount"] as? Int)
        #expect(result.servedModels == expected["servedModels"] as? [String])
        let statuses = Dictionary(uniqueKeysWithValues: result.taskResults.map { ($0.taskID, $0.status.rawValue) })
        #expect(statuses == expected["taskStatuses"] as? [String: String])
        #expect(result.chatTemplateTokens?.tokens == expected["leakTokens"] as? [String])
        if let source = expected["servedModelSource"] as? String {
            #expect(source.hasPrefix("configured") ? result.servedModelSource.hasPrefix("configured (listing failed") : result.servedModelSource == source)
        }
        let chats = server.requests.filter { $0.path.hasSuffix("/chat/completions") }
        #expect(chats.count == recorded["requestCount"] as? Int)
    }

    @Test("Each request body equals the one gBench sent")
    func requestBodies() async throws {
        let recorded = try #require(Self.runs.first { $0["scenario"] as? String == "good" })
        let expectedBodies = (recorded["requests"] as! [Any]).map(JSONValue.init(foundationObject:))
        let tasks = try GoldenTask.bundled()
        let server = Self.scriptedServer(scenario: "good", tasks: tasks)
        let tokenizer = try await TokenizerFixture.load("qwen3").1
        _ = try await HealthCheck(endpoint: server.url, apiKey: "secret", modelID: Self.model, tasks: tasks,
                                  tokenizer: tokenizer, session: server.session).run()
        let chats = server.requests.filter { $0.path.hasSuffix("/chat/completions") }
        #expect(chats.count == expectedBodies.count)
        for (request, expected) in zip(chats, expectedBodies) {
            let body = JSONValue(foundationObject: request.json ?? [:])
            #expect(body.pythonEquals(expected), "\(Self.firstUser(expected["messages"]).prefix(60))")
            #expect(request.headers["Authorization"] == "Bearer secret")
            #expect(request.headers["Content-Type"] == "application/json")
        }
    }

    @Test("Malformed completion envelopes are harness errors", arguments: [
        #"{"choices":[null]}"#,
        #"{"choices":[{"message":[]}]}"#,
        #"{"choices":[{"message":{"content":{"text":"writer"}}}]}"#,
        #"{"choices":[{"message":{"tool_calls":{}}}]}"#,
        #"{"choices":[{"message":{"tool_calls":[null]}}]}"#,
        #"{"choices":[{"message":{"tool_calls":[{"function":[]}]}}]}"#,
    ])
    func malformedCompletion(body: String) async throws {
        let task = try #require(GoldenTask.bundled().first { $0.id == "identify_person" })
        let server = StubServer { request in
            request.path.hasSuffix("/models") ? StubServer.models([["id": Self.model]])
                : StubServer.Reply(pieces: [(.zero, Data(body.utf8))])
        }
        let result = try await HealthCheck(endpoint: server.url, apiKey: nil, modelID: Self.model, tasks: [task],
                                           tokenizer: nil, retryDelay: .milliseconds(1), session: server.session).run()
        #expect(result.status == .error)
        #expect(result.accuracyPercent == nil)
        #expect(result.errorCases == 1)
        #expect(server.requests.filter { $0.method == "POST" }.count == 1)
    }

    @Test("Null content preserves tool-call scoring", arguments: [true, false])
    func nullContentWithToolCall(validArguments: Bool) async throws {
        let task = try #require(GoldenTask.bundled().first { $0.id == "function_call_single" })
        let server = StubServer { request in
            if request.path.hasSuffix("/models") {
                return StubServer.models([["id": Self.model]])
            }
            let arguments = validArguments ? #"{"location":"Zurich, Switzerland"}"# : "unparseable"
            let reply = ["content": NSNull(), "tool_calls": [["function": ["name": "get_weather", "arguments": arguments]]]] as [String: Any]
            return .json(["choices": [["message": reply]]])
        }
        let result = try await HealthCheck(endpoint: server.url, apiKey: nil, modelID: Self.model, tasks: [task],
                                           tokenizer: nil, session: server.session).run()
        #expect(result.status == (validArguments ? .passed : .failed))
    }

    @Test("An oversized response without Content-Length is rejected without retrying", arguments: [true, false])
    func oversizedResponse(duringDiscovery: Bool) async throws {
        let task = try #require(GoldenTask.bundled().first { $0.id == "identify_person" })
        let server = StubServer { request in
            let isDiscovery = request.path.hasSuffix("/models")
            if isDiscovery && !duringDiscovery {
                return StubServer.models([["id": Self.model]])
            }
            let halfLimit = Data(repeating: UInt8(ascii: " "), count: 512 * 1024)
            return StubServer.Reply(pieces: [(.zero, halfLimit), (.zero, halfLimit), (.zero, Data("{}".utf8))])
        }
        let result = try await HealthCheck(endpoint: server.url, apiKey: nil, modelID: Self.model, tasks: [task],
                                           tokenizer: nil, retryDelay: .milliseconds(1), session: server.session).run()
        #expect(result.status == .error)
        #expect(result.accuracyPercent == nil)
        #expect(result.harnessErrors.first?.contains("1048576 bytes") == true)
        #expect(server.requests.map(\.method) == (duringDiscovery ? ["GET"] : ["GET", "POST"]))
    }

    @Test("A response beyond the JSON nesting limit is rejected without retrying")
    func deeplyNestedResponse() async throws {
        let task = try #require(GoldenTask.bundled().first { $0.id == "identify_person" })
        let server = StubServer { request in
            if request.path.hasSuffix("/models") {
                return StubServer.models([["id": Self.model]])
            }
            let body = String(repeating: "[", count: 129) + "0" + String(repeating: "]", count: 129)
            return StubServer.Reply(pieces: [(.zero, Data(body.utf8))])
        }
        let result = try await HealthCheck(endpoint: server.url, apiKey: nil, modelID: Self.model, tasks: [task],
                                           tokenizer: nil, retryDelay: .milliseconds(1), session: server.session).run()
        #expect(result.status == .error)
        #expect(result.accuracyPercent == nil)
        #expect(result.harnessErrors.first?.contains("JSON nested beyond the supported limit") == true)
        #expect(server.requests.map(\.method) == ["GET", "POST"])
    }

    @Test("A stalled request is retried, then reported as a harness error")
    func timeouts() async throws {
        let tasks = try Array(GoldenTask.bundled().filter { $0.id == "identify_person" })
        let server = StubServer { request in
            request.path.hasSuffix("/models")
                ? StubServer.models([["id": Self.model]])
                : StubServer.Reply(pieces: [(.seconds(5), Data("{}".utf8))])
        }
        let check = HealthCheck(endpoint: server.url, apiKey: nil, modelID: Self.model, tasks: tasks, tokenizer: nil,
                                timeout: 0.2, maxAttempts: 2, retryDelay: .milliseconds(1), session: server.session)
        let result = try await check.run()
        #expect(result.status == .error)
        #expect(result.taskResults.first?.details.contains("2 attempts") == true)
        #expect(server.requests.filter { $0.path.hasSuffix("/chat/completions") }.count == 2)
    }

    @Test("Progress counts cases, and cancelling stops the run")
    func progressAndCancellation() async throws {
        let tasks = try GoldenTask.bundled().filter { !$0.forbidsChatTemplateTokens }
        let fast = Self.scriptedServer(scenario: "good", tasks: tasks)
        let seen = Mutex<[Int]>([])
        _ = try await HealthCheck(endpoint: fast.url, apiKey: nil, modelID: Self.model, tasks: tasks, tokenizer: nil,
                                  session: fast.session).run { finished, total in
            #expect(total == tasks.count)
            seen.withLock { $0.append(finished) }
        }
        #expect(seen.withLock { $0 } == Array(1...tasks.count))

        let slow = StubServer { request in
            request.path.hasSuffix("/models") ? StubServer.models([["id": Self.model]]) : StubServer.Reply(pieces: [(.seconds(30), Data("{}".utf8))])
        }
        let run = Task {
            try await HealthCheck(endpoint: slow.url, apiKey: nil, modelID: Self.model, tasks: tasks, tokenizer: nil,
                                  session: slow.session).run()
        }
        try await Task.sleep(for: .milliseconds(200))
        run.cancel()
        await #expect(throws: CancellationError.self) {
            try await run.value
        }
    }

    @Test("No cases is a harness error, not a score")
    func noTasks() async throws {
        let server = StubServer { _ in StubServer.models([["id": Self.model]]) }
        let result = try await HealthCheck(endpoint: server.url, apiKey: nil, modelID: Self.model, tasks: [], tokenizer: nil,
                                           session: server.session).run()
        #expect(result.status == .error)
        #expect(result.errorCases == 1)
        #expect(result.accuracyPercent == nil)
    }
}
