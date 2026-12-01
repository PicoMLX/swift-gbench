import Foundation
import Synchronization
import Testing
@testable import GBench

/// The streaming client and run sequence against scripted servers: token counts, empty and
/// failed replies, late or missing usage, cancellation, and the request gBench sends.
@Suite("Serving-speed client")
struct SpeedTestTests {
    private func speedTest(_ server: StubServer, apiKey: String? = "secret") async throws -> SpeedTest {
        let (_, tokenizer) = try await TokenizerFixture.load("qwen3")
        return SpeedTest(endpoint: server.url, apiKey: apiKey, modelID: "pico-model", tokenizer: tokenizer, session: server.session)
    }

    @Test("A request carries gBench's path, key and body")
    func requestShape() async throws {
        let server = StubServer { _ in StubServer.stream(chunks: 3, usage: 3) }
        let test = try await speedTest(server)
        _ = try await test.runIteration(["Hello"], extraBody: [:], afterEach: {})

        let request = try #require(server.requests.first)
        #expect(request.method == "POST")
        #expect(request.path == "/v1/chat/completions")
        #expect(request.headers["Authorization"] == "Bearer secret")
        let body = try #require(request.json)
        #expect(body["model"] as? String == "pico-model")
        let messages = try #require(body["messages"] as? [[String: String]])
        #expect(messages == [["role": "system", "content": SpeedTest.noThinkSystemPrompt], ["role": "user", "content": "Hello"]])
        #expect(body["max_tokens"] as? Int == 256)
        #expect(body["stream"] as? Bool == true)
        #expect(body["ignore_eos"] as? Bool == true)
        #expect((body["stream_options"] as? [String: Bool]) == ["include_usage": true])
        #expect((body["chat_template_kwargs"] as? [String: Bool]) == ["enable_thinking": false])
        #expect(body["reasoning_effort"] as? String == "none")
        #expect(body["cache_salt"] == nil)
    }

    @Test("No endpoint key, no Authorization header")
    func noKey() async throws {
        let server = StubServer { _ in StubServer.stream(chunks: 2, usage: 2) }
        let test = try await speedTest(server, apiKey: nil)
        _ = try await test.runIteration(["Hi"], extraBody: [:], afterEach: {})
        #expect(server.requests.first?.headers["Authorization"] == nil)
    }

    @Test("The server's usage count is the token count")
    func usageCount() async throws {
        let server = StubServer { _ in StubServer.stream(chunks: 20, gap: .milliseconds(3), usage: 64) }
        let iteration = try await speedTest(server).runIteration(["Hi"], extraBody: [:], afterEach: {})
        let request = try #require(iteration.completed.first)
        #expect(request.usageTokens == 64)
        #expect(request.outputTokens == 64)
        #expect(request.promptTokens == 530)
        #expect(request.interTokenLatenciesMs.count == 19)
        #expect(request.ttftMs > 0)
        #expect(request.e2elMs >= request.ttftMs + request.interTokenLatenciesMs.reduce(0, +))
        #expect(iteration.outputThroughput > 0)
    }

    @Test("Without usage, content chunks are the token count")
    func missingUsage() async throws {
        let server = StubServer { _ in StubServer.stream(chunks: 12, usage: nil) }
        let iteration = try await speedTest(server).runIteration(["Hi"], extraBody: [:], afterEach: {})
        let request = try #require(iteration.completed.first)
        #expect(request.usageTokens == nil)
        #expect(request.outputTokens == 12)
        #expect(request.promptTokens == nil)
    }

    @Test("A usage chunk that arrives late still counts, and the wait is part of end-to-end time")
    func delayedUsage() async throws {
        let server = StubServer { _ in
            StubServer.Reply(pieces: [
                (.milliseconds(5), StubServer.content("a")),
                (.milliseconds(5), StubServer.content("b")),
                (.milliseconds(80), StubServer.usage(completion: 2)),
                (.zero, StubServer.done),
            ])
        }
        let iteration = try await speedTest(server).runIteration(["Hi"], extraBody: [:], afterEach: {})
        let request = try #require(iteration.completed.first)
        #expect(request.usageTokens == 2)
        #expect(request.e2elMs - request.ttftMs >= 80)
        // (e2e − ttft) / (2 − 1) includes the wait for the usage chunk, as upstream's does.
        let tpot = try #require(SpeedResult.perTokenTPOT(e2elMs: request.e2elMs, ttftMs: request.ttftMs, tokens: request.usageTokens))
        #expect(tpot >= 80)
    }

    @Test("Reasoning-channel chunks count as generated text")
    func reasoningChunks() async throws {
        let server = StubServer { _ in
            StubServer.Reply(pieces: [
                (.zero, StubServer.content("thinking", key: "reasoning_content")),
                (.zero, StubServer.content("more", key: "reasoning")),
                (.zero, StubServer.content("", key: "content")),
                (.zero, StubServer.done),
            ])
        }
        let iteration = try await speedTest(server).runIteration(["Hi"], extraBody: [:], afterEach: {})
        #expect(iteration.completed.first?.outputTokens == 2)
    }

    @Test("HTTP 200 without content is an empty reply, not a failure")
    func emptyReply() async throws {
        let server = StubServer { _ in StubServer.stream(chunks: 0, usage: 0) }
        let iteration = try await speedTest(server).runIteration(["Hi", "Hi"], extraBody: [:], afterEach: {})
        #expect(iteration.completed.isEmpty)
        #expect(iteration.empty == 2)
        #expect(iteration.failed == 0)
    }

    @Test("Error replies are failures with upstream's reason; the run goes on")
    func failures() async throws {
        let calls = Mutex(0)
        let server = StubServer { _ in
            let call = calls.withLock { value in
                value += 1
                return value
            }
            return call == 1 ? StubServer.Reply(status: 500, pieces: [(.zero, Data("boom".utf8))]) : StubServer.stream(chunks: 2, usage: 2)
        }
        let iteration = try await speedTest(server).runIteration(["a", "b"], extraBody: [:], afterEach: {})
        #expect(iteration.failed == 1)
        #expect(iteration.errorReasons == ["http_500": 1])
        #expect(iteration.completed.count == 1)
        #expect(SpeedTest.failureReason(URLError(.timedOut)) == "timeout")
    }

    @Test("A stream error fails the request and discards partial samples", arguments: [false, true])
    func streamError(afterContent: Bool) async throws {
        let calls = Mutex(0)
        let server = StubServer { _ in
            let first = calls.withLock { count in
                count += 1
                return count == 1
            }
            guard first else { return StubServer.stream(chunks: 2, usage: 2) }

            var pieces: [(Duration, Data)] = []
            if afterContent {
                pieces.append((.zero, StubServer.content("partial reply")))
            }
            pieces.append((.zero, StubServer.event(["error": ["type": "server_error", "message": "private server detail"]])))
            return StubServer.Reply(pieces: pieces)
        }
        let iteration = try await speedTest(server).runIteration(["a", "b"], extraBody: [:], afterEach: {})
        #expect(iteration.errorReasons == ["stream_error": 1])
        #expect(iteration.failed == 1)
        #expect(iteration.empty == 0)
        #expect(iteration.completed.count == 1)
        #expect(iteration.completed.first?.usageTokens == 2)
    }

    @Test("Cancelling mid-stream stops the run with CancellationError")
    func cancellation() async throws {
        let server = StubServer { _ in
            StubServer.Reply(pieces: [(.zero, StubServer.content("a")), (.seconds(30), StubServer.content("b"))])
        }
        let test = try await speedTest(server)
        let run = Task { try await test.runIteration(["Hi", "Hi"], extraBody: [:], afterEach: {}) }
        try await Task.sleep(for: .milliseconds(200))
        run.cancel()
        let started = ContinuousClock.now
        await #expect(throws: CancellationError.self) {
            try await run.value
        }
        #expect(ContinuousClock.now - started < .seconds(5))
        #expect(server.requests.count == 1)
    }

    @Test("A run sends 2 warmup and 12 measured prompts, reports progress, and pools only the measured ones")
    func fullRun() async throws {
        let server = StubServer { request in
            request.path.hasSuffix("/models")
                ? StubServer.models([["id": "pico-model", "owned_by": "pico"]])
                : StubServer.stream(chunks: 4, gap: .milliseconds(1), usage: 256)
        }
        let progress = Mutex<[Int]>([])
        let result = try await speedTest(server).run { finished, total in
            #expect(total == 14)
            progress.withLock { $0.append(finished) }
        }
        #expect(progress.withLock { $0 } == Array(1...14))
        #expect(result.completedRequests == 12)
        #expect(result.tpotKind == .perToken)
        #expect(result.fullLengthReplies == SpeedResult.FullLengthReplies(count: 12, of: 12))

        let chats = server.requests.filter { $0.path.hasSuffix("/chat/completions") }
        #expect(chats.count == 14)
        let users = chats.compactMap { ($0.json?["messages"] as? [[String: String]])?.last?["content"] }
        #expect(users.prefix(2).allSatisfy { $0.wholeMatch(of: #/[0-9a-f]{8} u1\.00\.000\.00000[01]\. .*/#.dotMatchesNewlines()) != nil })
        #expect(users.dropFirst(2).allSatisfy { $0.wholeMatch(of: #/[0-9a-f]{8} v1\.00\.000\.0000\d\d\. .*/#.dotMatchesNewlines()) != nil })
        #expect(Set(users).count == 14)
        #expect(chats.allSatisfy { $0.json?["cache_salt"] == nil })
        let (_, tokenizer) = try await TokenizerFixture.load("qwen3")
        // gBench sometimes lands one token off 512; so does the port.
        #expect(users.allSatisfy { abs(tokenizer.encode($0).count - 512) <= 1 })
    }

    @Test("vLLM-only fields go only to a server whose models are all vLLM's")
    func vLLMFields() async throws {
        let server = StubServer { request in
            request.path.hasSuffix("/models")
                ? StubServer.models([["id": "pico-model", "owned_by": "vllm"]])
                : StubServer.stream(chunks: 2, usage: 2)
        }
        _ = try await speedTest(server).run()
        let chat = try #require(server.requests.first { $0.path.hasSuffix("/chat/completions") }?.json)
        let salt = try #require(chat["cache_salt"] as? String)
        #expect(salt.wholeMatch(of: #/[0-9a-f]{16}\.1/#) != nil)
        #expect(chat["skip_special_tokens"] as? Bool == false)
    }

    @Test("A readable model listing must include the exact requested ID", arguments: [["other-model"], ["PICO-MODEL"], []])
    func modelNotServed(modelIDs: [String]) async throws {
        let server = StubServer { _ in StubServer.models(modelIDs.map { ["id": $0] }) }
        let test = try await speedTest(server)
        await #expect(throws: SpeedTestError.modelNotServed("pico-model")) {
            try await test.run()
        }
        #expect(server.requests.map(\.path) == ["/v1/models"])
    }

    @Test("An unreadable model listing still uses the requested ID", arguments: [404, 200])
    func modelListingUnavailable(status: Int) async throws {
        let server = StubServer { request in
            request.path.hasSuffix("/models")
                ? StubServer.Reply(status: status, pieces: [(.zero, Data("Unavailable".utf8))])
                : StubServer.stream(chunks: 2, usage: 2)
        }
        let result = try await speedTest(server).run()
        let chats = server.requests.filter { $0.path == "/v1/chat/completions" }
        #expect(chats.count == 14)
        #expect(chats.allSatisfy { $0.json?["model"] as? String == "pico-model" })
        #expect(result.completedRequests == 12)
    }

    @Test("A run where every reply is empty has no usable samples")
    func allEmpty() async throws {
        let server = StubServer { request in
            request.path.hasSuffix("/models")
                ? StubServer.models([["id": "pico-model"]])
                : StubServer.stream(chunks: 0, usage: nil)
        }
        await #expect(throws: SpeedTestError.noUsableSamples(completed: 0, empty: 12, failed: 0)) {
            try await speedTest(server).run()
        }
    }

    @Test("The endpoint may be given with or without /v1")
    func endpointForms() {
        #expect(Endpoint(URL(string: "http://127.0.0.1:8080")!, apiKey: nil).base == "http://127.0.0.1:8080/v1")
        #expect(Endpoint(URL(string: "http://127.0.0.1:8080/v1/")!, apiKey: nil).base == "http://127.0.0.1:8080/v1")
    }
}
