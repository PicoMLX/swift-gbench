import Foundation

/// gBench's serving-speed measurement against a remote OpenAI-compatible endpoint:
/// streamed chat completions with a fixed input and output length, timed by the client.
///
/// Port of the remote text path of `ServingBenchmarkRunner` in `gbench/runners/serving.py`
/// (`_run_text_serving_benchmark`, `_run_benchmark_async`, `_extra_body`, `no_think_fields`),
/// d3e4283. The defaults are Pico's speed profile: `--personal --input-lengths 512
/// --output-lengths 256 --no-stress-test` with `GBENCH_PERF_SEED=42`, which runs one warmup
/// iteration of 2 requests and one measured iteration of 12, one request at a time.
public struct SpeedTest: Sendable {
    /// The system prompt that asks the model not to reason, so a reasoning prefix doesn't
    /// enter the measurement.
    public static let noThinkSystemPrompt = "Answer directly with your final response only. Do not show "
        + "any reasoning, analysis, or thinking. Follow the user's "
        + "length and formatting instructions."

    /// A request finished: `finished` of `total`, warmup included.
    public typealias Progress = @Sendable (_ finished: Int, _ total: Int) -> Void

    public let modelID: String
    public let tokenizer: BenchmarkTokenizer
    public let inputLength: Int
    public let outputLength: Int
    public let prompts: Int
    public let warmupIterations: Int
    public let iterations: Int
    public let seed: Int
    /// How long a request may stall without receiving bytes (upstream's `--timeout`).
    public let timeout: TimeInterval

    private let endpoint: Endpoint
    private let session: URLSession

    /// - Parameter endpoint: the server (`http://127.0.0.1:8080`) or its `/v1` root.
    public init(
        endpoint: URL,
        apiKey: String?,
        modelID: String,
        tokenizer: BenchmarkTokenizer,
        inputLength: Int = 512,
        outputLength: Int = 256,
        prompts: Int = 12,
        warmupIterations: Int = 1,
        iterations: Int = 1,
        seed: Int = 42,
        timeout: TimeInterval = 600,
        session: URLSession = .shared
    ) {
        self.endpoint = Endpoint(endpoint, apiKey: apiKey)
        self.modelID = modelID
        self.tokenizer = tokenizer
        self.inputLength = inputLength
        self.outputLength = outputLength
        self.prompts = prompts
        self.warmupIterations = warmupIterations
        self.iterations = iterations
        self.seed = seed
        self.timeout = timeout
        self.session = session
    }

    /// Runs the warmup iterations, whose results are discarded, then the measured ones, and
    /// pools the measured requests. Throws `SpeedTestError.noUsableSamples` when no measured
    /// request produced a first token, and `CancellationError` when the task is cancelled.
    public func run(progress: Progress? = nil) async throws -> SpeedResult {
        let factory = SpeedPromptFactory(seed: seed)
        let extraBody = await vLLMFields(factory: factory)
        let warmupRequests = min(2, prompts)
        let total = warmupRequests * warmupIterations + prompts * iterations
        var finished = 0
        let report = {
            finished += 1
            progress?(finished, total)
        }

        for rep in 0..<warmupIterations {
            let texts = (0..<warmupRequests).map {
                factory.prompt(tokenizer: tokenizer, plannedLength: inputLength, outputLength: outputLength,
                               phase: .servingWarmup, rep: rep, index: $0).text
            }
            _ = try await runIteration(texts, extraBody: extraBody, afterEach: report)
        }
        var measured: [SpeedIteration] = []
        for rep in 0..<iterations {
            let texts = (0..<prompts).map {
                factory.prompt(tokenizer: tokenizer, plannedLength: inputLength, outputLength: outputLength,
                               phase: .serving, rep: rep, index: $0).text
            }
            measured.append(try await runIteration(texts, extraBody: extraBody, afterEach: report))
        }
        return try SpeedResult.aggregate(measured, outputLength: outputLength)
    }

    /// Sends the prompts one at a time and collects their samples. A failed request is
    /// counted, never thrown; only cancellation ends the iteration early.
    func runIteration(_ texts: [String], extraBody: [String: SendableJSON], afterEach: () -> Void) async throws -> SpeedIteration {
        var iteration = SpeedIteration()
        let clock = ContinuousClock()
        let start = clock.now
        for text in texts {
            try Task.checkCancellation()
            do {
                if let request = try await send(text, extraBody: extraBody) {
                    iteration.completed.append(request)
                } else {
                    iteration.empty += 1
                }
            } catch {
                if Task.isCancelled || error is CancellationError {
                    throw CancellationError()
                }
                iteration.failed += 1
                iteration.errorReasons[Self.failureReason(error), default: 0] += 1
            }
            afterEach()
        }
        iteration.durationSeconds = Self.milliseconds(clock.now - start) / 1000
        return iteration
    }

    /// Streams one request. Nil means HTTP 200 without any content: an empty reply.
    func send(_ text: String, extraBody: [String: SendableJSON]) async throws -> SpeedIteration.Request? {
        var body: [String: Any] = [
            "model": modelID,
            "messages": [
                ["role": "system", "content": Self.noThinkSystemPrompt],
                ["role": "user", "content": text],
            ],
            "max_tokens": outputLength,
            "stream": true,
            // Asks for the full output length; a remote server may ignore it.
            "ignore_eos": true,
            "stream_options": ["include_usage": true],
            "chat_template_kwargs": ["enable_thinking": false],
            "reasoning_effort": "none",
        ]
        for (key, value) in extraBody {
            body[key] = value.value
        }
        let request = try endpoint.request("/chat/completions", json: body, timeout: timeout)

        let clock = ContinuousClock()
        let start = clock.now
        let (bytes, response) = try await session.bytes(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard status == 200 else {
            for try await _ in bytes {}
            throw Endpoint.HTTPStatusError(status: status)
        }

        var contentTimes: [ContinuousClock.Instant] = []
        var usageTokens: Int?
        var promptTokens: Int?
        var line: [UInt8] = []
        func handle(_ raw: [UInt8]) {
            let chunk = Self.parse(raw)
            usageTokens = chunk.completionTokens ?? usageTokens
            promptTokens = chunk.promptTokens ?? promptTokens
            if chunk.hasContent {
                contentTimes.append(clock.now)
            }
        }
        // aiohttp yields the body line by line, split on "\n" only.
        for try await byte in bytes {
            if byte == UInt8(ascii: "\n") {
                handle(line)
                line.removeAll(keepingCapacity: true)
            } else {
                line.append(byte)
            }
        }
        if !line.isEmpty {
            handle(line)
        }
        let end = clock.now

        guard let first = contentTimes.first else {
            return nil
        }
        let gaps = zip(contentTimes.dropFirst(), contentTimes).map { Self.milliseconds($0 - $1) }
        return SpeedIteration.Request(
            ttftMs: Self.milliseconds(first - start),
            interTokenLatenciesMs: gaps,
            e2elMs: Self.milliseconds(end - start),
            outputTokens: usageTokens ?? contentTimes.count,
            usageTokens: usageTokens,
            promptTokens: promptTokens
        )
    }

    /// One server-sent-events line: whether it carries generated text (content or a
    /// reasoning channel), and the token counts of a usage chunk.
    static func parse(_ raw: [UInt8]) -> (hasContent: Bool, completionTokens: Int?, promptTokens: Int?) {
        let line = String(decoding: raw, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        guard line.hasPrefix("data: "), line != "data: [DONE]",
              let data = try? JSONSerialization.jsonObject(with: Data(line.dropFirst(6).utf8)) as? [String: Any] else {
            return (false, nil, nil)
        }
        var hasContent = false
        if let choice = (data["choices"] as? [Any])?.first as? [String: Any] {
            let delta = choice["delta"] as? [String: Any] ?? [:]
            hasContent = ["content", "reasoning", "reasoning_content"].contains { key in
                (delta[key] as? String).map { !$0.isEmpty } ?? false
            }
        }
        let usage = data["usage"] as? [String: Any] ?? [:]
        return (hasContent, integer(usage["completion_tokens"]), integer(usage["prompt_tokens"]))
    }

    /// vLLM-only request fields, sent only when every served model is owned by vLLM.
    private func vLLMFields(factory: SpeedPromptFactory) async -> [String: SendableJSON] {
        guard let models = try? await endpoint.servedModels(session: session),
              !models.isEmpty, models.allSatisfy({ $0.ownedBy?.lowercased() == "vllm" }) else {
            return [:]
        }
        return ["cache_salt": .string("\(factory.salt).\(factory.call)"), "skip_special_tokens": .bool(false)]
    }

    /// The reason upstream records for a failed request.
    static func failureReason(_ error: Error) -> String {
        if let error = error as? Endpoint.HTTPStatusError {
            return "http_\(error.status)"
        }
        if let error = error as? URLError, error.code == .timedOut {
            return "timeout"
        }
        return String(describing: type(of: error))
    }

    /// Python's `int(...)` of a JSON number.
    private static func integer(_ value: Any?) -> Int? {
        (value as? NSNumber)?.intValue
    }

    static func milliseconds(_ duration: Duration) -> Double {
        let (seconds, attoseconds) = duration.components
        return Double(seconds) * 1000 + Double(attoseconds) / 1e15
    }
}

/// A JSON value that can cross concurrency domains.
enum SendableJSON: Sendable, Equatable {
    case string(String)
    case bool(Bool)

    var value: Any {
        switch self {
        case let .string(value): value
        case let .bool(value): value
        }
    }
}
