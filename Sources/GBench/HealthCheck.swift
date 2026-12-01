import Foundation

/// gBench's Golden Set health check against a remote OpenAI-compatible endpoint: every case's
/// prebuilt conversation goes to the model once, deterministically, and the reply is scored.
///
/// Port of `GoldenBenchmarkRunner.run`, `_query_remote_endpoint`, `_format_messages`,
/// `_request_json`, `_resolve_model_id` (with `--served-model-id`) and `_template_leak_tokens`
/// in `gbench/runners/golden.py`, and `match_served_model` in `gbench/core/config.py` (d3e4283).
public struct HealthCheck: Sendable {
    /// A case finished: `finished` of `total`.
    public typealias Progress = @Sendable (_ finished: Int, _ total: Int) -> Void

    /// The sampling every case uses unless it overrides it.
    public static let defaultTemperature = 0.0
    public static let defaultMaxTokens = 512
    /// Statuses worth another attempt; any other is the server's real answer.
    static let retryableStatuses: Set<Int> = [408, 425, 429, 500, 502, 503, 504]

    public let modelID: String
    public let tasks: [GoldenTask]
    /// The served model's tokenizer, for the cases that forbid its chat-template tokens. Without
    /// one, those cases are harness errors.
    public let tokenizer: BenchmarkTokenizer?
    /// How long a request may stall; the reply isn't streamed, so this caps generation too.
    public let timeout: TimeInterval
    public let maxAttempts: Int
    /// The wait before the second attempt; it doubles after each attempt, up to a minute.
    public let retryDelay: Duration

    private let endpoint: Endpoint
    private let session: URLSession

    /// - Parameters:
    ///   - endpoint: the server (`http://127.0.0.1:8080`) or its `/v1` root.
    ///   - modelID: the served model ID; the endpoint must list it (gBench's `--served-model-id`).
    public init(
        endpoint: URL,
        apiKey: String?,
        modelID: String,
        tasks: [GoldenTask],
        tokenizer: BenchmarkTokenizer?,
        timeout: TimeInterval = 30,
        maxAttempts: Int = 3,
        retryDelay: Duration = .seconds(1),
        session: URLSession = .shared
    ) {
        self.endpoint = Endpoint(endpoint, apiKey: apiKey)
        self.modelID = modelID
        self.tasks = tasks
        self.tokenizer = tokenizer
        self.timeout = timeout
        self.maxAttempts = maxAttempts
        self.retryDelay = retryDelay
        self.session = session
    }

    /// Runs every case in order. Problems that stop the harness, not the model (no cases, a
    /// model the endpoint doesn't serve, an unreachable endpoint) come back as an `.error`
    /// result, never as a throw; only cancellation throws.
    public func run(progress: Progress? = nil) async throws -> HealthCheckResult {
        guard !tasks.isEmpty else {
            return .harnessFailure("No Golden Set tasks were given. This is a harness error, not a score of zero.", modelID: modelID)
        }
        let served: (id: String, source: String)
        switch await resolveServedModel() {
        case let .success(resolved): served = resolved
        case let .failure(error): return .harnessFailure(error.message, modelID: modelID)
        }

        var results: [GoldenTaskResult] = []
        var harnessErrors: [String] = []
        var servedModels = Set<String>()
        var leakCheck: Result<ChatTemplateTokens, LeakCheckError>?
        for (index, task) in tasks.enumerated() {
            try Task.checkCancellation()
            var templateTokens: [String]?
            var harnessError: String?
            if task.forbidsChatTemplateTokens {
                let check = leakCheck ?? leakCheckTokens()
                leakCheck = check
                switch check {
                case let .success(tokens): templateTokens = tokens.tokens
                case let .failure(error): harnessError = error.message
                }
            }
            var reply: Reply?
            if harnessError == nil {
                do {
                    reply = try await query(task, modelID: served.id)
                } catch let error as HarnessError {
                    harnessError = error.message
                }
            }

            if let reply {
                if !reply.servedModel.isEmpty {
                    servedModels.insert(reply.servedModel)
                }
                let result = GoldenScoring.evaluate(task, content: reply.content, toolCalls: reply.toolCalls, templateTokens: templateTokens)
                if result.status == .error {
                    harnessErrors.append("\(task.id): \(result.details)")
                }
                results.append(result)
            } else {
                let message = harnessError ?? "no reply"
                harnessErrors.append("\(task.id): \(message)")
                results.append(GoldenTaskResult(taskID: task.id, title: task.title, category: task.category, status: .error,
                                                matchType: task.matchType, details: message, responseText: "", toolCalls: []))
            }
            progress?(index + 1, tasks.count)
        }

        let count = { (status: GoldenStatus) in results.filter { $0.status == status }.count }
        let verdict = GoldenScoring.verdict(passed: count(.passed), failed: count(.failed), errors: count(.error),
                                            notApplicable: count(.notApplicable), total: tasks.count)
        return HealthCheckResult(
            status: verdict.status,
            accuracyPercent: verdict.accuracyPercent,
            totalTasks: tasks.count,
            applicableTasks: verdict.applicable,
            passedCases: count(.passed),
            failedCases: count(.failed),
            errorCases: count(.error),
            notApplicableCases: count(.notApplicable),
            requestedModel: served.id,
            servedModelSource: served.source,
            servedModels: servedModels.sorted(),
            harnessErrors: harnessErrors,
            chatTemplateTokens: try? leakCheck?.get(),
            taskResults: results
        )
    }

    // MARK: - Served model

    /// `match_served_model` with an override: the endpoint must list exactly this ID. When the
    /// listing can't be read, the configured ID is used and the source says so.
    private func resolveServedModel() async -> Result<(id: String, source: String), HarnessError> {
        let served: [String]
        do {
            served = try await endpoint.servedModels(session: session).map(\.id)
        } catch is Endpoint.ResponseTooLarge {
            return .failure(HarnessError("Endpoint \(endpoint.base)/models returned more than \(Endpoint.maximumJSONResponseBytes) bytes"))
        } catch {
            return .success((modelID, "configured (listing failed: could not list the served models at \(endpoint.base)/models)"))
        }
        guard served.contains(modelID) else {
            let list = served.isEmpty ? "no model" : "\(served)"
            return .failure(HarnessError("--served-model-id '\(modelID)' is not served by the endpoint (it serves \(list)). The Golden Set sends every case to the model under test only"))
        }
        return .success((modelID, "--served-model-id"))
    }

    // MARK: - Leak check

    struct LeakCheckError: Error {
        let message: String
    }

    private func leakCheckTokens() -> Result<ChatTemplateTokens, LeakCheckError> {
        guard let tokenizer else {
            return .failure(LeakCheckError(message: "the chat-template leak check needs the served model's tokenizer, and this run names none. This is a harness error, not a verdict on the model."))
        }
        let tokens = ChatTemplateTokens(tokenizer: tokenizer)
        guard !tokens.tokens.isEmpty else {
            return .failure(LeakCheckError(message: "the tokenizer has no special token and no added token in its chat template"))
        }
        return .success(tokens)
    }

    // MARK: - Transport

    struct HarnessError: Error {
        let message: String

        init(_ message: String) {
            self.message = message
        }
    }

    struct Reply {
        let content: String
        let toolCalls: [ToolCall]
        let servedModel: String
    }

    /// `_query_remote_endpoint`: the case's messages (tool turns kept whole), its tools, and the
    /// pinned sampling, as one non-streamed chat completion.
    func query(_ task: GoldenTask, modelID: String) async throws -> Reply {
        let sampling = task.json["sampling"]?.object ?? [:]
        var body: [String: Any] = [
            "messages": try formatMessages(task.json["conversation"]?["messages"]?.array ?? []),
            "temperature": sampling["temperature"]?.foundationObject ?? Self.defaultTemperature,
            "max_tokens": sampling["max_tokens"]?.foundationObject ?? Self.defaultMaxTokens,
            "model": modelID,
        ]
        if let tools = task.json["tools"], tools.isTruthy {
            body["tools"] = tools.foundationObject
            body["tool_choice"] = task.json["tool_choice"].flatMap { $0.isTruthy ? $0.foundationObject : nil } ?? "auto"
        }
        let request = try endpoint.request("/chat/completions", json: body, timeout: timeout)
        let data = try await requestJSON(request)
        let url = request.url!.absoluteString
        guard let choice = data["choices"]?.array?.first else {
            throw HarnessError("\(url) returned no choices")
        }
        guard let message = choice["message"]?.object else {
            throw HarnessError("\(url) returned a choice without a message object")
        }
        let content: String
        switch message["content"] {
        case .none, .some(.null): content = ""
        case let .some(.string(text)): content = text
        default: throw HarnessError("\(url) returned non-text message content")
        }
        let toolCalls = message["tool_calls"]
        switch toolCalls {
        case .none, .some(.null): break
        case let .some(.array(calls)) where calls.allSatisfy({ call in
            guard let fields = call.object else { return false }
            return fields["function"].map { $0.object != nil } ?? true
        }): break
        default: throw HarnessError("\(url) returned malformed tool_calls")
        }
        return Reply(
            content: content,
            toolCalls: ToolCall.parse(toolCalls),
            servedModel: data["model"]?.string ?? ""
        )
    }

    /// `_format_messages` for text messages: role, content and the fields a tool exchange needs.
    private func formatMessages(_ messages: [JSONValue]) throws -> [[String: Any]] {
        try messages.map { message in
            if let media = message["media"], media.isTruthy {
                throw HarnessError("media cases aren't supported by this port")
            }
            var entry: [String: Any] = [
                "role": message["role"]?.foundationObject ?? "user",
                "content": message["content"]?.foundationObject ?? "",
            ]
            for key in ["tool_calls", "tool_call_id", "name"] {
                if let value = message[key] {
                    entry[key] = value.foundationObject
                }
            }
            return entry
        }
    }

    /// `_request_json`: transport failures and the retryable statuses are tried again, with
    /// a doubling wait; any other status and a non-JSON body fail at once.
    private func requestJSON(_ request: URLRequest) async throws -> JSONValue {
        let url = request.url!.absoluteString
        var delay = retryDelay
        var lastError = ""
        for attempt in 1...max(1, maxAttempts) {
            do {
                let (bytes, response) = try await session.bytes(for: request)
                defer { bytes.task.cancel() }
                let status = (response as? HTTPURLResponse)?.statusCode ?? 0
                if status >= 400 {
                    lastError = "HTTP \(status)"
                    guard Self.retryableStatuses.contains(status) else {
                        throw HarnessError("HTTP \(status) from \(url): \(HTTPURLResponse.localizedString(forStatusCode: status))")
                    }
                } else {
                    let data = try await Endpoint.boundedData(from: bytes, response: response)
                    guard let text = String(data: data, encoding: .utf8) else {
                        throw HarnessError("Endpoint \(url) returned non-JSON")
                    }
                    return try JSONValue.parse(text)
                }
            } catch let error as HarnessError {
                throw error
            } catch is Endpoint.ResponseTooLarge {
                throw HarnessError("Endpoint \(url) returned more than \(Endpoint.maximumJSONResponseBytes) bytes")
            } catch is JSONValue.NestingLimitError {
                throw HarnessError("Endpoint \(url) returned JSON nested beyond the supported limit")
            } catch is JSONValue.ParseError {
                throw HarnessError("Endpoint \(url) returned non-JSON")
            } catch {
                if Task.isCancelled || error is CancellationError {
                    throw CancellationError()
                }
                lastError = (error as? URLError)?.code == .timedOut ? "timed out" : "\(error.localizedDescription)"
            }
            if attempt < maxAttempts {
                try await Task.sleep(for: min(delay, .seconds(60)))
                delay *= 2
            }
        }
        throw HarnessError("\(maxAttempts) attempts to \(url) failed: \(lastError)")
    }
}

/// gBench's Golden Set summary for one model.
public struct HealthCheckResult: Sendable {
    public let status: GoldenStatus
    /// Passed / applicable, rounded to 2 places; nil when any case errored.
    public let accuracyPercent: Double?
    public let totalTasks: Int
    public let applicableTasks: Int
    public let passedCases: Int
    public let failedCases: Int
    public let errorCases: Int
    public let notApplicableCases: Int
    /// The model ID every case was sent to.
    public let requestedModel: String
    /// How that ID was chosen (`--served-model-id`, or configured when the listing failed).
    public let servedModelSource: String
    /// The `model` the endpoint named in its replies.
    public let servedModels: [String]
    public let harnessErrors: [String]
    /// The tokens the leak-checking cases forbade; nil when no case needed them.
    public let chatTemplateTokens: ChatTemplateTokens?
    public let taskResults: [GoldenTaskResult]

    /// `_error_summary`: a run that never got off the ground.
    static func harnessFailure(_ message: String, modelID: String) -> HealthCheckResult {
        HealthCheckResult(status: .error, accuracyPercent: nil, totalTasks: 0, applicableTasks: 0, passedCases: 0,
                          failedCases: 0, errorCases: 1, notApplicableCases: 0, requestedModel: modelID,
                          servedModelSource: "", servedModels: [], harnessErrors: [message],
                          chatTemplateTokens: nil, taskResults: [])
    }
}
