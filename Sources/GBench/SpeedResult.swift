/// What a serving-speed run measured: gBench's pooled serving row, limited to the fields
/// a report needs.
///
/// Port of `_extract_raw_samples` and `_aggregate_serving_results` in
/// `gbench/runners/serving.py` and `per_token_tpot_ms` in `gbench/analysis/perf_method.py`
/// (d3e4283). Latencies are in milliseconds and pool every measured request.
public struct SpeedResult: Equatable, Sendable {
    public struct Latency: Equatable, Sendable {
        public let count: Int
        public let mean: Double
        public let p50: Double
        public let p99: Double
    }

    /// How the per-token latency (TPOT) was measured.
    public enum TPOTKind: Equatable, Sendable {
        /// (end-to-end − time to first token) / (tokens − 1), from the server's token counts.
        case perToken
        /// The mean gap between streamed chunks, because the server sent no token counts.
        case interChunkMean
        /// Some requests of each kind.
        case mixed(chunkMeanRequests: Int, requests: Int)

        /// gBench's `tpot_kind` string.
        public var upstreamName: String {
            switch self {
            case .perToken: "per_token"
            case .interChunkMean: "inter_chunk_mean"
            case let .mixed(chunkMean, requests): "mixed (\(chunkMean) of \(requests) requests chunk mean)"
            }
        }
    }

    /// gBench's `ignore_eos_observed`: how many requests (by the server's own token counts)
    /// generated the full requested output, out of the requests with a count plus the empty ones.
    public struct FullLengthReplies: Equatable, Sendable {
        public let count: Int
        public let of: Int
    }

    public let completedRequests: Int
    /// HTTP 200 replies with no content at all; not failures.
    public let emptyRequests: Int
    /// Transport errors and non-200 replies.
    public let failedRequests: Int
    /// Failure reasons (`http_500`, `timeout`, ...) and how often each occurred.
    public let errorReasons: [String: Int]
    /// Time to first token.
    public let ttft: Latency
    /// Per-token latency after the first token; nil when no request produced two tokens.
    public let tpot: Latency?
    public let tpotKind: TPOTKind
    /// End-to-end request latency.
    public let e2el: Latency
    /// Output tokens per second of wall time, prefill included (mean over iterations).
    public let outputTokenThroughput: Double
    /// Nil when the server sent no token counts.
    public let fullLengthReplies: FullLengthReplies?
    /// The server's median prompt length (`usage.prompt_tokens`), when it reported one.
    public let inputLengthActual: Int?
    /// The median output length of the completed requests.
    public let outputLengthRealized: Int?
}

/// One measured iteration's raw samples, as the remote client collects them.
struct SpeedIteration: Equatable, Sendable {
    struct Request: Equatable, Sendable {
        let ttftMs: Double
        let interTokenLatenciesMs: [Double]
        let e2elMs: Double
        /// The server's token count when it sent one, else the number of content chunks.
        let outputTokens: Int
        /// The server's token count, or nil.
        let usageTokens: Int?
        let promptTokens: Int?
    }

    var completed: [Request] = []
    var empty = 0
    var failed = 0
    var errorReasons: [String: Int] = [:]
    var durationSeconds: Double = 0

    var outputThroughput: Double {
        durationSeconds > 0 ? Double(completed.map(\.outputTokens).reduce(0, +)) / durationSeconds : 0
    }

    var inputLengthActual: Int? {
        Statistics.integerMedian(completed.compactMap(\.promptTokens))
    }
}

public enum SpeedTestError: Error, Equatable, Sendable, CustomStringConvertible {
    /// A readable model listing omitted the requested ID.
    case modelNotServed(String)
    /// No successful measured request produced a first token.
    case noUsableSamples(completed: Int, empty: Int, failed: Int)

    public var description: String {
        switch self {
        case let .modelNotServed(modelID):
            return "The endpoint does not list the requested model '\(modelID)'."
        case let .noUsableSamples(completed, empty, failed):
            let why = empty > 0 && failed == 0
                ? "all requests returned EMPTY (0-token) completions"
                : "no successful requests"
            return "no usable serving samples: \(why) (ok=\(completed), empty=\(empty), error=\(failed))"
        }
    }
}

extension SpeedResult {
    /// Pools the measured iterations into one result, as `_aggregate_serving_results`.
    static func aggregate(_ iterations: [SpeedIteration], outputLength: Int) throws -> SpeedResult {
        let requests = iterations.flatMap(\.completed)
        let completed = iterations.map(\.completed.count).reduce(0, +)
        let empty = iterations.map(\.empty).reduce(0, +)
        let failed = iterations.map(\.failed).reduce(0, +)
        guard let ttft = latency(requests.map(\.ttftMs)), let e2el = latency(requests.map(\.e2elMs)) else {
            throw SpeedTestError.noUsableSamples(completed: completed, empty: empty, failed: failed)
        }

        var tpots: [Double] = []
        var chunkMeanRequests = 0
        for request in requests {
            if let tpot = perTokenTPOT(e2elMs: request.e2elMs, ttftMs: request.ttftMs, tokens: request.usageTokens) {
                tpots.append(tpot)
            } else if let gaps = Statistics.mean(request.interTokenLatenciesMs) {
                tpots.append(gaps)
                chunkMeanRequests += 1
            }
        }
        let tpotKind: TPOTKind = chunkMeanRequests == 0
            ? .perToken
            : chunkMeanRequests >= tpots.count ? .interChunkMean : .mixed(chunkMeanRequests: chunkMeanRequests, requests: tpots.count)

        let usage = iterations.flatMap { $0.completed.compactMap(\.usageTokens) }.filter { $0 > 0 }
        let fullLengthReplies = usage.isEmpty || outputLength <= 0
            ? nil
            : FullLengthReplies(count: usage.filter { $0 >= outputLength }.count, of: usage.count + empty)

        var errorReasons: [String: Int] = [:]
        for iteration in iterations {
            errorReasons.merge(iteration.errorReasons, uniquingKeysWith: +)
        }

        return SpeedResult(
            completedRequests: completed,
            emptyRequests: empty,
            failedRequests: failed,
            errorReasons: errorReasons,
            ttft: ttft,
            tpot: latency(tpots),
            tpotKind: tpotKind,
            e2el: e2el,
            outputTokenThroughput: Statistics.mean(iterations.map(\.outputThroughput)) ?? 0,
            fullLengthReplies: fullLengthReplies,
            inputLengthActual: Statistics.integerMedian(iterations.compactMap(\.inputLengthActual).filter { $0 > 0 }),
            outputLengthRealized: Statistics.integerMedian(requests.map(\.outputTokens).filter { $0 > 0 })
        )
    }

    /// `per_token_tpot_ms`: nil without a token count or with fewer than two tokens.
    static func perTokenTPOT(e2elMs: Double, ttftMs: Double, tokens: Int?) -> Double? {
        guard let tokens, tokens >= 2 else {
            return nil
        }
        return max(0, (e2elMs - ttftMs) / Double(tokens - 1))
    }

    /// `summarize_latency_metric`'s mean and percentiles over the finite samples.
    private static func latency(_ samples: [Double]) -> Latency? {
        let finite = samples.filter(\.isFinite)
        guard let mean = Statistics.mean(finite),
              let p50 = Statistics.percentile(finite, 50),
              let p99 = Statistics.percentile(finite, 99) else {
            return nil
        }
        return Latency(count: finite.count, mean: mean, p50: p50, p99: p99)
    }
}
