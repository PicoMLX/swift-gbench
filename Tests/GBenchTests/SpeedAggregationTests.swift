import Foundation
import Testing
@testable import GBench

/// Pools the same synthetic iterations as gBench's `_aggregate_serving_results` did when the
/// fixture was recorded (`Tools/record_speed_fixtures.py`), and compares the rows.
@Suite("Speed statistics parity with Python gBench")
struct SpeedAggregationTests {
    struct Fixture: Decodable {
        struct Case: Decodable {
            let name: String
            let iterations: [Iteration]
            let expected: Expected
        }

        struct Iteration: Decodable {
            let requests: [Request]
            let empty: Int
            let failed: Int
            let errorReasons: [String: Int]
            let durationSeconds: Double
        }

        struct Request: Decodable {
            let ttftMs: Double
            let interTokenLatenciesMs: [Double]
            let e2elMs: Double
            let outputTokens: Int
            let usageTokens: Int?
            let promptTokens: Int?
        }

        struct Latency: Decodable {
            let count: Int
            let mean: Double
            let p50: Double
            let p99: Double
        }

        struct FullLength: Decodable {
            let count: Int
            let of: Int
        }

        struct Expected: Decodable {
            let error: String?
            let completedRequests: Int?
            let emptyRequests: Int?
            let failedRequests: Int?
            let errorReasons: [String: Int]?
            let ttft: Latency?
            let tpot: Latency?
            let e2el: Latency?
            let tpotKind: String?
            let outputTokenThroughput: Double?
            let fullLengthReplies: FullLength?
            let inputLengthActual: Int?
            let outputLengthRealized: Int?
        }

        let recordedWith: [String: String]
        let outputLength: Int
        let cases: [Case]
    }

    static let fixture: Fixture = {
        let url = Bundle.module.url(forResource: "aggregation", withExtension: "json", subdirectory: "Fixtures/speed")!
        return try! JSONDecoder().decode(Fixture.self, from: Data(contentsOf: url))
    }()

    @Test("Pooled rows match gBench's", arguments: fixture.cases.map(\.name))
    func pooledRow(name: String) throws {
        let fixture = Self.fixture
        #expect(fixture.recordedWith["gbench"] == Upstream.version)
        let testCase = try #require(fixture.cases.first { $0.name == name })
        let iterations = testCase.iterations.map { iteration in
            SpeedIteration(
                completed: iteration.requests.map {
                    SpeedIteration.Request(ttftMs: $0.ttftMs, interTokenLatenciesMs: $0.interTokenLatenciesMs, e2elMs: $0.e2elMs,
                                           outputTokens: $0.outputTokens, usageTokens: $0.usageTokens, promptTokens: $0.promptTokens)
                },
                empty: iteration.empty,
                failed: iteration.failed,
                errorReasons: iteration.errorReasons,
                durationSeconds: iteration.durationSeconds
            )
        }
        let expected = testCase.expected

        if let error = expected.error {
            #expect {
                try SpeedResult.aggregate(iterations, outputLength: fixture.outputLength)
            } throws: { thrown in
                "\(thrown)" == error
            }
            return
        }

        let result = try SpeedResult.aggregate(iterations, outputLength: fixture.outputLength)
        #expect(result.completedRequests == expected.completedRequests)
        #expect(result.emptyRequests == expected.emptyRequests)
        #expect(result.failedRequests == expected.failedRequests)
        #expect(result.errorReasons == expected.errorReasons)
        #expect(result.tpotKind.upstreamName == expected.tpotKind)
        #expect(close(result.outputTokenThroughput, expected.outputTokenThroughput))
        #expect(result.fullLengthReplies?.count == expected.fullLengthReplies?.count)
        #expect(result.fullLengthReplies?.of == expected.fullLengthReplies?.of)
        #expect(result.inputLengthActual == expected.inputLengthActual)
        #expect(result.outputLengthRealized == expected.outputLengthRealized)
        expectLatency(result.ttft, expected.ttft, "ttft")
        expectLatency(result.tpot, expected.tpot, "tpot")
        expectLatency(result.e2el, expected.e2el, "e2el")
    }

    private func expectLatency(_ actual: SpeedResult.Latency?, _ expected: Fixture.Latency?, _ name: String) {
        #expect((actual == nil) == (expected == nil), "\(name) presence")
        guard let actual, let expected else {
            return
        }
        #expect(actual.count == expected.count, "\(name) count")
        #expect(close(actual.mean, expected.mean), "\(name) mean")
        #expect(close(actual.p50, expected.p50), "\(name) p50")
        #expect(close(actual.p99, expected.p99), "\(name) p99")
    }

    /// numpy sums pairwise, so the last bits can differ; 1e-9 relative is far below a microsecond.
    private func close(_ actual: Double, _ expected: Double?) -> Bool {
        guard let expected else {
            return false
        }
        return abs(actual - expected) <= 1e-9 * max(1, abs(expected))
    }

    @Test("numpy's percentile interpolation")
    func percentile() {
        #expect(Statistics.percentile([1, 2, 3, 4], 50) == 2.5)
        #expect(Statistics.percentile([10], 99) == 10)
        #expect(Statistics.percentile([], 50) == nil)
        #expect(Statistics.integerMedian([511, 512]) == 511)
        #expect(Statistics.integerMedian([3, 1, 2]) == 2)
    }
}
