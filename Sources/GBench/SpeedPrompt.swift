import CryptoKit
import Foundation

/// The text prompts gBench's serving pillar sends to a remote endpoint: a per-request nonce,
/// a rotated reading passage padded to the planned input length, then a long-output directive.
///
/// Port of `PayloadFactory.nonce` and `PayloadFactory.filler_prompt` in
/// `gbench/runners/perf_payload.py`, and of `ServingBenchmarkRunner.PASSAGE` and
/// `_text_prompt_parts` in `gbench/runners/serving.py` (d3e4283).
///
/// Deliberate difference: upstream derives the nonce code with BLAKE2b and the passage
/// rotation with numpy's PCG64 generator. Every run draws a fresh random salt, so no two runs
/// share a prompt in either implementation. This port derives both with SHA-256. The prompt's
/// shape is unchanged: nonce first, the same passage and directive, exactly the planned length.
public struct SpeedPromptFactory: Sendable {
    /// The request phases of a text serving run, with upstream's one-letter nonce codes.
    public enum Phase: String, Sendable {
        case servingWarmup = "serving_warmup"
        case serving

        var code: String {
            switch self {
            case .servingWarmup: "u"
            case .serving: "v"
            }
        }
    }

    /// A built prompt. `mismatch` is the final length minus the planned one: 0 unless
    /// eight budget corrections were not enough.
    public struct Prompt: Equatable, Sendable {
        public let text: String
        public let mismatch: Int
    }

    public static let passage =
        "Consider how a large city keeps itself supplied with fresh water. "
        + "Reservoirs collect rainfall across a wide watershed, aqueducts carry "
        + "it toward the population, and treatment plants remove sediment and "
        + "pathogens before distribution. Engineers balance demand against "
        + "capacity, plan for droughts, and maintain aging pipes that leak more "
        + "with every passing year. The same logic of collection, transport, "
        + "treatment, and delivery reappears in power grids, food systems, and "
        + "communication networks, each a quiet feat of coordination that most "
        + "residents never pause to notice. "

    /// Fixes the passage rotation. Upstream's default is 83; Pico's speed profile uses 42.
    public let seed: Int
    /// Makes the nonces new for every run.
    public let salt: String
    /// Which pillar call of the run the requests belong to. Upstream starts each serving
    /// call with `new_call()`, so the first call is 1.
    public let call: Int

    public init(seed: Int, salt: String = SpeedPromptFactory.newSalt(), call: Int = 1) {
        self.seed = seed
        self.salt = salt
        self.call = call
    }

    /// A fresh 16-hex-character salt, as upstream's `secrets.token_hex(8)`.
    public static func newSalt() -> String {
        var generator = SystemRandomNumberGenerator()
        return hex((0..<8).map { _ in UInt8.random(in: .min ... .max, using: &generator) })
    }

    /// The long-output directive appended to every prompt.
    public static func directive(outputLength: Int) -> String {
        let targetWords = max(150, outputLength / 2)
        return "\n\nUsing the passage above as context, write a detailed, "
            + "well-structured explanation of at least \(targetWords) words about "
            + "how complex systems stay reliable. Develop several distinct points."
    }

    /// The nonce that leads one request's text: an 8-hex code unique to the request, then
    /// readable fields for debugging, for example `3fa2c91e v1.00.000.000007. `.
    public func nonce(phase: Phase, rep: Int, point: Int, index: Int) -> String {
        let code = Self.hex(Self.digest("\(salt)|\(call)|\(phase.rawValue)|\(rep)|\(point)|\(index)").prefix(4))
        return "\(code) \(phase.code)\(call).\(Self.padded(rep % 100, 2)).\(Self.padded(point % 1000, 3))."
            + "\(Self.padded(index % 1_000_000, 6)). "
    }

    /// Where the passage is rotated for one request: depends on the seed, never the salt.
    public func rotation(phase: Phase, rep: Int, point: Int, index: Int, wordCount: Int) -> Int {
        let digest = Self.digest("\(seed)|\(call)|rot|\(phase.rawValue)|\(rep)|\(point)|\(index)")
        let value = digest.prefix(8).reduce(UInt64(0)) { $0 << 8 | UInt64($1) }
        return Int(value % UInt64(max(1, wordCount)))
    }

    /// The prompt for request `index` of a serving run: the passage padded to
    /// `plannedLength` tokens, then the directive for `outputLength`.
    public func prompt(
        tokenizer: BenchmarkTokenizer,
        plannedLength: Int,
        outputLength: Int,
        phase: Phase,
        rep: Int,
        index: Int
    ) -> Prompt {
        Self.fillerPrompt(
            tokenizer: tokenizer,
            plannedLength: plannedLength,
            filler: Self.passage,
            nonce: nonce(phase: phase, rep: rep, point: 0, index: index),
            rotation: rotation(phase: phase, rep: rep, point: 0, index: index, wordCount: Self.words(Self.passage).count),
            suffix: Self.directive(outputLength: outputLength)
        )
    }

    /// `filler_prompt` with its nonce and rotation given: the nonce, the filler rotated by
    /// `rotation` words and tiled to fill the budget, then `suffix`. Tile boundaries can merge
    /// when the text is tokenized again, so the budget is corrected by the observed mismatch,
    /// up to eight times.
    public static func fillerPrompt(
        tokenizer: BenchmarkTokenizer,
        plannedLength: Int,
        filler: String,
        nonce: String,
        rotation: Int,
        suffix: String
    ) -> Prompt {
        let words = words(filler)
        // Python slicing clamps: a rotation past the end leaves the words in order.
        let split = min(max(0, rotation), words.count)
        let body = (words[split...] + words[..<split]).joined(separator: " ")
        let nonceIDs = tokenizer.encode(nonce)
        let suffixIDs = suffix.isEmpty ? [] : tokenizer.encode(suffix)
        let tile = tokenizer.encode(body + " ")
        var budget = max(0, plannedLength - nonceIDs.count - suffixIDs.count)
        var text = ""
        var mismatch = 0
        for _ in 0..<8 {
            var bodyIDs: [Int] = []
            if budget > 0, !tile.isEmpty {
                for _ in 0...(budget / tile.count) {
                    bodyIDs += tile
                }
                bodyIDs = Array(bodyIDs.prefix(budget))
            }
            text = tokenizer.decode(nonceIDs + bodyIDs) + suffix
            mismatch = tokenizer.encode(text).count - plannedLength
            if mismatch == 0 {
                break
            }
            budget -= mismatch
        }
        return Prompt(text: text, mismatch: mismatch)
    }

    /// Python's `str.split()`: runs of whitespace separate words, and no word is empty.
    static func words(_ text: String) -> [String] {
        text.split(whereSeparator: \.isWhitespace).map(String.init)
    }

    private static func digest(_ key: String) -> SHA256.Digest {
        SHA256.hash(data: Data(key.utf8))
    }

    private static func hex<Bytes: Sequence<UInt8>>(_ bytes: Bytes) -> String {
        bytes.map { String(format: "%02x", $0) }.joined()
    }

    private static func padded(_ value: Int, _ width: Int) -> String {
        let digits = String(value)
        return String(repeating: "0", count: max(0, width - digits.count)) + digits
    }
}
