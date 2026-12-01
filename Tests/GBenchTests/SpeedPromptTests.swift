import Testing
@testable import GBench

@Suite("Serving prompt factory")
struct SpeedPromptTests {
    @Test("Passage and directive are upstream's text")
    func passageAndDirective() throws {
        let fixture = try TokenizerFixture.named("qwen3")
        let texts = fixture.roundtrips.map(\.text)
        #expect(texts.contains(SpeedPromptFactory.passage))
        #expect(SpeedPromptFactory.directive(outputLength: 256) == fixture.directive)
    }

    @Test("Directive asks for at least 150 words, or half the output length when larger")
    func directiveWordTarget() {
        #expect(SpeedPromptFactory.directive(outputLength: 256).contains("at least 150 words"))
        #expect(SpeedPromptFactory.directive(outputLength: 401).contains("at least 200 words"))
    }

    @Test("A nonce leads with an 8-hex code, then the phase, call, rep, point and index")
    func nonceShape() throws {
        let factory = SpeedPromptFactory(seed: 42, salt: "0123456789abcdef")
        let serving = factory.nonce(phase: .serving, rep: 0, point: 0, index: 7)
        let warmup = factory.nonce(phase: .servingWarmup, rep: 3, point: 0, index: 1)
        #expect(serving.wholeMatch(of: #/[0-9a-f]{8} v1\.00\.000\.000007\. /#) != nil)
        #expect(warmup.wholeMatch(of: #/[0-9a-f]{8} u1\.03\.000\.000001\. /#) != nil)
    }

    @Test("Every request and every run gets a different nonce")
    func noncesAreUnique() {
        let run = SpeedPromptFactory(seed: 42, salt: "0123456789abcdef")
        let rerun = SpeedPromptFactory(seed: 42, salt: "0123456789abcdef")
        let otherRun = SpeedPromptFactory(seed: 42, salt: "fedcba9876543210")
        let nonces = Set((0..<12).map { run.nonce(phase: .serving, rep: 0, point: 0, index: $0) })
        #expect(nonces.count == 12)
        #expect(run.nonce(phase: .serving, rep: 0, point: 0, index: 0) == rerun.nonce(phase: .serving, rep: 0, point: 0, index: 0))
        #expect(run.nonce(phase: .serving, rep: 0, point: 0, index: 0) != otherRun.nonce(phase: .serving, rep: 0, point: 0, index: 0))
        #expect(run.nonce(phase: .serving, rep: 0, point: 0, index: 0) != run.nonce(phase: .servingWarmup, rep: 0, point: 0, index: 0))
    }

    @Test("The rotation depends on the seed, not the salt, and stays inside the passage")
    func rotation() {
        let words = SpeedPromptFactory.words(SpeedPromptFactory.passage).count
        let run = SpeedPromptFactory(seed: 42, salt: "0123456789abcdef")
        let otherSalt = SpeedPromptFactory(seed: 42, salt: "fedcba9876543210")
        let otherSeed = SpeedPromptFactory(seed: 83, salt: "0123456789abcdef")
        let rotations = (0..<12).map { run.rotation(phase: .serving, rep: 0, point: 0, index: $0, wordCount: words) }
        #expect(rotations.allSatisfy { (0..<words).contains($0) })
        #expect(rotations == (0..<12).map { otherSalt.rotation(phase: .serving, rep: 0, point: 0, index: $0, wordCount: words) })
        #expect(rotations != (0..<12).map { otherSeed.rotation(phase: .serving, rep: 0, point: 0, index: $0, wordCount: words) })
    }

    @Test("Words split like Python's str.split()")
    func wordSplitting() {
        #expect(SpeedPromptFactory.words("  a  b\tc\n") == ["a", "b", "c"])
        #expect(SpeedPromptFactory.words(SpeedPromptFactory.passage).count == 83)
    }

    @Test("A fresh salt is 16 hex characters")
    func salt() {
        let salt = SpeedPromptFactory.newSalt()
        #expect(salt.wholeMatch(of: /[0-9a-f]{16}/) != nil)
        #expect(salt != SpeedPromptFactory.newSalt())
    }
}
