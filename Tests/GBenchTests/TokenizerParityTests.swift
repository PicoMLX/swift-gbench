import Testing
@testable import GBench

/// Compares the Swift tokenizer, leak check and prompt builder with what transformers and
/// the real Python gBench computed for the same tokenizer files.
@Suite("Parity with Python gBench")
struct TokenizerParityTests {
    @Test("Fixtures come from the gBench and transformers versions this package ports", arguments: TokenizerFixture.slugs)
    func fixtureProvenance(slug: String) throws {
        let fixture = try TokenizerFixture.named(slug)
        #expect(fixture.recordedWith["gbench"] == Upstream.version)
        #expect(fixture.recordedWith["transformers"] == TokenizerClassDefaults.transformersVersion)
    }

    @Test("Special and added tokens match transformers", arguments: TokenizerFixture.slugs)
    func specialAndAddedTokens(slug: String) async throws {
        let (fixture, tokenizer) = try await TokenizerFixture.load(slug)
        // gBench only asks whether a token is special, so the order does not matter.
        #expect(Set(tokenizer.specialTokens) == Set(fixture.specialTokens))
        #expect(tokenizer.addedTokens == fixture.addedTokens)
    }

    @Test("Chat-template leak tokens match gBench", arguments: TokenizerFixture.slugs)
    func leakCheckTokens(slug: String) async throws {
        let (fixture, tokenizer) = try await TokenizerFixture.load(slug)
        let leak = ChatTemplateTokens(tokenizer: tokenizer)
        #expect(leak.tokens == fixture.leakCheck.tokens)
        #expect(leak.excluded == fixture.leakCheck.excluded)
        #expect(leak.chatTemplateFound == fixture.leakCheck.chatTemplateFound)
    }

    @Test("Encoding and decoding match transformers", arguments: TokenizerFixture.slugs)
    func encodeAndDecode(slug: String) async throws {
        let (fixture, tokenizer) = try await TokenizerFixture.load(slug)
        for roundtrip in fixture.roundtrips {
            #expect(tokenizer.encode(roundtrip.text) == roundtrip.ids, "encode \(roundtrip.text.debugDescription)")
            #expect(tokenizer.decode(roundtrip.ids) == roundtrip.decoded, "decode \(roundtrip.text.debugDescription)")
        }
    }

    /// Upstream's prompts are not always exactly 512 tokens: when eight budget corrections
    /// don't settle, it sends the last attempt (511 or 513 tokens for some Llama 3 and
    /// Qwen 3 requests). The port must reproduce that, not improve on it.
    @Test("Serving prompts match gBench's, token for token", arguments: TokenizerFixture.slugs)
    func servingPrompts(slug: String) async throws {
        let (fixture, tokenizer) = try await TokenizerFixture.load(slug)
        #expect(SpeedPromptFactory.directive(outputLength: fixture.outputLength) == fixture.directive)
        for prompt in fixture.prompts {
            let built = SpeedPromptFactory.fillerPrompt(
                tokenizer: tokenizer,
                plannedLength: fixture.plannedLength,
                filler: SpeedPromptFactory.passage,
                nonce: prompt.nonce,
                rotation: prompt.rotation,
                suffix: fixture.directive
            )
            #expect(built.text == prompt.text, "\(prompt.phase) \(prompt.index)")
            #expect(built.mismatch == prompt.mismatch, "\(prompt.phase) \(prompt.index)")
            #expect(tokenizer.encode(built.text) == prompt.ids, "\(prompt.phase) \(prompt.index)")
        }
    }
}
