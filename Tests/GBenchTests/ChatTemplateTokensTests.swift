import Testing
@testable import GBench

@Suite("Chat-template leak tokens")
struct ChatTemplateTokensTests {
    @Test("Special tokens always count; added tokens only when the template uses them")
    func candidates() {
        let leak = ChatTemplateTokens(
            specialTokens: ["<|eos|>"],
            addedTokens: ["<|im_start|>", "<|unused_1|>"],
            chatTemplates: ["{{ '<|im_start|>' + message.role }}"]
        )
        #expect(leak.tokens == ["<|eos|>", "<|im_start|>"])
        #expect(leak.chatTemplateFound)
    }

    @Test("Whitespace, single characters and plain words are excluded, as in gBench")
    func exclusions() {
        let leak = ChatTemplateTokens(
            specialTokens: [" \n", " <", "\u{1C}x\u{1F}", "é", "im_start", "end of turn", "日本語", "Ⅻ_2", "<tool_call>", "e\u{301}x"],
            addedTokens: [],
            chatTemplates: []
        )
        #expect(leak.excluded == [
            .init(token: "\u{1C}x\u{1F}", reason: "single character"),
            .init(token: " \n", reason: "whitespace only"),
            .init(token: " <", reason: "single character"),
            .init(token: "end of turn", reason: "plain word"),
            .init(token: "im_start", reason: "plain word"),
            .init(token: "é", reason: "single character"),
            .init(token: "Ⅻ_2", reason: "plain word"),
            .init(token: "日本語", reason: "plain word"),
        ])
        // A combining mark is not `\w` in Python's `re`, so "e\u{301}x" is not a plain word.
        #expect(leak.tokens == ["<tool_call>", "e\u{301}x"])
        #expect(!leak.chatTemplateFound)
    }

    @Test("Tokens sort by code point, like Python")
    func pythonOrder() {
        let leak = ChatTemplateTokens(specialTokens: ["<b>", "<B>", "<é>", "<a>", "<|x|>"], addedTokens: [], chatTemplates: [])
        #expect(leak.tokens == ["<B>", "<a>", "<b>", "<|x|>", "<é>"])
    }

    @Test("A template match compares code points, not canonical equivalence")
    func literalMatch() {
        let composed = "<é>"
        let decomposed = "<e\u{301}>"
        let leak = ChatTemplateTokens(specialTokens: [], addedTokens: [decomposed], chatTemplates: [composed])
        #expect(leak.tokens.isEmpty)
    }

    @Test("Canonically equivalent tokens stay separate, as Python's set keeps both")
    func codePointDistinctTokens() {
        // Python: chat_template_tokens keeps both spellings, in code-point order.
        let leak = ChatTemplateTokens(specialTokens: ["<\u{E9}>", "<e\u{301}>"], addedTokens: ["<e\u{301}>"], chatTemplates: ["<e\u{301}>"])
        #expect(leak.tokens.map { Array($0.unicodeScalars) } == [Array("<e\u{301}>".unicodeScalars), Array("<\u{E9}>".unicodeScalars)])
    }
}
