import Foundation
import Testing
@testable import GBench

/// The transformers 5.15.1 loading rules for special tokens, added tokens and chat templates,
/// on small hand-written tokenizer folders.
@Suite("Tokenizer metadata")
struct TokenizerMetadataTests {
    @Test("Named, extra and model-specific special tokens are all special")
    func specialTokens() {
        let tokens = BenchmarkTokenizer.specialTokens(
            config: [
                "bos_token": ["__type": "AddedToken", "content": "<s>"],
                "eos_token": "</s>",
                "pad_token": NSNull(),
                "image_token": "<image>",
                "add_bos_token": true,
                "additional_special_tokens": ["<extra>", "</s>"],
                "added_tokens_decoder": [:] as [String: Any],
            ],
            specialTokensMap: ["unk_token": "<unk>"],
            tokenizerClass: nil
        )
        // special_tokens_map.json is ignored when the config has added_tokens_decoder.
        #expect(tokens == ["<s>", "</s>", "<image>", "<extra>"])
    }

    @Test("A dictionary of extra special tokens names model-specific tokens")
    func extraDictionary() {
        let tokens = BenchmarkTokenizer.specialTokens(
            config: ["eos_token": "</s>", "extra_special_tokens": ["audio_token": "<audio>", "image_token": "<image>"]],
            specialTokensMap: nil,
            tokenizerClass: nil
        )
        #expect(Set(tokens) == ["</s>", "<audio>", "<image>"])
    }

    @Test("A legacy special_tokens_map.json replaces config entries and merges extra tokens")
    func legacySpecialTokensMap() {
        let tokens = BenchmarkTokenizer.specialTokens(
            config: ["eos_token": "</s>", "extra_special_tokens": ["<a>"]],
            specialTokensMap: [
                "eos_token": ["content": "<eos>", "special": true],
                "unk_token": "<unk>",
                "extra_special_tokens": ["<a>", "<b>"],
            ],
            tokenizerClass: nil
        )
        #expect(Set(tokens) == ["<eos>", "<unk>", "<a>", "<b>"])
    }

    @Test("The tokenizer class's defaults fill tokens the config leaves out, not explicit nulls")
    func classDefaults() {
        let tokens = BenchmarkTokenizer.specialTokens(
            config: ["bos_token": "<start>", "pad_token": NSNull(), "added_tokens_decoder": [:] as [String: Any]],
            specialTokensMap: nil,
            tokenizerClass: "GemmaTokenizer"
        )
        // GemmaTokenizer defaults: <unk>, <bos>, <eos>, <pad>, <mask>.
        #expect(Set(tokens) == ["<start>", "<eos>", "<unk>", "<mask>"])
    }

    @Test("Special tokens that differ only in Unicode composition are both special")
    func codePointDistinctSpecialTokens() {
        let tokens = BenchmarkTokenizer.specialTokens(
            config: ["bos_token": "<\u{E9}>", "eos_token": "<e\u{301}>", "extra_special_tokens": ["<\u{E9}>", "<e\u{301}>", "<x>"]],
            specialTokensMap: nil,
            tokenizerClass: nil
        )
        #expect(tokens.count == 3)
    }

    @Test("A few Fast class names keep their suffix, with their own defaults")
    func fastOnlyClasses() {
        // transformers resolves CpmTokenizerFast to itself, and GemmaTokenizerFast to GemmaTokenizer.
        #expect(BenchmarkTokenizer.tokenizerClass(config: ["tokenizer_class": "CpmTokenizerFast"], modelConfig: nil) == "CpmTokenizerFast")
        #expect(BenchmarkTokenizer.tokenizerClass(config: ["tokenizer_class": "RobertaTokenizerFast"], modelConfig: nil) == "RobertaTokenizerFast")
        #expect(BenchmarkTokenizer.tokenizerClass(config: ["tokenizer_class": "BertTokenizerFast"], modelConfig: nil) == "BertTokenizer")
        // A config.json tokenizer_class always drops the suffix (AutoTokenizer's second branch).
        #expect(BenchmarkTokenizer.tokenizerClass(config: [:], modelConfig: ["tokenizer_class": "CpmTokenizerFast"]) == "CpmTokenizer")
        let tokens = BenchmarkTokenizer.specialTokens(config: ["added_tokens_decoder": [:] as [String: Any]], specialTokensMap: nil,
                                                      tokenizerClass: BenchmarkTokenizer.tokenizerClass(config: ["tokenizer_class": "CpmTokenizerFast"], modelConfig: nil))
        #expect(Set(tokens).isSuperset(of: ["<s>", "</s>", "<unk>", "<sep>", "<pad>", "<cls>", "<mask>", "<eop>", "<eod>"]))
    }

    @Test("The class comes from tokenizer_class, else the model's config.json")
    func tokenizerClass() {
        #expect(BenchmarkTokenizer.tokenizerClass(config: ["tokenizer_class": "GemmaTokenizerFast"], modelConfig: nil) == "GemmaTokenizer")
        #expect(BenchmarkTokenizer.tokenizerClass(config: ["tokenizer_class": "PreTrainedTokenizerFast"], modelConfig: ["model_type": "gemma3"]) == "PreTrainedTokenizer")
        #expect(BenchmarkTokenizer.tokenizerClass(config: [:], modelConfig: ["model_type": "gemma3_text"]) == "GemmaTokenizer")
        // transformers 5 maps llama to the plain tokenizers backend, which has no defaults.
        #expect(BenchmarkTokenizer.tokenizerClass(config: [:], modelConfig: ["model_type": "llama"]) == nil)
        #expect(BenchmarkTokenizer.tokenizerClass(config: [:], modelConfig: nil) == nil)
    }

    @Test("Added tokens come from tokenizer.json and the config's decoder, in ID order")
    func addedTokens() {
        let tokens = BenchmarkTokenizer.addedTokens(
            tokenizerData: ["added_tokens": [["id": 7, "content": "<b>"], ["id": 3, "content": "<a>"]]],
            config: ["added_tokens_decoder": ["9": ["content": "<c>"], "3": ["content": "<ignored>"]]]
        )
        #expect(tokens == ["<a>", "<b>", "<c>"])
    }

    @Test("Template files win over the config's chat_template")
    func templateFilesWin() throws {
        let folder = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        try "main".write(to: folder.appending(path: "chat_template.jinja"), atomically: true, encoding: .utf8)
        try FileManager.default.createDirectory(at: folder.appending(path: "additional_chat_templates"), withIntermediateDirectories: true)
        try "tools".write(to: folder.appending(path: "additional_chat_templates/tool_use.jinja"), atomically: true, encoding: .utf8)
        let templates = try BenchmarkTokenizer.chatTemplates(folder: folder, config: ["chat_template": "config"])
        #expect(templates == ["main", "tools"])
    }

    @Test("The config's chat_template is one template or a list of named ones")
    func configTemplates() throws {
        let folder = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        #expect(try BenchmarkTokenizer.chatTemplates(folder: folder, config: ["chat_template": "one"]) == ["one"])
        let named: [String: Any] = ["chat_template": [["name": "default", "template": "a"], ["name": "rag", "template": "b"]]]
        #expect(try BenchmarkTokenizer.chatTemplates(folder: folder, config: named) == ["a", "b"])
        #expect(try BenchmarkTokenizer.chatTemplates(folder: folder, config: [:]).isEmpty)
    }

    private func temporaryFolder() throws -> URL {
        let folder = FileManager.default.temporaryDirectory.appending(path: "gbench-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return folder
    }
}
