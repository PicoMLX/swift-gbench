import Foundation
import Tokenizers

/// A tokenizer loaded from a local Hugging Face tokenizer folder, together with the
/// metadata gBench reads through transformers' `AutoTokenizer`.
///
/// gBench needs three things beyond encoding and decoding: the special tokens, the added
/// vocabulary and the chat template (for the Golden Set's template-token leak check).
/// swift-transformers 1.4 keeps those internal, so they are read here from the folder's
/// JSON and Jinja files, following transformers 5.15.1, the version Pico's Python runtime
/// pinned. The parity fixtures check the result against transformers itself.
public struct BenchmarkTokenizer: Sendable {
    /// transformers' `all_special_tokens`: the named special tokens, then the extra ones.
    public let specialTokens: [String]
    /// The keys of transformers' `get_added_vocab()`, in token-ID order.
    public let addedTokens: [String]
    /// The chat template texts: `chat_template.jinja` and `additional_chat_templates/*.jinja`
    /// when the folder has them, else the `chat_template` entry of `tokenizer_config.json`.
    public let chatTemplates: [String]

    private let tokenizer: any Tokenizer

    /// Loads the tokenizer in `folder` (a snapshot holding at least `tokenizer.json` and
    /// `tokenizer_config.json`).
    public static func load(folder: URL) async throws -> BenchmarkTokenizer {
        let tokenizer = try await AutoTokenizer.from(modelFolder: folder)
        let metadata = try readMetadata(folder: folder)
        return BenchmarkTokenizer(
            specialTokens: metadata.specialTokens,
            addedTokens: metadata.addedTokens,
            chatTemplates: metadata.chatTemplates,
            tokenizer: tokenizer
        )
    }

    /// `tokenizer(text, add_special_tokens=False).input_ids`.
    public func encode(_ text: String) -> [Int] {
        tokenizer.encode(text: text, addSpecialTokens: false)
    }

    /// `tokenizer.decode(ids)` with transformers' defaults: special tokens kept, spaces
    /// cleaned up only when the tokenizer config asks for it.
    public func decode(_ ids: [Int]) -> String {
        tokenizer.decode(tokens: ids, skipSpecialTokens: false)
    }

    // MARK: - Metadata

    static func readMetadata(folder: URL) throws -> (specialTokens: [String], addedTokens: [String], chatTemplates: [String]) {
        let config = try jsonObject(at: folder.appending(path: "tokenizer_config.json")) ?? [:]
        let specialTokensMap = try jsonObject(at: folder.appending(path: "special_tokens_map.json"))
        let tokenizerData = try jsonObject(at: folder.appending(path: "tokenizer.json"))
        let modelConfig = try jsonObject(at: folder.appending(path: "config.json"))
        return (
            specialTokens(
                config: config,
                specialTokensMap: specialTokensMap,
                tokenizerClass: tokenizerClass(config: config, modelConfig: modelConfig)
            ),
            addedTokens(tokenizerData: tokenizerData, config: config),
            try chatTemplates(folder: folder, config: config)
        )
    }

    private static let namedSpecialTokens = [
        "bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token",
    ]

    /// transformers 5.15.1 `all_special_tokens`, from `PreTrainedTokenizerBase.from_pretrained`
    /// and `__init__`:
    /// - `additional_special_tokens` is renamed `extra_special_tokens`;
    /// - `special_tokens_map.json` is read only when the config has no `added_tokens_decoder`,
    ///   and then its entries replace the config's (an `extra_special_tokens` list is merged);
    /// - the tokenizer class's own defaults fill in named tokens the config leaves out
    ///   entirely (an explicit `null` stays empty), see `TokenizerClassDefaults`;
    /// - an `extra_special_tokens` dictionary names model-specific special tokens, and so does
    ///   any other `*_token` key holding a token.
    static func specialTokens(config: [String: Any], specialTokensMap: [String: Any]?, tokenizerClass: String?) -> [String] {
        var kwargs = config
        renameAdditionalSpecialTokens(&kwargs)
        if config["added_tokens_decoder"] == nil, let specialTokensMap {
            for (key, value) in specialTokensMap {
                if key == "extra_special_tokens", let list = value as? [Any] {
                    var existing = (kwargs[key] as? [Any] ?? []).compactMap(tokenString)
                    for token in list.compactMap(tokenString) where !existing.contains(where: { $0.codePoints == token.codePoints }) {
                        existing.append(token)
                    }
                    kwargs[key] = existing
                } else {
                    kwargs[key] = value
                }
            }
        }
        renameAdditionalSpecialTokens(&kwargs)
        if let tokenizerClass {
            for (key, value) in TokenizerClassDefaults.specialTokens[tokenizerClass] ?? [:] where kwargs[key] == nil {
                kwargs[key] = value
            }
            if kwargs["extra_special_tokens"] == nil, let extras = TokenizerClassDefaults.extraSpecialTokens[tokenizerClass] {
                kwargs["extra_special_tokens"] = extras
            }
        }

        var named = namedSpecialTokens.compactMap { kwargs[$0].flatMap(tokenString) }
        var extras: [String] = []
        switch kwargs["extra_special_tokens"] {
        case let list as [Any]:
            extras = list.compactMap(tokenString)
        case let dictionary as [String: Any]:
            named += dictionary.keys.sorted().compactMap { dictionary[$0].flatMap(tokenString) }
        default:
            break
        }
        for key in kwargs.keys.sorted() where key.hasSuffix("_token") && !namedSpecialTokens.contains(key) {
            if let token = kwargs[key].flatMap(tokenString) {
                named.append(token)
            }
        }

        var seen = Set<[UInt32]>()
        return (named + extras).filter { seen.insert($0.codePoints).inserted }
    }

    /// The transformers class `AutoTokenizer` picks: `tokenizer_class` from the tokenizer
    /// config (a `Fast` suffix names the same class in transformers 5, except for the few
    /// classes in `classesKeepingFastName`), else from the model's `config.json` (where the
    /// suffix is always dropped), else the class mapped to its `model_type`. Remote code is
    /// never run.
    static func tokenizerClass(config: [String: Any], modelConfig: [String: Any]?) -> String? {
        if let named = config["tokenizer_class"] as? String {
            return named.hasSuffix("Fast") && !TokenizerClassDefaults.classesKeepingFastName.contains(named)
                ? String(named.dropLast(4)) : named
        }
        if let named = modelConfig?["tokenizer_class"] as? String {
            return named.hasSuffix("Fast") && !named.contains("PreTrainedTokenizerFast") ? String(named.dropLast(4)) : named
        }
        return (modelConfig?["model_type"] as? String).flatMap { TokenizerClassDefaults.classByModelType[$0] }
    }

    private static func renameAdditionalSpecialTokens(_ kwargs: inout [String: Any]) {
        if let value = kwargs["additional_special_tokens"], kwargs["extra_special_tokens"] == nil {
            kwargs["extra_special_tokens"] = value
            kwargs["additional_special_tokens"] = nil
        }
    }

    /// `get_added_vocab()`: the tokens in `tokenizer.json`'s `added_tokens`, plus any the
    /// config's `added_tokens_decoder` adds, in ID order.
    static func addedTokens(tokenizerData: [String: Any]?, config: [String: Any]) -> [String] {
        var byID: [Int: String] = [:]
        for item in tokenizerData?["added_tokens"] as? [[String: Any]] ?? [] {
            if let id = item["id"] as? Int, let content = item["content"] as? String {
                byID[id] = content
            }
        }
        for (key, value) in config["added_tokens_decoder"] as? [String: Any] ?? [:] {
            if let id = Int(key), byID[id] == nil, let content = tokenString(value) {
                byID[id] = content
            }
        }
        return byID.keys.sorted().compactMap { byID[$0] }
    }

    /// Standalone template files take priority over the config's `chat_template`, as in
    /// transformers. The config entry is either one template or a list of named ones.
    static func chatTemplates(folder: URL, config: [String: Any]) throws -> [String] {
        var templates: [String] = []
        let main = folder.appending(path: "chat_template.jinja")
        if FileManager.default.fileExists(atPath: main.path) {
            templates.append(try String(contentsOf: main, encoding: .utf8))
        }
        let directory = folder.appending(path: "additional_chat_templates")
        let names = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        for name in names.sorted() where name.hasSuffix(".jinja") {
            templates.append(try String(contentsOf: directory.appending(path: name), encoding: .utf8))
        }
        if !templates.isEmpty {
            return templates
        }
        switch config["chat_template"] {
        case let template as String:
            return [template]
        case let list as [[String: Any]]:
            return list.compactMap { $0["template"] as? String }
        default:
            return []
        }
    }

    /// A token written as a plain string or as an `AddedToken` object.
    private static func tokenString(_ value: Any) -> String? {
        if let string = value as? String {
            return string
        }
        if let dictionary = value as? [String: Any], let content = dictionary["content"] as? String {
            return content
        }
        return nil
    }

    private static func jsonObject(at url: URL) throws -> [String: Any]? {
        guard FileManager.default.fileExists(atPath: url.path) else {
            return nil
        }
        return try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any]
    }
}
