import Foundation

/// The strings a tokenizer's chat template consumes, which a Golden Set answer must not
/// contain when its task sets `forbid_chat_template_tokens`.
///
/// Port of `chat_template_tokens` in `gbench/runners/golden.py` (d3e4283). Against a remote
/// endpoint gBench never has a template of its own, so the tokenizer's template is used.
/// String handling follows Python: substring tests and sorting work on Unicode scalars,
/// `strip()` uses Python's whitespace, and the plain-word test is `re.fullmatch(r"[\w ]+")`.
public struct ChatTemplateTokens: Equatable, Sendable {
    public struct Exclusion: Equatable, Sendable, Codable {
        public let token: String
        public let reason: String
    }

    /// The forbidden tokens, sorted by Unicode scalar value.
    public let tokens: [String]
    /// Candidates left out because ordinary prose contains them, each with its reason.
    public let excluded: [Exclusion]
    /// Whether the tokenizer had any chat template text at all.
    public let chatTemplateFound: Bool

    public init(tokenizer: BenchmarkTokenizer) {
        self.init(
            specialTokens: tokenizer.specialTokens,
            addedTokens: tokenizer.addedTokens,
            chatTemplates: tokenizer.chatTemplates
        )
    }

    /// Every special token, plus every added token that occurs in the template text.
    public init(specialTokens: [String], addedTokens: [String], chatTemplates: [String]) {
        let templateText = chatTemplates.joined(separator: "\n")
        // Keyed by code points: Python's set keeps canonically equivalent spellings apart.
        var candidates: [[UInt32]: String] = [:]
        for token in specialTokens {
            candidates[token.codePoints] = token
        }
        for token in addedTokens where !token.isEmpty && templateText.range(of: token, options: .literal) != nil {
            candidates[token.codePoints] = token
        }

        var tokens: [String] = []
        var excluded: [Exclusion] = []
        for token in candidates.values.sorted(by: Self.scalarOrder) {
            let core = Self.pythonStrip(token)
            if core.isEmpty {
                excluded.append(Exclusion(token: token, reason: "whitespace only"))
            } else if core.count == 1 {
                excluded.append(Exclusion(token: token, reason: "single character"))
            } else if core.allSatisfy(Self.isPlainWordScalar) {
                excluded.append(Exclusion(token: token, reason: "plain word"))
            } else {
                tokens.append(token)
            }
        }
        self.tokens = tokens
        self.excluded = excluded
        chatTemplateFound = !templateText.isEmpty
    }

    /// Python's ordering of `str`: by code point.
    static func scalarOrder(_ lhs: String, _ rhs: String) -> Bool {
        lhs.unicodeScalars.lexicographicallyPrecedes(rhs.unicodeScalars) { $0.value < $1.value }
    }

    /// Python's `str.strip()`, returning scalars so that `count` is Python's `len`.
    static func pythonStrip(_ string: String) -> [Unicode.Scalar] {
        let scalars = Array(string.unicodeScalars)
        guard let first = scalars.firstIndex(where: { !isPythonSpace($0) }),
              let last = scalars.lastIndex(where: { !isPythonSpace($0) }) else {
            return []
        }
        return Array(scalars[first...last])
    }

    /// Python's `str.isspace()` for one character: the Unicode White_Space characters
    /// plus the information separators U+001C to U+001F.
    static func isPythonSpace(_ scalar: Unicode.Scalar) -> Bool {
        scalar.properties.isWhitespace || (0x1C...0x1F).contains(scalar.value)
    }

    /// One character of Python's `[\w ]`: a letter (`isalpha`), a number (`isnumeric`),
    /// an underscore or a space. Combining marks are not `\w` in Python's `re`.
    static func isPlainWordScalar(_ scalar: Unicode.Scalar) -> Bool {
        if scalar == "_" || scalar == " " {
            return true
        }
        switch scalar.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter:
            return true
        default:
            return scalar.properties.numericType != nil
        }
    }
}

extension String {
    /// The string's Unicode scalar values: what Python compares and hashes for `str`.
    var codePoints: [UInt32] {
        unicodeScalars.map(\.value)
    }
}
