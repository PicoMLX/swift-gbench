import Foundation

/// A JSON value parsed and compared the way Python's `json` module and `==` do, which is
/// what gBench's Golden Set scorers rely on:
///
/// - `parse` is `json.loads`; `rawDecode` is `JSONDecoder.raw_decode`, which reads one value
///   from the start of a string and reports where it ended. Both accept `NaN`, `Infinity` and
///   `-Infinity`, reject control characters inside strings, and index by Unicode scalar, as
///   Python indexes `str` by code point.
/// - `pythonEquals` is Python's `==`: `1 == 1.0`, `True == 1`, objects ignore key order,
///   strings compare code points.
public indirect enum JSONValue: Sendable {
    case null
    case bool(Bool)
    case integer(Int)
    /// An integer outside `Int`'s range, as its JSON digits. Python keeps it exact.
    case bigInteger(String)
    case float(Double)
    case string(String)
    case array([JSONValue])
    case object([String: JSONValue])

    struct ParseError: Error {}
    struct NestingLimitError: Error {}

    // Bound recursive parsing of model replies in the host process.
    static let maximumNestingDepth = 128

    /// `json.loads`: one value, optionally surrounded by JSON whitespace.
    public static func parse(_ text: String) throws -> JSONValue {
        let scalars = Array(text.unicodeScalars)
        var parser = Parser(scalars: scalars, index: 0)
        parser.skipWhitespace()
        let value = try parser.value()
        parser.skipWhitespace()
        guard parser.index == scalars.count else {
            throw ParseError()
        }
        return value
    }

    /// `json.JSONDecoder().raw_decode(text[start:])`: the value starting exactly at `start`,
    /// and the scalar index just after it.
    static func rawDecode(_ scalars: [Unicode.Scalar], at start: Int) throws -> (value: JSONValue, end: Int) {
        var parser = Parser(scalars: scalars, index: start)
        let value = try parser.value()
        return (value, parser.index)
    }

    /// Python's `==` on the decoded values.
    public func pythonEquals(_ other: JSONValue) -> Bool {
        switch (self, other) {
        case (.null, .null):
            return true
        case let (.string(a), .string(b)):
            return a.unicodeScalars.elementsEqual(b.unicodeScalars)
        case let (.array(a), .array(b)):
            return a.count == b.count && zip(a, b).allSatisfy { $0.pythonEquals($1) }
        case let (.object(a), .object(b)):
            return a.count == b.count && a.allSatisfy { key, value in b[key].map(value.pythonEquals) ?? false }
        default:
            guard let a = numeric, let b = other.numeric else {
                return false
            }
            return Self.numbersEqual(a, b)
        }
    }

    /// Python compares an integer and a float exactly: the float must be that whole number.
    private static func numbersEqual(_ a: Number, _ b: Number) -> Bool {
        switch (a, b) {
        case let (.integer(x), .integer(y)): x == y
        case let (.big(x), .big(y)): x == y
        case let (.float(x), .float(y)): x == y
        case let (.integer(x), .float(y)), let (.float(y), .integer(x)): Int(exactly: y) == x
        case let (.big(x), .float(y)), let (.float(y), .big(x)):
            y.isFinite && y.rounded(.towardZero) == y && String(format: "%.0f", y) == x
        case (.integer, .big), (.big, .integer): false
        }
    }

    /// Python's truth value: false for null, false, 0, 0.0, "", [] and {}.
    public var isTruthy: Bool {
        switch self {
        case .null: false
        case let .bool(value): value
        case let .integer(value): value != 0
        case .bigInteger: true
        case let .float(value): value != 0
        case let .string(value): !value.isEmpty
        case let .array(value): !value.isEmpty
        case let .object(value): !value.isEmpty
        }
    }

    public subscript(key: String) -> JSONValue? {
        if case let .object(object) = self {
            return object[key]
        }
        return nil
    }

    public var string: String? {
        if case let .string(value) = self {
            return value
        }
        return nil
    }

    public var array: [JSONValue]? {
        if case let .array(value) = self {
            return value
        }
        return nil
    }

    public var object: [String: JSONValue]? {
        if case let .object(value) = self {
            return value
        }
        return nil
    }

    /// The value as Foundation objects, for `JSONSerialization`.
    public var foundationObject: Any {
        switch self {
        case .null: NSNull()
        case let .bool(value): value
        case let .integer(value): value
        case let .bigInteger(value): NSDecimalNumber(string: value)
        case let .float(value): value
        case let .string(value): value
        case let .array(value): value.map(\.foundationObject)
        case let .object(value): value.mapValues(\.foundationObject)
        }
    }

    /// A value from `JSONSerialization` output.
    public init(foundationObject object: Any) {
        switch object {
        case is NSNull:
            self = .null
        case let number as NSNumber:
            if CFGetTypeID(number) == CFBooleanGetTypeID() {
                self = .bool(number.boolValue)
            } else if CFNumberIsFloatType(number) {
                self = .float(number.doubleValue)
            } else {
                self = .integer(number.intValue)
            }
        case let string as String:
            self = .string(string)
        case let array as [Any]:
            self = .array(array.map(JSONValue.init(foundationObject:)))
        case let dictionary as [String: Any]:
            self = .object(dictionary.mapValues(JSONValue.init(foundationObject:)))
        default:
            self = .null
        }
    }

    private enum Number {
        case integer(Int)
        case big(String)
        case float(Double)
    }

    /// Booleans are integers in Python.
    private var numeric: Number? {
        switch self {
        case let .bool(value): .integer(value ? 1 : 0)
        case let .integer(value): .integer(value)
        case let .bigInteger(value): .big(value)
        case let .float(value): .float(value)
        default: nil
        }
    }

    // MARK: - Parser

    /// A port of the parsing rules of CPython's `_json` scanner.
    private struct Parser {
        let scalars: [Unicode.Scalar]
        var index: Int

        mutating func skipWhitespace() {
            while index < scalars.count, [" ", "\t", "\n", "\r"].contains(scalars[index]) {
                index += 1
            }
        }

        mutating func value(at depth: Int = 0) throws -> JSONValue {
            guard index < scalars.count else {
                throw ParseError()
            }
            let scalar = scalars[index]
            if depth >= JSONValue.maximumNestingDepth, scalar == "{" || scalar == "[" {
                throw NestingLimitError()
            }
            switch scalar {
            case "{": return try object(depth: depth + 1)
            case "[": return try array(depth: depth + 1)
            case "\"": return .string(try string())
            case "n": try literal("null"); return .null
            case "t": try literal("true"); return .bool(true)
            case "f": try literal("false"); return .bool(false)
            case "N": try literal("NaN"); return .float(.nan)
            case "I": try literal("Infinity"); return .float(.infinity)
            case "-" where matches("-Infinity"): index += 9; return .float(-.infinity)
            default: return try number()
            }
        }

        private func matches(_ word: String) -> Bool {
            let word = Array(word.unicodeScalars)
            return index + word.count <= scalars.count && Array(scalars[index..<index + word.count]) == word
        }

        private mutating func literal(_ word: String) throws {
            guard matches(word) else {
                throw ParseError()
            }
            index += word.unicodeScalars.count
        }

        private mutating func object(depth: Int) throws -> JSONValue {
            index += 1
            var object: [String: JSONValue] = [:]
            skipWhitespace()
            if index < scalars.count, scalars[index] == "}" {
                index += 1
                return .object(object)
            }
            while true {
                guard index < scalars.count, scalars[index] == "\"" else {
                    throw ParseError()
                }
                let key = try string()
                skipWhitespace()
                guard index < scalars.count, scalars[index] == ":" else {
                    throw ParseError()
                }
                index += 1
                skipWhitespace()
                object[key] = try value(at: depth)
                skipWhitespace()
                guard index < scalars.count else {
                    throw ParseError()
                }
                if scalars[index] == "}" {
                    index += 1
                    return .object(object)
                }
                guard scalars[index] == "," else {
                    throw ParseError()
                }
                index += 1
                skipWhitespace()
            }
        }

        private mutating func array(depth: Int) throws -> JSONValue {
            index += 1
            var array: [JSONValue] = []
            skipWhitespace()
            if index < scalars.count, scalars[index] == "]" {
                index += 1
                return .array(array)
            }
            while true {
                array.append(try value(at: depth))
                skipWhitespace()
                guard index < scalars.count else {
                    throw ParseError()
                }
                if scalars[index] == "]" {
                    index += 1
                    return .array(array)
                }
                guard scalars[index] == "," else {
                    throw ParseError()
                }
                index += 1
                skipWhitespace()
            }
        }

        private mutating func string() throws -> String {
            index += 1
            var result = String.UnicodeScalarView()
            while index < scalars.count {
                let scalar = scalars[index]
                index += 1
                switch scalar {
                case "\"":
                    return String(result)
                case "\\":
                    guard index < scalars.count else {
                        throw ParseError()
                    }
                    let escape = scalars[index]
                    index += 1
                    switch escape {
                    case "\"", "\\", "/": result.append(escape)
                    case "b": result.append("\u{8}")
                    case "f": result.append("\u{C}")
                    case "n": result.append("\n")
                    case "r": result.append("\r")
                    case "t": result.append("\t")
                    case "u": result.append(try unicodeEscape())
                    default: throw ParseError()
                    }
                default:
                    guard scalar.value >= 0x20 else {
                        throw ParseError()
                    }
                    result.append(scalar)
                }
            }
            throw ParseError()
        }

        /// `\uXXXX`, joining a surrogate pair. A lone surrogate, which Python keeps in its
        /// string, becomes U+FFFD.
        private mutating func unicodeEscape() throws -> Unicode.Scalar {
            let high = try hex4()
            if (0xD800...0xDBFF).contains(high), matches("\\u") {
                let saved = index
                index += 2
                let low = try hex4()
                if (0xDC00...0xDFFF).contains(low) {
                    return Unicode.Scalar(0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00))!
                }
                index = saved
            }
            return Unicode.Scalar(high) ?? "\u{FFFD}"
        }

        private mutating func hex4() throws -> UInt32 {
            guard index + 4 <= scalars.count,
                  scalars[index..<index + 4].allSatisfy({ $0.properties.isASCIIHexDigit }),
                  let value = UInt32(String(String.UnicodeScalarView(scalars[index..<index + 4])), radix: 16) else {
                throw ParseError()
            }
            index += 4
            return value
        }

        /// `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][-+]?[0-9]+)?`, ASCII digits only. Without a
        /// fraction or exponent it is an integer.
        private mutating func number() throws -> JSONValue {
            let start = index
            func digits() -> Int {
                let from = index
                while index < scalars.count, ("0"..."9").contains(scalars[index]) {
                    index += 1
                }
                return index - from
            }
            if index < scalars.count, scalars[index] == "-" {
                index += 1
            }
            guard index < scalars.count, ("0"..."9").contains(scalars[index]) else {
                index = start
                throw ParseError()
            }
            if scalars[index] == "0" {
                index += 1
            } else {
                _ = digits()
            }
            var isFloat = false
            if index + 1 < scalars.count, scalars[index] == ".", ("0"..."9").contains(scalars[index + 1]) {
                index += 1
                _ = digits()
                isFloat = true
            }
            if index < scalars.count, scalars[index] == "e" || scalars[index] == "E" {
                let beforeExponent = index
                index += 1
                if index < scalars.count, scalars[index] == "+" || scalars[index] == "-" {
                    index += 1
                }
                if digits() == 0 {
                    index = beforeExponent
                } else {
                    isFloat = true
                }
            }
            let text = String(String.UnicodeScalarView(scalars[start..<index]))
            if !isFloat {
                return Int(text).map(JSONValue.integer) ?? .bigInteger(text)
            }
            guard let double = Double(text) else {
                throw ParseError()
            }
            return .float(double)
        }
    }
}
