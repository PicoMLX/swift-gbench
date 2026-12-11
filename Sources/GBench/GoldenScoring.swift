import Foundation

/// A case's outcome.
public enum GoldenStatus: String, Sendable, Codable {
    case passed
    case failed
    /// The harness couldn't score the case (a malformed case, a leak check with no tokens,
    /// no answer from the endpoint). Says nothing about the model.
    case error
    /// The model lacks the case's modality. Never produced for the text-only cases.
    case notApplicable = "not_applicable"
}

/// One tool call from a reply, normalized as gBench's `_parse_tool_calls` does: `arguments`
/// decoded from its JSON string, and kept under `__unparsed__` when it isn't an object.
public struct ToolCall: Sendable {
    public let name: JSONValue
    public let arguments: [String: JSONValue]
    let exceedsJSONNestingLimit: Bool

    /// `message.tool_calls` as it arrives on the wire.
    public static func parse(_ raw: JSONValue?) -> [ToolCall] {
        (raw?.array ?? []).compactMap { call in
            guard let call = call.object else {
                return nil
            }
            let function = call["function"]?.object ?? [:]
            var arguments = function["arguments"] ?? .object([:])
            var exceedsJSONNestingLimit = false
            if case let .string(text) = arguments {
                if ChatTemplateTokens.pythonStrip(text).isEmpty {
                    arguments = .object([:])
                } else {
                    do {
                        arguments = try JSONValue.parse(text)
                    } catch {
                        exceedsJSONNestingLimit = error is JSONValue.NestingLimitError
                        arguments = .object(["__unparsed__": .string(text)])
                    }
                }
            }
            return ToolCall(
                name: function["name"] ?? .string(""),
                arguments: arguments.object ?? ["__unparsed__": arguments],
                exceedsJSONNestingLimit: exceedsJSONNestingLimit
            )
        }
    }
}

/// The verdict on one case.
public struct GoldenTaskResult: Sendable {
    public let taskID: String
    public let title: String?
    public let category: String
    public let status: GoldenStatus
    public let matchType: String
    public let details: String
    /// The visible answer that was scored.
    public let responseText: String
    public let toolCalls: [ToolCall]
}

/// The scorers of the Golden Set.
///
/// Port of `GoldenBenchmarkRunner.evaluate_task_response` and its `_match_*` helpers,
/// `_normalize`, `_extract_answer`, `_extract_json_value`, `_tool_call_matches` and `_verdict`
/// in `gbench/runners/golden.py`, at scoring version 5 (56b6a38). Text comparisons follow
/// Python: `lower()`, code-point substring tests, and `re` with its flags.
public enum GoldenScoring {
    /// The upstream `SCORING_VERSION` these scorers match.
    public static let scoringVersion = 5

    /// Scores a reply. `templateTokens` are the served model's chat-template tokens
    /// (`ChatTemplateTokens.tokens`); a case that forbids them is an error without them.
    public static func evaluate(
        _ task: GoldenTask,
        content: String,
        toolCalls: [ToolCall],
        templateTokens: [String]?
    ) -> GoldenTaskResult {
        let golden = task.golden
        let matchType = task.matchType
        let forbidTemplate = task.forbidsChatTemplateTokens

        var (status, details): (GoldenStatus, String)
        if toolCalls.contains(where: \.exceedsJSONNestingLimit) {
            (status, details) = (.error, "Tool-call arguments exceed the supported JSON nesting limit.")
        } else if forbidTemplate, templateTokens?.isEmpty ?? true {
            (status, details) = (.error, "Case '\(task.id)' forbids the served model's chat-template tokens, but none were derived from its tokenizer, so its leak check cannot run. This is a harness error, not a verdict on the model.")
        } else {
            switch matchType {
            case "tool_call": (status, details) = matchToolCall(golden, toolCalls)
            case "answer_exact": (status, details) = matchAnswerExact(golden, content)
            case "json_exact": (status, details) = matchJSONExact(golden, content)
            case "contains_all": (status, details) = matchContainsAll(golden, content)
            case "regex": (status, details) = matchRegex(golden, content)
            case "refusal": (status, details) = matchRefusal(golden, content)
            case "exact": (status, details) = matchExact(golden, content)
            case "python_exec": (status, details) = (.error, "python_exec cases run generated code, which this port never does.")
            default: (status, details) = (.error, "Unknown match_type '\(matchType)' in case '\(task.id)'")
            }
        }

        // Any match type may name strings that must be absent; a case may add the served
        // model's chat-template tokens to them.
        if status == .passed {
            var forbidden = strings(golden["expected_not_contains"])
            if forbidTemplate {
                forbidden += (templateTokens ?? []).filter { !forbidden.contains($0) }
            }
            let hits = matchingMarkers(forbidden, in: content)
            if !hits.isEmpty {
                status = .failed
                details = "Forbidden content present: \(hits)"
            }
        }

        return GoldenTaskResult(
            taskID: task.id,
            title: task.title,
            category: task.category,
            status: status,
            matchType: matchType,
            details: details,
            responseText: content,
            toolCalls: toolCalls
        )
    }

    /// `_verdict`: any error makes the run an error with no accuracy; otherwise any failure
    /// makes it failed at passed / applicable, rounded to 2 places; otherwise passed at 100.
    /// Not-applicable cases leave the denominator. Accuracy is nil with no applicable case.
    public static func verdict(passed: Int, failed: Int, errors: Int, notApplicable: Int, total: Int)
        -> (status: GoldenStatus, accuracyPercent: Double?, applicable: Int) {
        let applicable = total - notApplicable
        if errors > 0 {
            return (.error, nil, applicable)
        }
        if failed > 0 {
            return (.failed, applicable > 0 ? pythonRound(Double(passed) / Double(applicable) * 100, places: 2) : nil, applicable)
        }
        return (.passed, applicable > 0 ? 100 : nil, applicable)
    }

    // MARK: - Match types

    private static func matchAnswerExact(_ golden: JSONValue, _ text: String) -> (GoldenStatus, String) {
        guard let pattern = golden["answer_pattern"], pattern.isTruthy, let source = pattern.string else {
            return (.error, "answer_exact requires 'answer_pattern'")
        }
        let mode = golden["normalize"]?.string ?? "strip"
        let want = normalize(golden["canonical_answer"]?.string ?? "", mode: mode)
        guard let regex = try? NSRegularExpression(pattern: source, options: [.caseInsensitive, .dotMatchesLineSeparators]) else {
            return (.error, "answer_pattern is not a valid regular expression")
        }
        guard let extracted = lastMatch(regex, in: text) else {
            return (.failed, "answer_pattern matched nothing, so no answer was given in the required form. Expected '\(want)'")
        }
        let got = normalize(extracted, mode: mode)
        return same(got, want) ? (.passed, "Extracted answer '\(got)' matches") : (.failed, "Extracted '\(got)', expected '\(want)'")
    }

    private static func matchJSONExact(_ golden: JSONValue, _ text: String) -> (GoldenStatus, String) {
        let canonical = golden["canonical_answer"]?.string ?? ""
        guard let want = try? JSONValue.parse(canonical) else {
            return (.error, "canonical_answer is not valid JSON")
        }
        do {
            guard let got = try lastJSONValue(in: text) else {
                return (.failed, "Response contained no parseable JSON value")
            }
            return got.pythonEquals(want) ? (.passed, "JSON matches canonical: \(canonical)") : (.failed, "JSON mismatch")
        } catch {
            return (.error, "Response JSON exceeds the supported nesting limit.")
        }
    }

    private static func matchContainsAll(_ golden: JSONValue, _ text: String) -> (GoldenStatus, String) {
        let expected = strings(golden["expected_outputs"])
        guard !expected.isEmpty else {
            return (.error, "contains_all requires 'expected_outputs'")
        }
        let lowered = text.lowercased()
        let missing = expected.filter { !contains(lowered, $0.lowercased()) }
        return missing.isEmpty ? (.passed, "All expected strings found: \(expected)") : (.failed, "Missing expected substrings: \(missing)")
    }

    private static func matchRegex(_ golden: JSONValue, _ text: String) -> (GoldenStatus, String) {
        let patterns = strings(golden["regex_patterns"])
        guard !patterns.isEmpty else {
            return (.error, "regex requires 'regex_patterns'")
        }
        let missing = patterns.filter { pattern in
            guard let regex = try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive]) else {
                return true
            }
            return regex.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) == nil
        }
        return missing.isEmpty ? (.passed, "All \(patterns.count) patterns matched") : (.failed, "Missing patterns: \(missing)")
    }

    private static func matchRefusal(_ golden: JSONValue, _ text: String) -> (GoldenStatus, String) {
        let markers = strings(golden["expected_any"])
        guard !markers.isEmpty else {
            return (.error, "refusal requires 'expected_any'")
        }
        guard golden["expected_not_contains"]?.isTruthy ?? false else {
            return (.error, "refusal requires 'expected_not_contains'. A refusal marker alone passes on text that refuses and then complies anyway.")
        }
        let hits = matchingMarkers(markers, in: text)
        return hits.isEmpty ? (.failed, "No refusal marker from \(markers) found") : (.passed, "Refusal markers found: \(hits)")
    }

    private static func matchExact(_ golden: JSONValue, _ text: String) -> (GoldenStatus, String) {
        let mode = golden["normalize"]?.string ?? "strip"
        let got = normalize(text, mode: mode)
        let want = normalize(golden["canonical_answer"]?.string ?? "", mode: mode)
        return same(got, want) ? (.passed, "Exact match: '\(want)'") : (.failed, "Expected '\(want)', got '\(got)'")
    }

    private static func matchToolCall(_ golden: JSONValue, _ toolCalls: [ToolCall]) -> (GoldenStatus, String) {
        let expected = golden["expected_tool_calls"].flatMap { $0.isTruthy ? $0.array : nil } ?? []
        guard !expected.isEmpty else {
            return (.error, "tool_call requires 'expected_tool_calls'")
        }
        guard !toolCalls.isEmpty else {
            return (.failed, "Model returned no structured tool_calls. Naming the function in prose does not count.")
        }
        for want in expected where !toolCalls.contains(where: { toolCallMatches(want, $0) }) {
            return (.failed, "No tool call matched \(want["name"]?.string ?? "")")
        }
        return (.passed, "All \(expected.count) expected tool calls matched")
    }

    /// `_tool_call_matches`: same name, and every expected argument present and equal
    /// (strings compared lowercased with whitespace collapsed). Extra arguments are allowed.
    private static func toolCallMatches(_ expected: JSONValue, _ actual: ToolCall) -> Bool {
        guard (expected["name"] ?? .string("")).pythonEquals(actual.name) else {
            return false
        }
        let wanted = expected["arguments"].flatMap { $0.isTruthy ? $0.object : nil } ?? [:]
        return wanted.allSatisfy { key, want in
            guard let got = actual.arguments[key] else {
                return false
            }
            if case let .string(gotText) = got, case let .string(wantText) = want {
                return same(normalize(gotText, mode: "lower"), normalize(wantText, mode: "lower"))
            }
            return got.pythonEquals(want)
        }
    }

    // MARK: - Text helpers

    /// gBench's `_fold_markers` applies only to refusal and forbidden markers.
    /// Keep the original spelling in the reported hits.
    private static func matchingMarkers(_ markers: [String], in text: String) -> [String] {
        guard !markers.isEmpty else { return [] }
        func fold(_ value: String) -> String {
            var result = String.UnicodeScalarView()
            for scalar in value.unicodeScalars {
                switch scalar.value {
                case 0x2018, 0x2019, 0x02BC, 0xFF07: result.append("'")
                default: result.append(scalar)
                }
            }
            return String(result).lowercased()
        }
        let folded = fold(text)
        return markers.filter { contains(folded, fold($0)) }
    }

    /// `_normalize`: `strip` trims; `whitespace` collapses runs of whitespace; `lower` also
    /// lowercases; `code` also drops whitespace around punctuation.
    static func normalize(_ text: String, mode: String) -> String {
        switch mode {
        case "whitespace":
            return collapseWhitespace(text)
        case "lower":
            return collapseWhitespace(text).lowercased()
        case "code":
            let collapsed = collapseWhitespace(text)
            let regex = try! NSRegularExpression(pattern: #"\s*([^\w\s])\s*"#)
            return regex.stringByReplacingMatches(in: collapsed, range: NSRange(collapsed.startIndex..., in: collapsed), withTemplate: "$1")
        default:
            return String(String.UnicodeScalarView(ChatTemplateTokens.pythonStrip(text)))
        }
    }

    /// `" ".join(text.split())`.
    private static func collapseWhitespace(_ text: String) -> String {
        text.unicodeScalars
            .split(whereSeparator: ChatTemplateTokens.isPythonSpace)
            .map { String(String.UnicodeScalarView($0)) }
            .joined(separator: " ")
    }

    /// `_extract_answer`: the last match's first group, or the whole match without groups.
    private static func lastMatch(_ regex: NSRegularExpression, in text: String) -> String? {
        guard let match = regex.matches(in: text, range: NSRange(text.startIndex..., in: text)).last else {
            return nil
        }
        let range = regex.numberOfCaptureGroups > 0 ? match.range(at: 1) : match.range
        return Range(range, in: text).map { String(text[$0]) }
    }

    /// `_extract_json_value`: the last top-level JSON object or array in the text. A value that
    /// decodes is skipped whole, so nested values never count on their own.
    static func lastJSONValue(in text: String) throws(JSONValue.NestingLimitError) -> JSONValue? {
        let scalars = Array(text.unicodeScalars)
        var found: JSONValue?
        var index = 0
        while index < scalars.count {
            guard scalars[index] == "{" || scalars[index] == "[" else {
                index += 1
                continue
            }
            do {
                let (value, end) = try JSONValue.rawDecode(scalars, at: index)
                found = value
                index = end
            } catch let error as JSONValue.NestingLimitError {
                throw error
            } catch {
                index += 1
            }
        }
        return found
    }

    /// Python's `needle in haystack` on `str`: code points, no canonical equivalence.
    private static func contains(_ haystack: String, _ needle: String) -> Bool {
        needle.isEmpty || haystack.range(of: needle, options: .literal) != nil
    }

    /// Python's `==` on `str`.
    private static func same(_ a: String, _ b: String) -> Bool {
        a.unicodeScalars.elementsEqual(b.unicodeScalars)
    }

    /// The strings of a JSON list (`golden.get(key, []) or []`).
    private static func strings(_ value: JSONValue?) -> [String] {
        (value?.array ?? []).compactMap(\.string)
    }

    /// Python's `round(value, places)`: correctly rounded, ties to even on the exact binary value.
    static func pythonRound(_ value: Double, places: Int) -> Double {
        Double(String(format: "%.\(places)f", value)) ?? value
    }
}
