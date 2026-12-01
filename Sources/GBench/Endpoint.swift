import Foundation

/// An OpenAI-compatible endpoint, addressed as gBench addresses it.
///
/// Port of `normalize_endpoint` and `list_served_models` in `gbench/utils/endpoint.py` and
/// `endpoint_auth_headers` in `gbench/runners/eval_suites/base.py` (d3e4283).
struct Endpoint: Sendable {
    /// One entry of `GET /v1/models`.
    struct ServedModel: Equatable, Sendable {
        let id: String
        let ownedBy: String?
    }

    struct HTTPStatusError: Error, Equatable {
        let status: Int
    }

    struct ResponseTooLarge: LocalizedError {
        var errorDescription: String? { "The endpoint's JSON response exceeded 1 MiB." }
    }

    static let maximumJSONResponseBytes = 1024 * 1024

    /// The base URL ending in `/v1`.
    let base: String
    let apiKey: String?

    /// `base` may name the server (`http://127.0.0.1:8080`) or its `/v1` root.
    init(_ url: URL, apiKey: String?) {
        var base = url.absoluteString
        while base.hasSuffix("/") {
            base.removeLast()
        }
        if !base.hasPrefix("http://"), !base.hasPrefix("https://") {
            base = "http://" + base
        }
        self.base = base.hasSuffix("/v1") ? base : base + "/v1"
        self.apiKey = apiKey
    }

    /// A request to `base` + `path` (for example `/chat/completions`), with the endpoint key as
    /// a bearer token when there is one. `timeout` limits how long the connection may stall.
    func request(_ path: String, json body: [String: Any]? = nil, timeout: TimeInterval) throws -> URLRequest {
        var request = URLRequest(url: URL(string: base + path)!, timeoutInterval: timeout)
        if let apiKey, !apiKey.isEmpty {
            request.setValue("Bearer \(apiKey)", forHTTPHeaderField: "Authorization")
        }
        if let body {
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        return request
    }

    /// `GET /v1/models`: the entries that have an ID.
    func servedModels(session: URLSession, timeout: TimeInterval = 5) async throws -> [ServedModel] {
        let (bytes, response) = try await session.bytes(for: request("/models", timeout: timeout))
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard status == 200 else {
            bytes.task.cancel()
            throw HTTPStatusError(status: status)
        }
        let data = try await Self.boundedData(from: bytes, response: response)
        let entries = (try JSONSerialization.jsonObject(with: data) as? [String: Any])?["data"] as? [Any] ?? []
        return entries.compactMap { entry in
            guard let entry = entry as? [String: Any], let id = entry["id"], "\(id)" != "" else {
                return nil
            }
            return ServedModel(id: "\(id)", ownedBy: entry["owned_by"].map { "\($0)" })
        }
    }

    /// Bounds the received body even when the server omits Content-Length.
    static func boundedData(from bytes: URLSession.AsyncBytes, response: URLResponse) async throws -> Data {
        guard response.expectedContentLength <= Int64(maximumJSONResponseBytes) else {
            bytes.task.cancel()
            throw ResponseTooLarge()
        }
        var data = Data()
        if response.expectedContentLength > 0 {
            data.reserveCapacity(Int(response.expectedContentLength))
        }
        for try await byte in bytes {
            guard data.count < maximumJSONResponseBytes else {
                bytes.task.cancel()
                throw ResponseTooLarge()
            }
            data.append(byte)
        }
        try Task.checkCancellation()
        return data
    }
}
