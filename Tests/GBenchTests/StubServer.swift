import Foundation
import Synchronization

/// A scripted OpenAI-compatible server for one test, served through `URLProtocol`, so tests
/// need no listening port and can run in parallel. Each stub has its own host name.
struct StubServer: Sendable {
    struct Reply: Sendable {
        var status = 200
        /// Body pieces, each sent after its delay.
        var pieces: [(delay: Duration, data: Data)] = []

        static func json(_ object: Any, status: Int = 200) -> Reply {
            Reply(status: status, pieces: [(.zero, try! JSONSerialization.data(withJSONObject: object))])
        }
    }

    struct Request: Sendable {
        let method: String
        let path: String
        let headers: [String: String]
        let body: Data?

        var json: [String: Any]? {
            body.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        }
    }

    typealias Handler = @Sendable (Request) -> Reply

    let host: String
    let session: URLSession

    /// The server's `/v1` root.
    var url: URL { URL(string: "http://\(host)/v1")! }

    init(_ handler: @escaping Handler) {
        let host = "stub-\(UUID().uuidString.lowercased()).test"
        self.host = host
        StubProtocol.handlers.withLock { $0[host] = handler }
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [StubProtocol.self]
        session = URLSession(configuration: configuration)
    }

    /// Every request the server received, in order.
    var requests: [Request] {
        StubProtocol.received.withLock { $0[host] ?? [] }
    }

    // MARK: - Server-sent events

    /// One `data:` event.
    static func event(_ object: Any) -> Data {
        Data("data: ".utf8) + (try! JSONSerialization.data(withJSONObject: object)) + Data("\n\n".utf8)
    }

    static let done = Data("data: [DONE]\n\n".utf8)

    static func content(_ text: String, key: String = "content") -> Data {
        event(["choices": [["index": 0, "delta": [key: text]]]])
    }

    static func usage(completion: Int, prompt: Int = 530) -> Data {
        event(["choices": [] as [Any], "usage": ["prompt_tokens": prompt, "completion_tokens": completion]])
    }

    /// A streamed reply of `chunks` content chunks `gap` apart, optionally followed by a usage chunk.
    static func stream(chunks: Int, gap: Duration = .milliseconds(2), usage: Int?) -> Reply {
        var pieces: [(Duration, Data)] = (0..<chunks).map { (gap, content("tok\($0) ")) }
        if let usage {
            pieces.append((.zero, Self.usage(completion: usage)))
        }
        pieces.append((.zero, done))
        return Reply(pieces: pieces)
    }

    static func models(_ entries: [[String: String]]) -> Reply {
        .json(["object": "list", "data": entries])
    }
}

final class StubProtocol: URLProtocol, @unchecked Sendable {
    static let handlers = Mutex<[String: StubServer.Handler]>([:])
    static let received = Mutex<[String: [StubServer.Request]]>([:])

    private var delivery: Task<Void, Never>?

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let url = request.url!
        let host = url.host() ?? ""
        let recorded = StubServer.Request(
            method: request.httpMethod ?? "GET",
            path: url.path(),
            headers: request.allHTTPHeaderFields ?? [:],
            body: request.httpBody ?? request.httpBodyStream.map(Self.read)
        )
        Self.received.withLock { $0[host, default: []].append(recorded) }
        guard let handler = Self.handlers.withLock({ $0[host] }) else {
            client?.urlProtocol(self, didFailWithError: URLError(.cannotFindHost))
            return
        }
        let reply = handler(recorded)
        let target = UncheckedSendable((loader: self as URLProtocol, client: client))
        delivery = Task { [target, reply, url] in
            await Self.deliver(reply, url: url, to: target)
        }
    }

    private static func deliver(_ reply: StubServer.Reply, url: URL, to target: UncheckedSendable<(loader: URLProtocol, client: (any URLProtocolClient)?)>) async {
        let (loader, client) = target.value
        let response = HTTPURLResponse(url: url, statusCode: reply.status, httpVersion: "HTTP/1.1",
                                       headerFields: ["Content-Type": "text/event-stream"])!
        client?.urlProtocol(loader, didReceive: response, cacheStoragePolicy: .notAllowed)
        for piece in reply.pieces {
            if piece.delay > .zero {
                try? await Task.sleep(for: piece.delay)
            }
            if Task.isCancelled {
                return
            }
            client?.urlProtocol(loader, didLoad: piece.data)
        }
        client?.urlProtocolDidFinishLoading(loader)
    }

    override func stopLoading() {
        delivery?.cancel()
    }

    private static func read(_ stream: InputStream) -> Data {
        stream.open()
        defer { stream.close() }
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 16_384)
        while stream.hasBytesAvailable {
            let count = stream.read(&buffer, maxLength: buffer.count)
            guard count > 0 else { break }
            data.append(buffer, count: count)
        }
        return data
    }
}

/// URLProtocol hands its client to one loading task at a time.
struct UncheckedSendable<Value>: @unchecked Sendable {
    let value: Value

    init(_ value: Value) {
        self.value = value
    }
}
