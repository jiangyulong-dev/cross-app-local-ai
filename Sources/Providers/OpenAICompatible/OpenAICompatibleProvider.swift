import Foundation
import OSLog

private let logger = Logger(subsystem: "com.aws.fastlang", category: "openai.provider")

// MARK: - OpenAICompatibleConfig

/// Configuration for an OpenAI-compatible chat completions endpoint.
///
/// Works with any server that speaks the OpenAI `/v1/chat/completions`
/// protocol: vLLM, Ollama, LM Studio, llama.cpp's server, LiteLLM, a
/// corporate gateway, and so on.
struct OpenAICompatibleConfig: Equatable, Sendable {
    /// Base URL such as `http://localhost:8000/v1`, or a full endpoint URL
    /// ending in `/chat/completions`. See `OpenAICompatibleProvider.endpointURL(from:)`.
    var baseURL: String = "http://localhost:8000/v1"
    /// Optional bearer token. `nil` or empty sends no `Authorization` header,
    /// which is the common case for a server on localhost.
    var apiKey: String?
    /// Model id sent in the request body (e.g. `Qwen2.5-14B-Instruct`).
    var modelId: String = ""
    var maxTokens: Int = 1024
    var temperature: Float = 0.7
    var timeoutSeconds: Int = 30
}

// MARK: - OpenAICompatibleProvider

/// LLM provider for self-hosted / third-party OpenAI-compatible APIs.
///
/// A plain value type: it holds no mutable state, so concurrent `generate`
/// calls are safe (`supportsConcurrentRequests == true`). Streaming uses
/// `URLSession.bytes` and parses the server-sent-events stream emitted by
/// `"stream": true` responses.
struct OpenAICompatibleProvider: LlmProvider {
    /// Stable identifier used in `LlmConfig.defaultProvider`, error messages
    /// and logs.
    static let providerID = "openai_compatible"

    let providerName = "OpenAI-Compatible"
    let supportsConcurrentRequests = true

    private let config: OpenAICompatibleConfig
    private let endpoint: URL

    /// - Throws: `LlmError.configuration` when the base URL is not a usable
    ///   http(s) URL. Surfaced to the user through `FailedInitLlmProvider`.
    init(config: OpenAICompatibleConfig) throws {
        guard let url = Self.endpointURL(from: config.baseURL) else {
            throw LlmError.configuration(
                message: "Invalid Base URL '\(config.baseURL)'. Expected an http(s) URL such as http://localhost:8000/v1."
            )
        }
        guard let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https" else {
            throw LlmError.configuration(
                message: "Base URL must use http or https: '\(config.baseURL)'"
            )
        }
        guard let host = url.host, !host.isEmpty else {
            throw LlmError.configuration(
                message: "Base URL is missing a host: '\(config.baseURL)'"
            )
        }
        self.config = config
        self.endpoint = url
    }

    // MARK: - LlmProvider

    func generate(systemPrompt: String, userPrompt: String) async throws -> String {
        let body = try makeRequestBody(stream: false, systemPrompt: systemPrompt, userPrompt: userPrompt)
        let request = makeRequest(body: body, stream: false)

        let data: Data
        let response: URLResponse
        do {
            (data, response) = try await URLSession.shared.data(for: request)
        } catch {
            logger.error("OpenAI-compatible generate failed: \(error.localizedDescription, privacy: .public)")
            throw Self.mapTransportError(error, timeoutSeconds: timeoutSeconds)
        }
        try Self.checkHTTPResponse(response, body: data, modelId: config.modelId)

        let decoded: ChatCompletionResponse
        do {
            decoded = try JSONDecoder().decode(ChatCompletionResponse.self, from: data)
        } catch {
            throw LlmError.provider(
                message: "Failed to decode chat completion response: \(error.localizedDescription)",
                provider: Self.providerID
            )
        }
        guard let text = decoded.choices.first?.message?.content else {
            throw LlmError.provider(message: "Response contained no choices", provider: Self.providerID)
        }
        return text
    }

    func generateStream(
        systemPrompt: String,
        userPrompt: String
    ) async throws -> AsyncThrowingStream<String, Error> {
        let body = try makeRequestBody(stream: true, systemPrompt: systemPrompt, userPrompt: userPrompt)
        let request = makeRequest(body: body, stream: true)

        let bytes: URLSession.AsyncBytes
        let response: URLResponse
        do {
            (bytes, response) = try await URLSession.shared.bytes(for: request)
        } catch {
            logger.error("OpenAI-compatible stream start failed: \(error.localizedDescription, privacy: .public)")
            throw Self.mapTransportError(error, timeoutSeconds: timeoutSeconds)
        }

        // Surface non-2xx responses before handing back a stream, so the
        // caller gets a typed `LlmError` instead of an empty generation.
        if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode) {
            var errorBody = Data()
            do {
                for try await byte in bytes {
                    errorBody.append(byte)
                    if errorBody.count >= 64 * 1024 { break }
                }
            } catch {
                logger.debug("Failed to read error body: \(error.localizedDescription, privacy: .public)")
            }
            throw Self.mapHTTPError(statusCode: http.statusCode, body: errorBody, modelId: config.modelId)
        }

        let timeoutSeconds = self.timeoutSeconds
        return AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    for try await line in bytes.lines {
                        try Task.checkCancellation()
                        switch Self.parseSSELine(line) {
                        case .ignore:
                            continue
                        case .done:
                            continuation.finish()
                            return
                        case let .content(text):
                            continuation.yield(text)
                        case let .serverError(message):
                            continuation.finish(throwing: LlmError.provider(
                                message: message,
                                provider: Self.providerID
                            ))
                            return
                        }
                    }
                    continuation.finish()
                } catch is CancellationError {
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: Self.mapTransportError(
                        error,
                        timeoutSeconds: timeoutSeconds
                    ))
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    func availableModels() -> [ModelInfo] {
        let id = config.modelId.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !id.isEmpty else { return [] }
        return [ModelInfo(id: id, displayName: id)]
    }

    func validate() async throws {
        guard !config.modelId.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw LlmError.configuration(message: "OpenAI-compatible provider requires a model id")
        }
    }

    // MARK: - Endpoint

    /// Normalizes a user-entered base URL into a full chat completions URL.
    ///
    /// Accepts either a base URL (`http://host:8000/v1`, with or without a
    /// trailing slash) or an already-complete endpoint
    /// (`http://host:8000/v1/chat/completions`). Returns `nil` only when the
    /// input is empty or cannot be parsed as a URL; scheme/host checks happen
    /// in `init(config:)`.
    static func endpointURL(from raw: String) -> URL? {
        var trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        while trimmed.hasSuffix("/") {
            trimmed.removeLast()
        }
        guard !trimmed.isEmpty else { return nil }
        let full = trimmed.hasSuffix("/chat/completions") ? trimmed : trimmed + "/chat/completions"
        return URL(string: full)
    }

    // MARK: - Request Building

    private var timeoutSeconds: Int {
        max(1, config.timeoutSeconds)
    }

    private func makeRequest(body: Data, stream: Bool) -> URLRequest {
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.httpBody = body
        request.timeoutInterval = TimeInterval(timeoutSeconds)
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue(stream ? "text/event-stream" : "application/json", forHTTPHeaderField: "Accept")
        if let key = config.apiKey?.trimmingCharacters(in: .whitespacesAndNewlines), !key.isEmpty {
            request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        }
        return request
    }

    /// Builds the JSON body for `/chat/completions`.
    ///
    /// Internal (not private) so unit tests can assert the exact wire shape.
    func makeRequestBody(stream: Bool, systemPrompt: String, userPrompt: String) throws -> Data {
        let payload = ChatRequest(
            model: config.modelId.trimmingCharacters(in: .whitespacesAndNewlines),
            messages: [
                ChatMessage(role: "system", content: systemPrompt),
                ChatMessage(role: "user", content: userPrompt),
            ],
            maxTokens: config.maxTokens > 0 ? config.maxTokens : nil,
            temperature: config.temperature >= 0 ? config.temperature : nil,
            stream: stream
        )
        do {
            return try JSONEncoder().encode(payload)
        } catch {
            throw LlmError.invalidRequest(message: "Failed to encode request: \(error.localizedDescription)")
        }
    }

    // MARK: - SSE Parsing

    /// Result of interpreting a single SSE line from a streaming response.
    enum SSEEvent: Equatable {
        /// Not a data line, or a data line with no content delta.
        case ignore
        /// `data: [DONE]` — the server ended the stream normally.
        case done
        /// A content delta to append to the generation.
        case content(String)
        /// The server sent an error object mid-stream.
        case serverError(String)
    }

    /// Interprets one line of an OpenAI-style SSE stream.
    ///
    /// Tolerates `data:` with or without a following space, ignores comment
    /// lines (`: keep-alive`), `event:`/`id:` lines, empty deltas (role-only
    /// first chunks, final chunks with `delta: {}`) and malformed JSON, which
    /// some servers emit for keep-alives.
    static func parseSSELine(_ line: String) -> SSEEvent {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard trimmed.hasPrefix("data:") else { return .ignore }
        let payload = trimmed.dropFirst(5).trimmingCharacters(in: .whitespaces)
        guard !payload.isEmpty else { return .ignore }
        if payload == "[DONE]" { return .done }
        guard let data = payload.data(using: .utf8) else { return .ignore }

        // Check for an in-band error object before the completion shape: a
        // completion response decodes with an empty `choices` array even when
        // the payload is actually `{"error": {...}}`.
        if let apiError = try? JSONDecoder().decode(APIErrorResponse.self, from: data),
           let message = apiError.messageText {
            return .serverError(message)
        }
        guard let chunk = try? JSONDecoder().decode(ChatCompletionResponse.self, from: data) else {
            return .ignore
        }
        if let content = chunk.choices.first?.delta?.content, !content.isEmpty {
            return .content(content)
        }
        return .ignore
    }

    // MARK: - Error Mapping

    private static func checkHTTPResponse(_ response: URLResponse, body: Data, modelId: String) throws {
        guard let http = response as? HTTPURLResponse else {
            throw LlmError.provider(message: "Unexpected non-HTTP response", provider: providerID)
        }
        guard (200..<300).contains(http.statusCode) else {
            throw mapHTTPError(statusCode: http.statusCode, body: body, modelId: modelId)
        }
    }

    /// Maps an HTTP error status + body to a typed `LlmError`.
    static func mapHTTPError(statusCode: Int, body: Data, modelId: String) -> LlmError {
        let message = apiErrorMessage(from: body)
        let detail = message.isEmpty ? "HTTP \(statusCode)" : "HTTP \(statusCode): \(message)"

        switch statusCode {
        case 401, 403:
            return .authentication(message: detail, provider: providerID)
        case 404:
            // Servers report an unknown model id as 404 with the model name in
            // the message; a bare 404 usually means the path is wrong (e.g. a
            // base URL missing its /v1 segment).
            if message.lowercased().contains("model") {
                return .modelNotFound(modelId: modelId, availableModels: [])
            }
            return .invalidRequest(message: "\(detail). Check the Base URL (it usually ends in /v1).")
        case 429:
            return .rateLimit(message: detail, retryAfterSecs: nil)
        case 400, 422:
            return .invalidRequest(message: detail)
        default:
            return .provider(message: detail, provider: providerID)
        }
    }

    /// Extracts a human-readable message from an OpenAI-style error body,
    /// falling back to the raw (truncated) body text.
    static func apiErrorMessage(from body: Data) -> String {
        guard !body.isEmpty else { return "" }
        if let decoded = try? JSONDecoder().decode(APIErrorResponse.self, from: body),
           let message = decoded.messageText {
            return message
        }
        return String(decoding: body.prefix(512), as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Maps `URLSession`/transport failures to `LlmError`.
    static func mapTransportError(_ error: Error, timeoutSeconds: Int) -> LlmError {
        if error is CancellationError {
            return .network(message: "Request was cancelled")
        }
        if let urlError = error as? URLError {
            if urlError.code == .timedOut {
                return .timeout(seconds: timeoutSeconds)
            }
            return .network(message: urlError.localizedDescription)
        }
        return .network(message: error.localizedDescription)
    }

    // MARK: - Wire Types

    private struct ChatRequest: Encodable {
        let model: String
        let messages: [ChatMessage]
        let maxTokens: Int?
        let temperature: Float?
        let stream: Bool

        enum CodingKeys: String, CodingKey {
            case model, messages, temperature, stream
            case maxTokens = "max_tokens"
        }
    }

    private struct ChatMessage: Codable {
        let role: String
        let content: String
    }

    /// Decodes both non-streaming (`choices[].message`) and streaming
    /// (`choices[].delta`) responses with one type.
    private struct ChatCompletionResponse: Decodable {
        struct Choice: Decodable {
            struct Message: Decodable { let content: String? }
            struct Delta: Decodable { let content: String? }
            let message: Message?
            let delta: Delta?
        }

        let choices: [Choice]
    }

    /// OpenAI-style error body: `{"error": {"message": "..."}}`. `detail` is
    /// accepted too, for FastAPI-style validation errors some gateways emit.
    private struct APIErrorResponse: Decodable {
        struct Payload: Decodable { let message: String? }
        let error: Payload?
        let detail: String?

        var messageText: String? {
            if let message = error?.message, !message.isEmpty { return message }
            if let detail, !detail.isEmpty { return detail }
            return nil
        }
    }
}
