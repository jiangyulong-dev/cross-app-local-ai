import Foundation
import Testing
@testable import FastLang

@Suite("OpenAICompatibleProvider")
struct OpenAICompatibleProviderTests {

    // MARK: - Endpoint normalization

    @Test("base URL gets /chat/completions appended")
    func endpointAppendsPath() {
        let url = OpenAICompatibleProvider.endpointURL(from: "http://localhost:8000/v1")
        #expect(url?.absoluteString == "http://localhost:8000/v1/chat/completions")
    }

    @Test("trailing slashes are trimmed before appending")
    func endpointTrimsTrailingSlash() {
        let url = OpenAICompatibleProvider.endpointURL(from: "http://localhost:8000/v1///")
        #expect(url?.absoluteString == "http://localhost:8000/v1/chat/completions")
    }

    @Test("a full /chat/completions URL is accepted as-is")
    func endpointAcceptsFullURL() {
        let url = OpenAICompatibleProvider.endpointURL(from: "http://host:9000/v1/chat/completions")
        #expect(url?.absoluteString == "http://host:9000/v1/chat/completions")
    }

    @Test("blank input yields nil")
    func endpointBlankIsNil() {
        #expect(OpenAICompatibleProvider.endpointURL(from: "   ") == nil)
        #expect(OpenAICompatibleProvider.endpointURL(from: "") == nil)
    }

    // MARK: - Init validation

    @Test("invalid base URLs are rejected with a configuration error")
    func invalidBaseURLRejected() {
        for baseURL in ["", "ftp://host/v1", "not a url"] {
            do {
                _ = try OpenAICompatibleProvider(config: .init(baseURL: baseURL, modelId: "m"))
                Issue.record("Expected configuration error for base URL '\(baseURL)'")
            } catch let error as LlmError {
                guard case .configuration = error else {
                    Issue.record("Expected configuration error, got \(error)")
                    return
                }
            } catch {
                Issue.record("Expected LlmError, got \(error)")
            }
        }
    }

    // MARK: - Request body

    @Test("request body carries model, prompts, sampling params and stream flag")
    func requestBodyShape() throws {
        let provider = try OpenAICompatibleProvider(config: .init(
            baseURL: "http://localhost:8000/v1",
            modelId: "qwen2.5-14b",
            maxTokens: 321,
            temperature: 0.3
        ))
        let data = try provider.makeRequestBody(stream: true, systemPrompt: "SYS", userPrompt: "USR")
        let json = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])

        #expect(json["model"] as? String == "qwen2.5-14b")
        #expect(json["max_tokens"] as? Int == 321)
        #expect(abs((json["temperature"] as? Double ?? -1) - 0.3) < 0.0001)
        #expect(json["stream"] as? Bool == true)

        let messages = try #require(json["messages"] as? [[String: Any]])
        #expect(messages.count == 2)
        #expect(messages[0]["role"] as? String == "system")
        #expect(messages[0]["content"] as? String == "SYS")
        #expect(messages[1]["role"] as? String == "user")
        #expect(messages[1]["content"] as? String == "USR")
    }

    @Test("non-positive max tokens is omitted from the body")
    func requestBodyOmitsZeroMaxTokens() throws {
        let provider = try OpenAICompatibleProvider(config: .init(
            baseURL: "http://localhost:8000/v1",
            modelId: "m",
            maxTokens: 0
        ))
        let data = try provider.makeRequestBody(stream: false, systemPrompt: "s", userPrompt: "u")
        let json = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        #expect(json["max_tokens"] == nil)
    }

    // MARK: - SSE parsing

    @Test("SSE parser handles deltas, [DONE], comments, empty deltas and malformed lines")
    func sseParsing() {
        #expect(OpenAICompatibleProvider.parseSSELine("data: [DONE]") == .done)
        #expect(OpenAICompatibleProvider.parseSSELine(": keep-alive") == .ignore)
        #expect(OpenAICompatibleProvider.parseSSELine("event: message") == .ignore)
        #expect(OpenAICompatibleProvider.parseSSELine("id: 4") == .ignore)
        #expect(OpenAICompatibleProvider.parseSSELine("") == .ignore)
        #expect(OpenAICompatibleProvider.parseSSELine("data: not-json") == .ignore)
        #expect(
            OpenAICompatibleProvider.parseSSELine("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}")
                == .content("hi")
        )
        #expect(
            OpenAICompatibleProvider.parseSSELine("data:{\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}")
                == .content("hi")
        )
        #expect(OpenAICompatibleProvider.parseSSELine("data: {\"choices\":[{\"delta\":{}}]}") == .ignore)
        #expect(OpenAICompatibleProvider.parseSSELine("data: {\"choices\":[{\"delta\":{\"content\":\"\"}}]}") == .ignore)
    }

    @Test("in-band error objects are surfaced as serverError")
    func sseInBandError() {
        let line = "data: {\"error\":{\"message\":\"overloaded mid-stream\"}}"
        #expect(OpenAICompatibleProvider.parseSSELine(line) == .serverError("overloaded mid-stream"))
    }

    // MARK: - Error mapping

    @Test("HTTP status codes map to typed LlmErrors")
    func httpErrorMapping() {
        func body(_ message: String) -> Data {
            Data("{\"error\":{\"message\":\"\(message)\"}}".utf8)
        }

        let unauthorized = OpenAICompatibleProvider.mapHTTPError(
            statusCode: 401, body: body("Invalid API key"), modelId: "m"
        )
        guard case let .authentication(message, provider) = unauthorized else {
            Issue.record("401 should map to authentication, got \(unauthorized)")
            return
        }
        #expect(message.contains("Invalid API key"))
        #expect(provider == "openai_compatible")

        let missingModel = OpenAICompatibleProvider.mapHTTPError(
            statusCode: 404, body: body("The model `bad` does not exist"), modelId: "bad"
        )
        guard case let .modelNotFound(modelId, _) = missingModel else {
            Issue.record("404 mentioning a model should map to modelNotFound, got \(missingModel)")
            return
        }
        #expect(modelId == "bad")

        let wrongPath = OpenAICompatibleProvider.mapHTTPError(
            statusCode: 404, body: body("Not Found"), modelId: "m"
        )
        guard case .invalidRequest = wrongPath else {
            Issue.record("bare 404 should map to invalidRequest, got \(wrongPath)")
            return
        }

        let rateLimited = OpenAICompatibleProvider.mapHTTPError(
            statusCode: 429, body: body("Rate limit reached"), modelId: "m"
        )
        guard case .rateLimit = rateLimited else {
            Issue.record("429 should map to rateLimit, got \(rateLimited)")
            return
        }

        let badRequest = OpenAICompatibleProvider.mapHTTPError(
            statusCode: 400, body: body("context length exceeded"), modelId: "m"
        )
        guard case .invalidRequest = badRequest else {
            Issue.record("400 should map to invalidRequest, got \(badRequest)")
            return
        }

        let serverError = OpenAICompatibleProvider.mapHTTPError(
            statusCode: 500, body: body("Internal server error"), modelId: "m"
        )
        guard case let .provider(message, _) = serverError else {
            Issue.record("500 should map to provider, got \(serverError)")
            return
        }
        #expect(message.contains("Internal server error"))
    }

    @Test("non-JSON error bodies fall back to raw text")
    func apiErrorMessageFallbacks() {
        #expect(OpenAICompatibleProvider.apiErrorMessage(from: Data()) == "")
        #expect(
            OpenAICompatibleProvider.apiErrorMessage(from: Data("{\"error\":{\"message\":\"boom\"}}".utf8))
                == "boom"
        )
        #expect(
            OpenAICompatibleProvider.apiErrorMessage(from: Data("{\"detail\":\"bad field\"}".utf8))
                == "bad field"
        )
        #expect(
            OpenAICompatibleProvider.apiErrorMessage(from: Data("<html>Bad Gateway</html>".utf8))
                == "<html>Bad Gateway</html>"
        )
    }

    @Test("transport errors map to timeout/network")
    func transportErrorMapping() {
        let timeout = OpenAICompatibleProvider.mapTransportError(
            URLError(.timedOut), timeoutSeconds: 45
        )
        #expect(timeout == .timeout(seconds: 45))

        let refused = OpenAICompatibleProvider.mapTransportError(
            URLError(.cannotConnectToHost), timeoutSeconds: 30
        )
        guard case .network = refused else {
            Issue.record("connection failure should map to network, got \(refused)")
            return
        }
    }

    // MARK: - validate / availableModels

    @Test("validate rejects an empty model id and availableModels stays empty")
    func validateRejectsEmptyModel() async throws {
        let provider = try OpenAICompatibleProvider(config: .init(baseURL: "http://localhost:8000/v1", modelId: "  "))
        #expect(provider.availableModels().isEmpty)
        do {
            try await provider.validate()
            Issue.record("Expected configuration error for empty model id")
        } catch let error as LlmError {
            guard case .configuration = error else {
                Issue.record("Expected configuration error, got \(error)")
                return
            }
        }
    }

    @Test("availableModels reflects the configured model id")
    func availableModelsReflectsConfig() throws {
        let provider = try OpenAICompatibleProvider(config: .init(baseURL: "http://localhost:8000/v1", modelId: "qwen2.5-14b"))
        #expect(provider.availableModels() == [ModelInfo(id: "qwen2.5-14b", displayName: "qwen2.5-14b")])
    }
}

@Suite("OpenAI-compatible config")
struct OpenAICompatibleConfigTests {

    @Test("valid openai_compatible config validates cleanly")
    func validConfigValidates() {
        var config = Config()
        config.llm.defaultProvider = "openai_compatible"
        config.llm.openaiBaseUrl = "http://localhost:8000/v1"
        config.llm.openaiModelId = "qwen2.5-14b"
        #expect(config.validate().isEmpty)
        #expect(config.llm.activeModelId == "qwen2.5-14b")
    }

    @Test("missing model id or bad base URL are validation errors")
    func invalidConfigFailsValidation() {
        var noModel = Config()
        noModel.llm.defaultProvider = "openai_compatible"
        noModel.llm.openaiModelId = ""
        #expect(noModel.validate().contains { $0.contains("openai_compatible") })

        var badURL = Config()
        badURL.llm.defaultProvider = "openai_compatible"
        badURL.llm.openaiModelId = "m"
        badURL.llm.openaiBaseUrl = "ftp://host/v1"
        #expect(badURL.validate().contains { $0.contains("http") })
    }

    @Test("API key is never written to settings.json and openai fields roundtrip")
    func apiKeyNotPersisted() throws {
        var config = Config()
        config.llm.defaultProvider = "openai_compatible"
        config.llm.openaiBaseUrl = "http://192.168.1.10:8000/v1"
        config.llm.openaiModelId = "qwen2.5-14b"
        config.llm.openaiApiKey = "sk-should-not-persist"

        let data = try sharedJSONEncoder.encode(config)
        let json = try #require(String(data: data, encoding: .utf8))
        #expect(json.contains("\"openai_base_url\""))
        #expect(json.contains("\"openai_model_id\""))
        #expect(!json.contains("sk-should-not-persist"))
        #expect(!json.contains("openai_api_key"))

        let decoded = try sharedJSONDecoder.decode(Config.self, from: data)
        #expect(decoded.llm.openaiBaseUrl == "http://192.168.1.10:8000/v1")
        #expect(decoded.llm.openaiModelId == "qwen2.5-14b")
        #expect(decoded.llm.openaiApiKey == nil)
    }

    @Test("legacy settings.json without openai keys falls back to defaults")
    func legacyConfigFallsBack() throws {
        let legacy = "{\"llm\":{\"default_provider\":\"local_llamacpp\"}}"
        let decoded = try sharedJSONDecoder.decode(Config.self, from: Data(legacy.utf8))
        #expect(decoded.llm.defaultProvider == "local_llamacpp")
        #expect(decoded.llm.openaiBaseUrl == "http://localhost:8000/v1")
        #expect(decoded.llm.openaiModelId == "")
    }
}
