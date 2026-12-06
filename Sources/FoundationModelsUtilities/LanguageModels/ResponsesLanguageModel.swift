//===----------------------------------------------------------------------===//
//
// This source file is part of the Foundation Models open source project.
//
// Copyright © 2024-2027 Apple Inc. and the Foundation Models project authors.
//
// Licensed under the Apache License v2.0
//
// See LICENSE.txt for license information
//
//===----------------------------------------------------------------------===//
public import Foundation
#if canImport(FoundationNetworking)
public import FoundationNetworking
#endif
public import FoundationModels
#if canImport(CoreImage)
private import CoreImage
private import UniformTypeIdentifiers
#endif

/// A `LanguageModel` that talks to any OpenAI-compatible `/responses`
/// endpoint, streaming results back through the Foundation Models framework.
///
/// Use this model to drive a `LanguageModelSession` against any remote
/// service that implements the OpenAI Responses API.
///
/// ```swift
/// let model = ResponsesLanguageModel(
///     name: "your-model-name",
///     url: URL(string: "https://api.example.com")!,
///     additionalHeaders: ["Authorization": "Bearer \(apiKey)"]
/// )
///
/// let session = LanguageModelSession(model: model)
/// let response = try await session.respond(to: "Hello!")
/// ```
///
/// Unlike ``ChatCompletionsLanguageModel``, which maps the framework's
/// transcript onto `messages`, this model maps it onto the Responses API's
/// `input` items (messages, `function_call`, `function_call_output`,
/// `reasoning`) and translates the Responses SSE event stream
/// (`response.output_text.delta`, `response.function_call_arguments.delta`,
/// `response.completed`, and so on) back into framework channel events.
@available(iOS 27, macOS 27, visionOS 27, watchOS 27, *)
public struct ResponsesLanguageModel: Sendable, LanguageModel {
  /// The name of the underlying model, sent in the `model` field of each
  /// responses request.
  public var name: String

  /// The base URL of the responses endpoint. The path `/v1/responses` is
  /// appended automatically when the supplied URL does not already include a
  /// `v1` segment.
  public var url: URL

  /// Headers added to every outgoing request, merged on top of the defaults.
  /// Use this to provide authorization tokens or other vendor-specific
  /// headers.
  public var additionalHeaders: [String: String]

  public var supportsGuidedGeneration: Bool

  /// The value sent in the request's `reasoning.effort` field, or `nil` to omit
  /// it and let the model use its own default.
  ///
  /// Accepted values depend on the model (for example `"none"`, `"low"`,
  /// `"medium"`, `"high"`, `"xhigh"`). Some models reject `"none"`, so leave
  /// this `nil` unless you need a specific level.
  public var reasoningEffort: String?

  /// The value sent in the request's `reasoning.summary` field (for example
  /// `"auto"`, `"concise"` or `"detailed"`), or `nil` to omit it.
  ///
  /// Summaries are the only reasoning text the API exposes, and some accounts
  /// must be verified before they are returned.
  public var reasoningSummary: String?

  /// Whether the model asks for, keeps and replays the encrypted reasoning
  /// that the API returns with each reasoning item.
  ///
  /// When `true`, each request sets `include: ["reasoning.encrypted_content"]`.
  /// The returned blob is stored in the transcript reasoning entry's
  /// ``Transcript/Reasoning/signature`` and sent back as the `reasoning` input
  /// item on the next request, so a model that calls tools keeps its own
  /// reasoning across steps even though requests are stateless
  /// (`store: false`). Defaults to `false` because not every
  /// Responses-compatible server supports it.
  public var preservesReasoning: Bool

  /// Whether tool and structured-output schemas are sent with `strict: true`.
  ///
  /// OpenAI's strict mode requires every property to be listed as required and
  /// rejects the request otherwise, so a tool with an optional parameter fails
  /// with `invalid_function_parameters`. Defaults to `false`, which accepts any
  /// schema (as Chat Completions does); turn it on only if every schema is
  /// strict-compatible and you want the server to enforce it.
  public var strictSchemas: Bool

  // Overridden in tests to inject a URLSession with mock protocol handlers.
  var urlSession: URLSession?

  /// Creates a responses language model.
  ///
  /// - Parameters:
  ///   - name: The model identifier sent in the `model` field of each
  ///     request.
  ///   - url: The base URL of the responses endpoint.
  ///   - additionalHeaders: Headers to merge on top of the defaults (for
  ///     example, an `Authorization` header).
  ///   - supportsGuidedGeneration: Whether the endpoint supports the
  ///     `text.format` JSON Schema field for structured output. Defaults to
  ///     `true`.
  ///   - urlSessionConfiguration: An optional `URLSessionConfiguration` used
  ///     to build the `URLSession` that drives requests. Use this to tune
  ///     timeouts, proxies, or other transport settings. When `nil`, an
  ///     ephemeral configuration is used.
  ///   - reasoningEffort: The `reasoning.effort` request value. `nil` (the
  ///     default) omits it.
  ///   - reasoningSummary: The `reasoning.summary` request value. `nil` (the
  ///     default) omits it.
  ///   - preservesReasoning: Whether to request, keep and replay encrypted
  ///     reasoning. See ``preservesReasoning``. Defaults to `false`.
  ///   - strictSchemas: Whether to send schemas with `strict: true`. See
  ///     ``strictSchemas``. Defaults to `false`.
  public init(
    name: String,
    url: URL,
    additionalHeaders: [String: String] = [:],
    supportsGuidedGeneration: Bool = true,
    urlSessionConfiguration: URLSessionConfiguration? = nil,
    reasoningEffort: String? = nil,
    reasoningSummary: String? = nil,
    preservesReasoning: Bool = false,
    strictSchemas: Bool = false
  ) {
    self.name = name
    self.url = url
    self.additionalHeaders = additionalHeaders
    self.supportsGuidedGeneration = supportsGuidedGeneration
    self.reasoningEffort = reasoningEffort
    self.reasoningSummary = reasoningSummary
    self.preservesReasoning = preservesReasoning
    self.strictSchemas = strictSchemas
    self.urlSession = urlSessionConfiguration.map { URLSession(configuration: $0) }
  }

  // Implementation of LanguageModel Protocol
  public var capabilities: LanguageModelCapabilities {
    if supportsGuidedGeneration {
      LanguageModelCapabilities([.vision, .toolCalling, .reasoning, .guidedGeneration])
    } else {
      LanguageModelCapabilities([.vision, .toolCalling, .reasoning])
    }
  }

  public var executorConfiguration: Executor.Configuration {
    Executor.Configuration(
      modelName: name,
      url: url,
      additionalHeaders: additionalHeaders,
      reasoningEffort: reasoningEffort,
      reasoningSummary: reasoningSummary,
      preservesReasoning: preservesReasoning,
      strictSchemas: strictSchemas,
      urlSession: urlSession
    )
  }

  /// An error returned by the responses endpoint in the body of a failed
  /// request, a streaming `error` event, or a `response.failed` event.
  ///
  /// Servers may populate any subset of the optional fields.
  public struct APIError: LocalizedError {
    /// A human-readable explanation of the error returned by the server.
    public var message: String

    /// The error category reported by the server (for example,
    /// `"invalid_request_error"`).
    public var type: String?

    /// The name of the request parameter associated with the error, when
    /// applicable.
    public var param: String?

    /// A short machine-readable error code provided by the server.
    public var code: String?

    /// Creates a new API error.
    ///
    /// - Parameters:
    ///   - message: A human-readable explanation of the error.
    ///   - type: The error category reported by the server.
    ///   - param: The request parameter associated with the error.
    ///   - code: A short machine-readable error code.
    public init(
      message: String,
      type: String? = nil,
      param: String? = nil,
      code: String? = nil
    ) {
      self.message = message
      self.type = type
      self.param = param
      self.code = code
    }

    /// The server's message, followed by its error code and offending
    /// parameter when it supplied them. Without this, `localizedDescription`
    /// falls back to a generic "The operation couldn't be completed" string
    /// and the server's explanation is lost.
    public var errorDescription: String? {
      let details = [
        code.map { "code: \($0)" },
        param.map { "param: \($0)" }
      ].compactMap { $0 }
      guard !details.isEmpty else { return message }
      return "\(message) (\(details.joined(separator: ", ")))"
    }
  }

  /// An error raised by ``ResponsesLanguageModel`` when a request cannot be
  /// issued or its response cannot be parsed.
  public enum RequestError: LocalizedError {
    /// The request could not be constructed because of invalid input. The
    /// associated value contains a human-readable description.
    case invalidRequest(_ description: String)

    /// A streaming event could not be decoded as a responses event.
    case invalidStreamData

    /// The endpoint returned a non-200 HTTP status code. The associated
    /// values contain the status code and the raw response body.
    case httpError(statusCode: Int, data: Data)

    public var errorDescription: String? {
      switch self {
      case .invalidRequest(let description):
        "Invalid request: \(description)"
      case .invalidStreamData:
        "Invalid streaming data received"
      case .httpError(let statusCode, let data):
        """
        HTTP error with status code \(statusCode):
        \(String(data: data, encoding: .utf8) ?? data.description)
        """
      }
    }
  }

  /// The wire format of an error envelope returned by the responses
  /// endpoint, used internally to decode error responses before raising them
  /// as ``APIError``.
  struct ErrorResponse: Codable, Sendable {
    var error: APIError

    struct APIError: Codable, Sendable {
      var message: String
      var type: String?
      var param: String?
      var code: String?
    }
  }

  @available(iOS 27, macOS 27, visionOS 27, watchOS 27, *)
  public struct Executor: LanguageModelExecutor {
    public typealias Model = ResponsesLanguageModel
    private let configuration: Configuration

    /// In-flight bookkeeping for a function call seen in the stream.
    struct PendingFunctionCall {
      var callId: String?
      var name: String?
      var accumulatedArguments = ""
      var registered = false
    }

    public init(configuration: Configuration) {
      self.configuration = configuration
    }

    public struct Configuration: Hashable, Sendable {
      fileprivate let modelName: String
      fileprivate let url: URL
      fileprivate let additionalHeaders: [String: String]
      fileprivate let reasoningEffort: String?
      fileprivate let reasoningSummary: String?
      fileprivate let preservesReasoning: Bool
      fileprivate let strictSchemas: Bool
      fileprivate let urlSession: URLSession?

      public static func == (lhs: Configuration, rhs: Configuration) -> Bool {
        lhs.modelName == rhs.modelName
          && lhs.url == rhs.url
          && lhs.additionalHeaders == rhs.additionalHeaders
          && lhs.reasoningEffort == rhs.reasoningEffort
          && lhs.reasoningSummary == rhs.reasoningSummary
          && lhs.preservesReasoning == rhs.preservesReasoning
          && lhs.strictSchemas == rhs.strictSchemas
      }

      public func hash(into hasher: inout Hasher) {
        hasher.combine(modelName)
        hasher.combine(url)
        hasher.combine(additionalHeaders)
        hasher.combine(reasoningEffort)
        hasher.combine(reasoningSummary)
        hasher.combine(preservesReasoning)
        hasher.combine(strictSchemas)
      }
    }

    public func respond(
      to request: LanguageModelExecutorGenerationRequest,
      model: ResponsesLanguageModel,
      streamingInto channel: LanguageModelExecutorGenerationChannel
    ) async throws {

      // Caller-supplied headers override the defaults on conflict.
      let headers = [
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "User-Agent": Bundle.main.bundleIdentifier ?? "com.apple.FoundationModels"
      ].merging(
        configuration.additionalHeaders,
        uniquingKeysWith: { _, custom in custom }
      )

      // Tests inject a URLSession; production uses a fresh ephemeral one.
      let client = ResponsesClient(
        baseURL: configuration.url,
        headers: headers,
        session: configuration.urlSession ?? URLSession(configuration: .ephemeral)
      )

      // Translate the framework's request into the OpenAI-compatible wire format.
      let responseRequest = ResponsesClient.ResponseRequest(
        model: configuration.modelName,
        input: try convertedTranscript(request.transcript),
        temperature: request.generationOptions.temperature,
        topP: try request.generationOptions.samplingMode.map(topP),
        maxOutputTokens: request.generationOptions.maximumResponseTokens,
        tools: request.enabledToolDefinitions.map { tool in
          ResponsesClient.Tool(
            name: tool.name,
            description: tool.description,
            parameters: tool.parameters,
            strict: configuration.strictSchemas
          )
        },
        toolChoice: ResponsesClient.ResponseRequest.ToolChoice(
          mode: {
            switch request.generationOptions.toolCallingMode?.kind {
            case .allowed, .none: .auto
            case .required: .required
            case .disallowed: .none
            @unknown default: .auto
            }
          }()
        ),
        text: request.schema.map { schema in
          ResponsesClient.TextConfig(
            format: ResponsesClient.TextConfig.Format(
              name: schema.name,
              schema: schema,
              strict: configuration.strictSchemas
            )
          )
        },
        reasoning: configuration.reasoningEffort == nil && configuration.reasoningSummary == nil
          ? nil
          : ResponsesClient.ReasoningConfig(
            effort: configuration.reasoningEffort,
            summary: configuration.reasoningSummary
          ),
        include: configuration.preservesReasoning ? ["reasoning.encrypted_content"] : nil
      )

      // Stream the response back into the framework via `channel`.
      try await Self.processEvents(
        client.streamResponse(request: responseRequest),
        into: channel
      )
    }

    private static func processEvents<EventSequence: AsyncSequence>(
      _ events: EventSequence,
      into channel: LanguageModelExecutorGenerationChannel
    ) async throws where EventSequence.Element == ResponsesClient.StreamEvent {
      // Bookkeeping for function calls. Events correlate a call by
      // `output_index` and/or `item_id` - servers vary in which they
      // supply, so a record is created on first sight and aliased under
      // both identifiers. `registered` tracks whether any `.toolCall` has
      // been forwarded yet; `accumulatedArguments` tracks what the framework
      // has seen, so terminal events carrying authoritative arguments can
      // register calls that never streamed deltas and repair truncated ones.
      var functionCalls: [String: PendingFunctionCall] = [:]
      var keyByOutputIndex: [Int: String] = [:]
      var keyByItemID: [String: String] = [:]

      // Item keys whose text/refusal/reasoning deltas were already streamed,
      // so terminal `done` events are skipped when redundant and used as a
      // fallback when they are the only payload a server sends.
      var streamedTextKeys = Set<String>()
      var streamedRefusalKeys = Set<String>()
      var streamedReasoningKeys = Set<String>()

      // Stable entryIDs per event type for the duration of this stream.
      // Without these, interleaved reasoning/response/toolCalls events would
      // split into multiple transcript entries - the framework only coalesces
      // consecutive events of the same type into the trailing entry.
      let responseEntryID = UUID().uuidString
      let toolCallsEntryID = UUID().uuidString

      // Each reasoning item gets its own transcript entry, keyed by the API's
      // item id (`rs_...`), so its encrypted content can be replayed with the
      // matching `id`. Events that carry no item id share one fallback entry.
      let fallbackReasoningEntryID = UUID().uuidString
      func reasoningEntryID(for itemID: String?) -> String {
        guard let itemID, !itemID.isEmpty else { return fallbackReasoningEntryID }
        return itemID
      }

      // Returns the bookkeeping key for a function-call event, creating a
      // record (and aliases) when the event is the call's first sighting.
      func callKey(outputIndex: Int?, itemID: String?) -> String? {
        if let outputIndex, let key = keyByOutputIndex[outputIndex] {
          return key
        }
        if let itemID, let key = keyByItemID[itemID] {
          return key
        }
        guard outputIndex != nil || itemID != nil else { return nil }
        let key = itemID ?? "output-index-\(outputIndex!)"
        functionCalls[key] = PendingFunctionCall()
        if let outputIndex { keyByOutputIndex[outputIndex] = key }
        if let itemID { keyByItemID[itemID] = key }
        return key
      }

      func registerFunctionCall(
        key: String, callId: String, name: String, arguments: String
      ) async {
        await channel.send(
          .toolCalls(
            entryID: toolCallsEntryID,
            action: .toolCall(
              id: callId,
              name: name,
              action: .appendArguments(arguments, tokenCount: 1)
            )
          )
        )
        functionCalls[key]?.registered = true
      }

      // Applies authoritative terminal arguments for a call: registers it if
      // deltas never streamed, and repairs streamed arguments that diverge
      // from the authoritative payload (lost or truncated deltas) by
      // replacing the tool call in the transcript.
      func applyAuthoritativeArguments(key: String, _ authoritative: String) async {
        guard var call = functionCalls[key] else { return }
        let wasRegistered = call.registered
        let streamedArguments = call.accumulatedArguments
        call.accumulatedArguments = authoritative
        functionCalls[key] = call
        guard let callId = call.callId, let name = call.name else { return }
        if !wasRegistered {
          await registerFunctionCall(
            key: key, callId: callId, name: name, arguments: authoritative
          )
        } else if streamedArguments != authoritative {
          await channel.send(
            .toolCalls(
              entryID: toolCallsEntryID,
              action: .removeToolCall(id: callId)
            )
          )
          await channel.send(
            .toolCalls(
              entryID: toolCallsEntryID,
              action: .toolCall(
                id: callId,
                name: name,
                action: .appendArguments(authoritative, tokenCount: 1)
              )
            )
          )
        }
      }

      for try await event in events {
        switch event.type {
        case "response.output_text.delta":
          if let delta = event.delta, !delta.isEmpty {
            streamedTextKeys.insert(event.itemId ?? "")
            await channel.send(
              .response(
                entryID: responseEntryID,
                action: .appendText(delta, tokenCount: 1)
              )
            )
          }

        // Terminal text events double as a fallback for servers that send
        // no deltas; they are skipped when this item's deltas already
        // streamed, so the text is never doubled.
        case "response.output_text.done":
          if let text = event.text, !text.isEmpty,
            !streamedTextKeys.contains(event.itemId ?? "")
          {
            await channel.send(
              .response(
                entryID: responseEntryID,
                action: .appendText(text, tokenCount: 1)
              )
            )
          }

        // Refusals stream as response text; the model declined, and that is
        // content the framework must surface, not an error to throw.
        case "response.refusal.delta":
          if let delta = event.delta, !delta.isEmpty {
            streamedRefusalKeys.insert(event.itemId ?? "")
            await channel.send(
              .response(
                entryID: responseEntryID,
                action: .appendText(delta, tokenCount: 1)
              )
            )
          }

        case "response.refusal.done":
          if let refusal = event.refusal ?? event.text, !refusal.isEmpty,
            !streamedRefusalKeys.contains(event.itemId ?? "")
          {
            await channel.send(
              .response(
                entryID: responseEntryID,
                action: .appendText(refusal, tokenCount: 1)
              )
            )
          }

        // Reasoning summary deltas (gpt-5 family) and reasoning text deltas
        // (o-family) both stream the model's reasoning; route either to the
        // same reasoning transcript entry.
        case "response.reasoning_summary_text.delta",
          "response.reasoning_text.delta",
          "response.reasoning.delta":
          if let delta = event.delta, !delta.isEmpty {
            let reasoningKey = "\(event.itemId ?? "")#\(event.summaryIndex ?? 0)"
            streamedReasoningKeys.insert(reasoningKey)
            await channel.send(
              .reasoning(
                entryID: reasoningEntryID(for: event.itemId),
                action: .appendText(delta, tokenCount: 1)
              )
            )
          }

        case "response.reasoning_summary_text.done", "response.reasoning_text.done":
          if let text = event.text, !text.isEmpty,
            !streamedReasoningKeys.contains(
              "\(event.itemId ?? "")#\(event.summaryIndex ?? 0)"
            )
          {
            await channel.send(
              .reasoning(
                entryID: reasoningEntryID(for: event.itemId),
                action: .appendText(text, tokenCount: 1)
              )
            )
          }

        case "response.output_item.added":
          if let item = event.item, item.type == "function_call" {
            guard let key = callKey(
              outputIndex: event.outputIndex,
              itemID: event.itemId ?? item.id
            ) else { break }
            if let callId = item.callId, !callId.isEmpty {
              functionCalls[key]?.callId = callId
            }
            if let name = item.name, !name.isEmpty {
              functionCalls[key]?.name = name
            }
          }

        case "response.function_call_arguments.delta":
          guard let key = callKey(
            outputIndex: event.outputIndex,
            itemID: event.itemId
          ), let delta = event.delta, !delta.isEmpty else { break }
          functionCalls[key]?.accumulatedArguments += delta
          if let call = functionCalls[key] {
            if call.registered, let callId = call.callId, let name = call.name {
              await channel.send(
                .toolCalls(
                  entryID: toolCallsEntryID,
                  action: .toolCall(
                    id: callId,
                    name: name,
                    action: .appendArguments(delta, tokenCount: 1)
                  )
                )
              )
            } else if !call.registered, let callId = call.callId, let name = call.name {
              // Deltas streamed before the call's identity became known are
              // covered by forwarding the accumulated arguments now.
              await registerFunctionCall(
                key: key, callId: callId, name: name,
                arguments: call.accumulatedArguments
              )
            }
          }

        case "response.function_call_arguments.done":
          guard let key = callKey(
            outputIndex: event.outputIndex,
            itemID: event.itemId
          ), let arguments = event.arguments else { break }
          if let name = event.name, !name.isEmpty {
            functionCalls[key]?.name = name
          }
          await applyAuthoritativeArguments(key: key, arguments)

        case "response.output_item.done":
          // A completed reasoning item carries the encrypted reasoning when it
          // was requested. Store it as the entry's signature so it is replayed
          // on the next request.
          if let item = event.item, item.type == "reasoning",
            let encrypted = item.encryptedContent, !encrypted.isEmpty
          {
            await channel.send(
              .reasoning(
                entryID: reasoningEntryID(for: item.id ?? event.itemId),
                action: .updateSignature(Data(encrypted.utf8), tokenCount: 0)
              )
            )
          }
          if let item = event.item, item.type == "function_call" {
            guard let key = callKey(
              outputIndex: event.outputIndex,
              itemID: event.itemId ?? item.id
            ) else { break }
            if let callId = item.callId, !callId.isEmpty {
              functionCalls[key]?.callId = callId
            }
            if let name = item.name, !name.isEmpty {
              functionCalls[key]?.name = name
            }
            if let arguments = item.arguments {
              // The completed item carries the authoritative arguments.
              await applyAuthoritativeArguments(key: key, arguments)
            } else if let call = functionCalls[key], !call.registered,
              let callId = call.callId, let name = call.name
            {
              // Calls with no arguments at all (no-argument tools) still
              // register so they appear in the transcript.
              await registerFunctionCall(
                key: key, callId: callId, name: name,
                arguments: call.accumulatedArguments
              )
            }
          }

        // Usage is carried by the terminal `response.completed` (and
        // `response.incomplete`) event. Forward it AFTER content so the
        // authoritative cumulative total overwrites `appendText`'s token
        // credits.
        case "response.completed", "response.incomplete":
          if let usage = event.response?.usage {
            await channel.send(
              .response(
                entryID: responseEntryID,
                action: .updateUsage(
                  input: .init(
                    totalTokenCount: usage.inputTokens ?? 0,
                    cachedTokenCount: usage.inputTokensDetails?.cachedTokens ?? 0
                  ),
                  output: .init(
                    totalTokenCount: usage.outputTokens ?? 0,
                    reasoningTokenCount: usage.outputTokensDetails?.reasoningTokens ?? 0
                  )
                )
              )
            )
          }

        case "error":
          // Servers send either top-level `message`/`code`/`param` fields or a
          // nested `error` object. Fall back to the raw event so an
          // unrecognized shape is still diagnosable.
          let nested = event.error
          let message = event.message ?? nested?.message
          throw ResponsesLanguageModel.APIError(
            message: message ?? "Unknown error: \(event.rawJSON ?? "no details")",
            type: nested?.type,
            param: event.param ?? nested?.param,
            code: event.code ?? nested?.code
          )

        case "response.failed":
          if let error = event.response?.error {
            throw ResponsesLanguageModel.APIError(
              message: error.message ?? "Response failed",
              type: nil,
              param: nil,
              code: error.code
            )
          }
          throw ResponsesLanguageModel.APIError(
            message:
              "Response failed with status \(event.response?.status ?? "failed"): \(event.rawJSON ?? "no details")"
          )

        // response.created, response.in_progress, response.queued,
        // content_part.added/done, built-in-tool events, etc. carry no data
        // the framework needs.
        default:
          break
        }
      }
    }

    private func topP(_ sampling: GenerationOptions.SamplingMode) throws -> Double {
      switch sampling.kind {
      case .greedy:
        return 0

      case .randomTopK:
        throw ResponsesLanguageModel.RequestError.invalidRequest(
          "Top K sampling is not supported"
        )
      case .randomProbabilityThreshold(let threshold, let seed):
        guard seed == nil else {
          throw ResponsesLanguageModel.RequestError.invalidRequest(
            "Setting a random seed is not supported"
          )
        }
        return threshold
      @unknown default:
        throw ResponsesLanguageModel.RequestError.invalidRequest(
          "Unknown sampling mode \(sampling.kind) is not supported"
        )
      }
    }

    private func convertedTranscript(
      _ entries: some Collection<Transcript.Entry>
    ) throws -> [ResponsesClient.InputItem] {

      // Converts a single transcript segment into responses content parts.
      // `textPartType` is "input_text" for user/system/developer messages and
      // "output_text" for assistant messages, matching how the API itself
      // represents each role's content.
      func convertedContent(
        _ segments: some Collection<Transcript.Segment>,
        in entry: Transcript.Entry,
        textPartType: String
      ) throws -> ResponsesClient.MessageContent {
        var parts: [ResponsesClient.ContentPart] = []
        for segment in segments {
          switch segment {
          case .text(let text):
            parts.append(
              ResponsesClient.ContentPart(type: textPartType, text: text.content)
            )
          // Structured content is serialized to JSON text on the wire.
          case .structure(let structure):
            parts.append(
              ResponsesClient.ContentPart(
                type: textPartType,
                text: structure.content.jsonString
              )
            )
          case .attachment(let attachment):
            switch attachment.content {
            case .image(let image):
              #if canImport(CoreImage)
              // Images are inlined as base64 data URLs (JPEG).
              let base64String = image.cgImage.jpegData().base64EncodedString()
              let dataURL = "data:image/jpeg;base64,\(base64String)"
              parts.append(
                ResponsesClient.ContentPart(
                  type: "input_image",
                  imageURL: dataURL,
                  detail: "auto"
                )
              )
              #else
              guard let url = image.url else {
                throw LanguageModelError.unsupportedTranscriptContent(
                  LanguageModelError.UnsupportedTranscriptContent(
                    unsupportedContent: [entry],
                    debugDescription: "Image attachment without a URL is not supported by \(Self.self) on this platform."
                  )
                )
              }
              let dataURL: String
              if url.scheme == "data" {
                dataURL = url.absoluteString
              } else {
                let data = try Data(contentsOf: url)
                let base64String = data.base64EncodedString()
                dataURL = "data:image/jpeg;base64,\(base64String)"
              }
              parts.append(
                ResponsesClient.ContentPart(
                  type: "input_image",
                  imageURL: dataURL,
                  detail: "auto"
                )
              )
              #endif
            case .data:
              throw LanguageModelError.unsupportedTranscriptContent(
                LanguageModelError.UnsupportedTranscriptContent(
                  unsupportedContent: [entry],
                  debugDescription: "Data attachments are not supported by \(Self.self)"
                )
              )
            @unknown default:
              throw LanguageModelError.unsupportedTranscriptContent(
                LanguageModelError.UnsupportedTranscriptContent(
                  unsupportedContent: [entry],
                  debugDescription: "Attachment type not supported by \(Self.self)."
                )
              )
            }

          @unknown default:
            throw LanguageModelError.unsupportedTranscriptContent(
              LanguageModelError.UnsupportedTranscriptContent(
                unsupportedContent: [entry],
                debugDescription: "Unknown segment type not supported by \(Self.self)"
              )
            )
          }
        }

        // Compact single-text-segment messages to a plain string content,
        // matching the API's string-or-array `content` union.
        if parts.count == 1,
          let only = parts.first,
          only.text != nil,
          only.imageURL == nil
        {
          return .text(only.text ?? "")
        }
        return .parts(parts)
      }

      // Joins text/structure segments into the string `output` of a
      // function_call_output item. Non-text segments are skipped.
      func convertedOutput(
        _ segments: some Collection<Transcript.Segment>
      ) -> String {
        var pieces: [String] = []
        for segment in segments {
          switch segment {
          case .text(let text):
            pieces.append(text.content)
          case .structure(let structure):
            pieces.append(structure.content.jsonString)
          case .attachment:
            continue
          @unknown default:
            continue
          }
        }
        return pieces.joined()
      }

      // Reports whether a converted message carries no transmittable
      // content. Empty instructions entries (for example, when a session
      // enables tools without providing instructions) would otherwise be
      // sent as `content: []`, which strict servers reject.
      func isEffectivelyEmpty(
        _ content: ResponsesClient.MessageContent
      ) -> Bool {
        switch content {
        case .text(let text):
          return text.isEmpty
        case .parts(let parts):
          return parts.allSatisfy { part in
            (part.text ?? "").isEmpty && part.imageURL == nil
          }
        }
      }

      var items: [ResponsesClient.InputItem] = []

      // Translate each transcript entry into one or more responses input
      // items, preserving transcript order. Reasoning entries become
      // standalone `reasoning` items (the Responses API has no per-message
      // `reasoning_content` field).
      for entry in entries {
        switch entry {
        case .instructions(let instructions):
          // Instructions become system-role message items.
          let content = try convertedContent(
            instructions.segments,
            in: entry,
            textPartType: "input_text"
          )
          if !isEffectivelyEmpty(content) {
            items.append(
              ResponsesClient.InputItem(
                type: "message",
                role: "system",
                content: content
              )
            )
          }

        case .prompt(let prompt):
          let content = try convertedContent(
            prompt.segments,
            in: entry,
            textPartType: "input_text"
          )
          if !isEffectivelyEmpty(content) {
            items.append(
              ResponsesClient.InputItem(
                type: "message",
                role: "user",
                content: content
              )
            )
          }

        case .toolCalls(let toolCalls):
          // Each tool call becomes a `function_call` input item. The
          // framework's tool-call id is the Responses `call_id`, so a later
          // `function_call_output` round-trips via `toolOutput.id`.
          for call in toolCalls {
            items.append(
              ResponsesClient.InputItem(
                type: "function_call",
                callId: call.id,
                name: call.toolName,
                arguments: call.arguments.jsonString
              )
            )
          }

        case .toolOutput(let toolOutput):
          items.append(
            ResponsesClient.InputItem(
              type: "function_call_output",
              callId: toolOutput.id,
              output: convertedOutput(toolOutput.segments)
            )
          )

        case .response(let response):
          let content = try convertedContent(
            response.segments,
            in: entry,
            textPartType: "output_text"
          )
          if !isEffectivelyEmpty(content) {
            items.append(
              ResponsesClient.InputItem(
                type: "message",
                role: "assistant",
                content: content
              )
            )
          }

        case .reasoning(let reasoning):
          let text = reasoning.segments.compactMap { segment -> String? in
            if case .text(let textSegment) = segment { return textSegment.content }
            return nil
          }.joined()
          if let signature = reasoning.signature,
            let encrypted = String(data: signature, encoding: .utf8),
            !encrypted.isEmpty
          {
            // The entry holds the item's encrypted reasoning: replay it with
            // its original id so the model continues its own reasoning chain.
            items.append(
              ResponsesClient.InputItem(
                type: "reasoning",
                id: reasoning.id,
                summary: text.isEmpty ? [] : [ResponsesClient.SummaryPart(text: text)],
                encryptedContent: encrypted
              )
            )
          } else if !text.isEmpty {
            // No encrypted reasoning (it wasn't requested, or the entry came
            // from another provider): replay the summary as context only.
            items.append(
              ResponsesClient.InputItem(
                type: "reasoning",
                summary: [ResponsesClient.SummaryPart(text: text)]
              )
            )
          }

        case .data:
          // Data entries carry custom binary payloads. This model does not
          // declare support for any data entry types, so skip them on replay
          // the same way unknown entry kinds are skipped.
          continue

        @unknown default:
          continue
        }
      }

      return items
    }
  }
}

@available(iOS 27, macOS 27, visionOS 27, watchOS 27, *)
private struct ResponsesClient {
  let baseURL: URL
  let headers: [String: String]
  let session: URLSession

  func streamResponse(
    request: ResponseRequest
  ) -> AsyncThrowingStream<StreamEvent, Swift.Error> {
    AsyncThrowingStream { continuation in
      let task = Task {
        do {
          let urlRequest = try buildURLRequest(for: request)
          #if canImport(Darwin)
          let (stream, response) = try await session.bytes(for: urlRequest)
          guard let httpResponse = response as? HTTPURLResponse else {
            throw ResponsesLanguageModel.RequestError.invalidRequest(
              "Expected an HTTP response"
            )
          }

          guard httpResponse.statusCode == 200 else {
            throw ResponsesLanguageModel.RequestError.httpError(
              statusCode: httpResponse.statusCode,
              data: try await stream.reduce(Data(), { $0 + [$1] })
            )
          }

          var parser = StreamParser()
          // Split lines manually instead of `stream.lines`: AsyncLineSequence
          // drops empty lines, and a blank line is what terminates an SSE
          // event.
          var lineBuffer = Data()
          for try await byte in stream {
            if byte == UInt8(ascii: "\n") {
              let line = String(decoding: lineBuffer, as: UTF8.self)
              lineBuffer.removeAll()
              if let event = try parser.consume(line) {
                continuation.yield(event)
              }
            } else {
              lineBuffer.append(byte)
            }
          }
          if !lineBuffer.isEmpty,
            let event = try parser.consume(String(decoding: lineBuffer, as: UTF8.self))
          {
            continuation.yield(event)
          }
          if let event = try parser.flush() {
            continuation.yield(event)
          }

          continuation.finish()
          #else
          let (data, response) = try await session.data(for: urlRequest)
          guard let httpResponse = response as? HTTPURLResponse else {
            throw ResponsesLanguageModel.RequestError.invalidRequest(
              "Expected an HTTP response"
            )
          }

          guard httpResponse.statusCode == 200 else {
            throw ResponsesLanguageModel.RequestError.httpError(
              statusCode: httpResponse.statusCode,
              data: data
            )
          }

          let body = String(data: data, encoding: .utf8) ?? ""
          var parser = StreamParser()
          for line in body.split(separator: "\n", omittingEmptySubsequences: false) {
            if let event = try parser.consume(String(line)) {
              continuation.yield(event)
            }
          }
          if let event = try parser.flush() {
            continuation.yield(event)
          }

          continuation.finish()
          #endif

        } catch {
          continuation.finish(throwing: error)
        }
      }
      continuation.onTermination = { _ in task.cancel() }
    }
  }

  private func buildURLRequest(for request: ResponseRequest) throws -> URLRequest {
    let isVersioned = baseURL.pathComponents.contains { component in
      component.wholeMatch(of: #/v\d+/#) != nil
    }
    let endpoint = isVersioned ? "/responses" : "/v1/responses"
    let url = baseURL.appendingPathComponent(endpoint)
    var urlRequest = URLRequest(url: url)
    urlRequest.httpMethod = "POST"
    for (header, value) in headers {
      urlRequest.setValue(value, forHTTPHeaderField: header)
    }

    let encoder = JSONEncoder()
    urlRequest.httpBody = try encoder.encode(request)

    return urlRequest
  }

  /// Reassembles SSE events from raw lines. A blank line terminates an
  /// event; consecutive `data:` fields within one event join with "\n";
  /// `event:`, `id:`, and `retry:` fields and `:` comments are ignored -
  /// the event type is dispatched from the JSON `type` field on `data:`
  /// payloads, so the SSE `event:` header is optional. Handles `data:` with
  /// or without a following space and tolerates CRLF line endings.
  struct StreamParser {
    private var pendingDataLines: [String] = []

    mutating func consume(_ rawLine: String) throws -> StreamEvent? {
      var line = rawLine
      while line.hasSuffix("\r") {
        line.removeLast()
      }

      guard !line.isEmpty else {
        return try dispatchPendingData()
      }
      guard !line.hasPrefix(":"), let colon = line.firstIndex(of: ":") else {
        return nil
      }

      let field = line[line.startIndex..<colon]
      guard field == "data" else { return nil }
      var value = line[line.index(after: colon)...]
      if value.hasPrefix(" ") {
        value.removeFirst()
      }
      pendingDataLines.append(String(value))
      return nil
    }

    /// Dispatches an event that was still pending when the stream ended,
    /// for servers that omit the trailing blank line.
    mutating func flush() throws -> StreamEvent? {
      try dispatchPendingData()
    }

    private mutating func dispatchPendingData() throws -> StreamEvent? {
      guard !pendingDataLines.isEmpty else { return nil }
      let data = pendingDataLines.joined(separator: "\n")
      pendingDataLines = []

      let trimmedData = data.trimmingCharacters(in: .whitespacesAndNewlines)
      if trimmedData.isEmpty || trimmedData.uppercased() == "[DONE]" {
        return nil
      }

      let decoder = JSONDecoder()
      do {
        var event = try decoder.decode(StreamEvent.self, from: Data(trimmedData.utf8))
        event.rawJSON = trimmedData
        return event
      } catch {
        if let response = try? decoder.decode(
          ResponsesLanguageModel.ErrorResponse.self,
          from: Data(trimmedData.utf8)
        ) {
          throw ResponsesLanguageModel.APIError(
            message: response.error.message,
            type: response.error.type,
            param: response.error.param,
            code: response.error.code
          )
        }
        throw error
      }
    }
  }

  struct ResponseRequest: Encodable {
    struct ToolChoice: Encodable {
      let mode: Mode

      enum Mode: String, Encodable {
        case auto
        case required
        case none
      }

      func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(mode)
      }
    }

    var model: String
    var input: [InputItem]
    var temperature: Double?
    var topP: Double?
    var maxOutputTokens: Int?
    var tools: [Tool]
    var toolChoice: ToolChoice
    var text: TextConfig?
    var reasoning: ReasoningConfig?
    var include: [String]?
    var stream = true
    // Stateless: replay the full transcript as `input` every turn and never
    // reference `previous_response_id`, so don't accumulate stored responses.
    var store = false

    private enum CodingKeys: String, CodingKey {
      case model
      case input
      case temperature
      case topP = "top_p"
      case maxOutputTokens = "max_output_tokens"
      case tools
      case toolChoice = "tool_choice"
      case text
      case reasoning
      case include
      case stream
      case store
    }
  }

  struct InputItem: Encodable {
    var type: String
    var id: String? = nil
    var role: String? = nil
    var content: MessageContent? = nil
    var callId: String? = nil
    var name: String? = nil
    var arguments: String? = nil
    var output: String? = nil
    var summary: [SummaryPart]? = nil
    var encryptedContent: String? = nil

    private enum CodingKeys: String, CodingKey {
      case type
      case id
      case role
      case content
      case callId = "call_id"
      case name
      case arguments
      case output
      case summary
      case encryptedContent = "encrypted_content"
    }

    func encode(to encoder: Encoder) throws {
      var container = encoder.container(keyedBy: CodingKeys.self)

      try container.encode(type, forKey: .type)
      try container.encodeIfPresent(id, forKey: .id)
      try container.encodeIfPresent(role, forKey: .role)
      try container.encodeIfPresent(callId, forKey: .callId)
      try container.encodeIfPresent(name, forKey: .name)
      try container.encodeIfPresent(arguments, forKey: .arguments)
      try container.encodeIfPresent(output, forKey: .output)
      try container.encodeIfPresent(summary, forKey: .summary)
      try container.encodeIfPresent(encryptedContent, forKey: .encryptedContent)

      if let content {
        switch content {
        case .text(let text):
          try container.encode(text, forKey: .content)
        case .parts(let parts):
          try container.encode(parts, forKey: .content)
        }
      }
    }
  }

  enum MessageContent {
    case text(String)
    case parts([ContentPart])
  }

  struct ContentPart: Encodable {
    var type: String
    var text: String? = nil
    var imageURL: String? = nil
    var detail: String? = nil

    private enum CodingKeys: String, CodingKey {
      case type
      case text
      case imageURL = "image_url"
      case detail
    }

    func encode(to encoder: Encoder) throws {
      var container = encoder.container(keyedBy: CodingKeys.self)

      try container.encode(type, forKey: .type)
      try container.encodeIfPresent(text, forKey: .text)
      try container.encodeIfPresent(imageURL, forKey: .imageURL)
      try container.encodeIfPresent(detail, forKey: .detail)
    }
  }

  struct SummaryPart: Encodable {
    var type = "summary_text"
    var text: String
  }

  /// The `reasoning` request object. `nil` fields are omitted.
  struct ReasoningConfig: Encodable {
    var effort: String?
    var summary: String?
  }

  struct Tool: Encodable {
    var type = "function"
    var name: String
    var description: String
    var parameters: GenerationSchema
    var strict: Bool
  }

  struct TextConfig: Encodable {
    var format: Format

    struct Format: Encodable {
      var type = "json_schema"
      var name: String
      var schema: GenerationSchema
      var strict: Bool
    }
  }

  /// A single decoded SSE event. All fields except `type` are optional; the
  /// decoder ignores unknown keys, so one envelope covers every event variant.
  /// Dispatch happens on `type` in `processEvents`.
  struct StreamEvent: Decodable {
    let type: String
    let delta: String?
    let text: String?
    let refusal: String?
    let arguments: String?
    let outputIndex: Int?
    let itemId: String?
    let item: OutputItem?
    let response: ResponseBody?
    // Top-level fields of the `error` event.
    let message: String?
    let code: String?
    let param: String?
    // Index of the reasoning summary part the event belongs to.
    let summaryIndex: Int?
    // Name echoed by some servers on terminal function-call events.
    let name: String?
    // Nested error object, used by some servers instead of top-level fields.
    let error: ResponseError?
    // The event's JSON as received, for diagnostics. Not decoded from the payload.
    var rawJSON: String? = nil

    private enum CodingKeys: String, CodingKey {
      case type
      case delta
      case text
      case refusal
      case arguments
      case outputIndex = "output_index"
      case itemId = "item_id"
      case item
      case response
      case message
      case code
      case param
      case summaryIndex = "summary_index"
      case name
      case error
    }
  }

  /// An output item embedded in `response.output_item.added` / `.done`. Only
  /// the function-call fields and a reasoning item's `encrypted_content` are
  /// decoded; other item kinds are identified by `type` alone.
  struct OutputItem: Decodable {
    let type: String?
    let id: String?
    let callId: String?
    let name: String?
    let arguments: String?
    // Present on `reasoning` items when encrypted reasoning was requested.
    let encryptedContent: String?

    private enum CodingKeys: String, CodingKey {
      case type
      case id
      case callId = "call_id"
      case name
      case arguments
      case encryptedContent = "encrypted_content"
    }
  }

  /// The response object embedded in lifecycle events
  /// (`response.created` / `.completed` / `.failed` / `.incomplete`).
  struct ResponseBody: Decodable {
    let status: String?
    let usage: Usage?
    let error: ResponseError?
  }

  struct Usage: Decodable {
    let inputTokens: Int?
    let outputTokens: Int?
    let inputTokensDetails: TokenDetails?
    let outputTokensDetails: TokenDetails?

    private enum CodingKeys: String, CodingKey {
      case inputTokens = "input_tokens"
      case outputTokens = "output_tokens"
      case inputTokensDetails = "input_tokens_details"
      case outputTokensDetails = "output_tokens_details"
    }
  }

  struct TokenDetails: Decodable {
    let cachedTokens: Int?
    let reasoningTokens: Int?

    private enum CodingKeys: String, CodingKey {
      case cachedTokens = "cached_tokens"
      case reasoningTokens = "reasoning_tokens"
    }
  }

  struct ResponseError: Decodable {
    let code: String?
    let message: String?
    let type: String?
    let param: String?
  }
}

#if canImport(CoreImage)
private extension CGImage {
  func jpegData() -> Data {
    let imageData = NSMutableData()
    let destination = CGImageDestinationCreateWithData(
      /* data */ imageData,
      /* format */ UTType.jpeg.identifier as CFString,
      /* count */ 1,
      /* options */ nil
    )!
    CGImageDestinationAddImage(destination, self, nil)
    CGImageDestinationFinalize(destination)
    return Data(referencing: imageData)
  }
}
#endif
