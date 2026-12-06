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
#if canImport(Darwin)
import Foundation
import FoundationModels
@testable import FoundationModelsUtilities
import Testing

extension ResponsesTests {
  @Suite struct EncryptedReasoning {
    init() { ResponsesMockSSEProtocol.reset() }

    struct MockWeatherTool: Tool {
      let name = "get_weather"
      let description = "Get the weather for a location"

      @Generable
      struct Arguments {
        var location: String
      }

      func call(arguments: Arguments) async throws -> String {
        "Sunny in \(arguments.location)"
      }
    }

    // A completed `reasoning` output item, as sent in `response.output_item.done`.
    private func reasoningDone(
      id: String,
      encrypted: String?,
      summary: [String] = []
    ) -> (type: String, payload: [String: Any]) {
      var item: [String: Any] = [
        "type": "reasoning",
        "id": id,
        "summary": summary.map { ["type": "summary_text", "text": $0] }
      ]
      if let encrypted { item["encrypted_content"] = encrypted }
      return ("response.output_item.done", ["output_index": 0, "item": item])
    }

    private var completed: (type: String, payload: [String: Any]) {
      ("response.completed", ["response": ["status": "completed", "usage": NSNull()]])
    }

    private func textDelta(_ text: String) -> (type: String, payload: [String: Any]) {
      (
        "response.output_text.delta",
        ["output_index": 1, "content_index": 0, "item_id": "msg_1", "delta": text]
      )
    }

    private func signature(of entry: Transcript.Reasoning) -> String? {
      entry.signature.flatMap { String(data: $0, encoding: .utf8) }
    }

    // MARK: - Request options

    @Test func `omits reasoning and include by default`() async throws {
      ResponsesMockSSEProtocol.handler = { _ in (200, ResponsesMockSSE.text("OK")) }

      let session = LanguageModelSession(model: makeResponsesMockModel())
      let _ = try await session.respond(to: "test")

      let body = try responsesRequestBody()
      #expect(body["reasoning"] == nil)
      #expect(body["include"] == nil)
    }

    @Test func `sends reasoning effort and summary when configured`() async throws {
      ResponsesMockSSEProtocol.handler = { _ in (200, ResponsesMockSSE.text("OK")) }

      let model = makeResponsesMockModel(reasoningEffort: "low", reasoningSummary: "auto")
      let session = LanguageModelSession(model: model)
      let _ = try await session.respond(to: "test")

      let body = try responsesRequestBody()
      let reasoning = try #require(body["reasoning"] as? [String: Any])
      #expect(reasoning["effort"] as? String == "low")
      #expect(reasoning["summary"] as? String == "auto")
    }

    @Test func `omits the unset half of the reasoning object`() async throws {
      ResponsesMockSSEProtocol.handler = { _ in (200, ResponsesMockSSE.text("OK")) }

      let session = LanguageModelSession(model: makeResponsesMockModel(reasoningEffort: "high"))
      let _ = try await session.respond(to: "test")

      let reasoning = try #require(try responsesRequestBody()["reasoning"] as? [String: Any])
      #expect(reasoning["effort"] as? String == "high")
      #expect(reasoning["summary"] == nil)
    }

    @Test func `requests encrypted reasoning when preserving reasoning`() async throws {
      ResponsesMockSSEProtocol.handler = { _ in (200, ResponsesMockSSE.text("OK")) }

      let session = LanguageModelSession(model: makeResponsesMockModel(preservesReasoning: true))
      let _ = try await session.respond(to: "test")

      let body = try responsesRequestBody()
      #expect(body["include"] as? [String] == ["reasoning.encrypted_content"])
      // Preserving reasoning does not by itself set an effort or summary mode.
      #expect(body["reasoning"] == nil)
      #expect(body["store"] as? Bool == false)
    }

    // MARK: - Capturing the signature

    @Test func `stores encrypted reasoning as the entry signature`() async throws {
      ResponsesMockSSEProtocol.handler = { _ in
        (
          200,
          ResponsesMockSSE.events([
            reasoningDone(id: "rs_1", encrypted: "ENCRYPTED-1"),
            textDelta("Done"),
            completed
          ])
        )
      }

      let session = LanguageModelSession(model: makeResponsesMockModel(preservesReasoning: true))
      let _ = try await session.respond(to: "test")

      let entries = session.transcript.compactMap(\.reasoning)
      #expect(entries.count == 1)
      #expect(entries.first?.id == "rs_1")
      #expect(entries.first.flatMap(signature(of:)) == "ENCRYPTED-1")
    }

    @Test func `keeps each reasoning item in its own entry`() async throws {
      ResponsesMockSSEProtocol.handler = { _ in
        (
          200,
          ResponsesMockSSE.events([
            (
              "response.reasoning_summary_text.delta",
              ["delta": "first", "item_id": "rs_1", "summary_index": 0]
            ),
            reasoningDone(id: "rs_1", encrypted: "ENC-A", summary: ["first"]),
            (
              "response.reasoning_summary_text.delta",
              ["delta": "second", "item_id": "rs_2", "summary_index": 0]
            ),
            reasoningDone(id: "rs_2", encrypted: "ENC-B", summary: ["second"]),
            textDelta("Done"),
            completed
          ])
        )
      }

      let session = LanguageModelSession(model: makeResponsesMockModel(preservesReasoning: true))
      let _ = try await session.respond(to: "test")

      let entries = session.transcript.compactMap(\.reasoning)
      #expect(entries.map(\.id) == ["rs_1", "rs_2"])
      #expect(entries.compactMap(signature(of:)) == ["ENC-A", "ENC-B"])
    }

    @Test func `creates no entry for a reasoning item with nothing to keep`() async throws {
      ResponsesMockSSEProtocol.handler = { _ in
        (
          200,
          ResponsesMockSSE.events([
            reasoningDone(id: "rs_1", encrypted: nil),
            textDelta("Done"),
            completed
          ])
        )
      }

      let session = LanguageModelSession(model: makeResponsesMockModel())
      let _ = try await session.respond(to: "test")

      #expect(session.transcript.compactMap(\.reasoning).isEmpty)
    }

    // MARK: - Replaying

    @Test func `replays encrypted reasoning with its id on the next request`() async throws {
      var round = 0
      ResponsesMockSSEProtocol.handler = { _ in
        defer { round += 1 }
        if round == 0 {
          return (
            200,
            ResponsesMockSSE.events([
              reasoningDone(id: "rs_abc", encrypted: "ENCRYPTED-BLOB"),
              textDelta("First answer"),
              completed
            ])
          )
        }
        return (200, ResponsesMockSSE.text("Second answer"))
      }

      let session = LanguageModelSession(model: makeResponsesMockModel(preservesReasoning: true))
      let _ = try await session.respond(to: "First question")
      let _ = try await session.respond(to: "Follow up")

      let input = try #require(try responsesRequestBody()["input"] as? [[String: Any]])
      let item = try #require(input.first { $0["type"] as? String == "reasoning" })
      #expect(item["id"] as? String == "rs_abc")
      #expect(item["encrypted_content"] as? String == "ENCRYPTED-BLOB")
      #expect((item["summary"] as? [Any])?.isEmpty == true)
    }

    @Test func `replays reasoning before the tool call across a tool step`() async throws {
      let firstResponse = ResponsesMockSSE.events([
        reasoningDone(id: "rs_1", encrypted: "ENC-TOOL-STEP"),
        (
          "response.output_item.added",
          [
            "output_index": 1,
            "item": [
              "type": "function_call", "id": "fc_1", "call_id": "call_1",
              "name": "get_weather", "arguments": "", "status": "in_progress"
            ]
          ]
        ),
        (
          "response.function_call_arguments.delta",
          ["output_index": 1, "item_id": "fc_1", "delta": #"{"location":"NYC"}"#]
        ),
        (
          "response.output_item.done",
          [
            "output_index": 1,
            "item": [
              "type": "function_call", "id": "fc_1", "call_id": "call_1",
              "name": "get_weather", "arguments": #"{"location":"NYC"}"#
            ]
          ]
        ),
        completed
      ])
      ResponsesMockSSEProtocol.handler = ResponsesMockSSE.toolCallThenText(
        toolCallData: firstResponse,
        textResponse: "It is sunny"
      )

      let session = LanguageModelSession(
        model: makeResponsesMockModel(preservesReasoning: true),
        tools: [MockWeatherTool()]
      )
      let _ = try await session.respond(to: "Weather in NYC?")

      // The request that carried the tool's output must replay the reasoning
      // item first, then the call it led to, then the output.
      let input = try #require(try responsesRequestBody()["input"] as? [[String: Any]])
      let types = input.compactMap { $0["type"] as? String }
      let reasoningIndex = try #require(types.firstIndex(of: "reasoning"))
      let callIndex = try #require(types.firstIndex(of: "function_call"))
      let outputIndex = try #require(types.firstIndex(of: "function_call_output"))
      #expect(reasoningIndex < callIndex)
      #expect(callIndex < outputIndex)
      #expect(input[reasoningIndex]["id"] as? String == "rs_1")
      #expect(input[reasoningIndex]["encrypted_content"] as? String == "ENC-TOOL-STEP")
    }

    @Test func `replays summary-only reasoning without an id`() async throws {
      // Reasoning that arrived without encrypted content (the option was off)
      // still replays its summary as context, as before.
      var round = 0
      ResponsesMockSSEProtocol.handler = { _ in
        defer { round += 1 }
        if round == 0 {
          return (
            200,
            ResponsesMockSSE.reasoningAndText(
              reasoningChunks: ["Weighing options"],
              textChunks: ["First answer"]
            )
          )
        }
        return (200, ResponsesMockSSE.text("Second answer"))
      }

      let session = LanguageModelSession(model: makeResponsesMockModel())
      let _ = try await session.respond(to: "First question")
      let _ = try await session.respond(to: "Follow up")

      let input = try #require(try responsesRequestBody()["input"] as? [[String: Any]])
      let item = try #require(input.first { $0["type"] as? String == "reasoning" })
      #expect(item["encrypted_content"] == nil)
      #expect(item["id"] == nil)
    }

    @Test func `does not replay empty reasoning`() async throws {
      var round = 0
      ResponsesMockSSEProtocol.handler = { _ in
        defer { round += 1 }
        if round == 0 {
          return (
            200,
            ResponsesMockSSE.events([
              reasoningDone(id: "rs_1", encrypted: nil),
              textDelta("First answer"),
              completed
            ])
          )
        }
        return (200, ResponsesMockSSE.text("Second answer"))
      }

      let session = LanguageModelSession(model: makeResponsesMockModel())
      let _ = try await session.respond(to: "First question")
      let _ = try await session.respond(to: "Follow up")

      let input = try #require(try responsesRequestBody()["input"] as? [[String: Any]])
      #expect(!input.contains { $0["type"] as? String == "reasoning" })
    }
  }
}
#endif
