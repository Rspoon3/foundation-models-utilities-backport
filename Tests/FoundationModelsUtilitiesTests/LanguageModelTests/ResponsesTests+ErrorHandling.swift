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
import Foundation
import FoundationModels
@testable import FoundationModelsUtilities
import Testing

extension ResponsesTests {
  @Suite struct ErrorHandling {
    init() { ResponsesMockSSEProtocol.reset() }

    @Test func `throws on HTTP error`() async throws {
      ResponsesMockSSEProtocol.handler = { _ in
        (429, Data("Rate limited".utf8))
      }

      let session = LanguageModelSession(model: makeResponsesMockModel())
      await #expect(throws: (any Error).self) {
        try await session.respond(to: "test")
      }
    }

    @Test func `throws on error event embedded in SSE stream`() async throws {
      ResponsesMockSSEProtocol.handler = { _ in
        (200, ResponsesMockSSE.apiError(message: "Rate limit exceeded"))
      }

      let session = LanguageModelSession(model: makeResponsesMockModel())
      await #expect(throws: (any Error).self) {
        try await session.respond(to: "test")
      }
    }

    @Test func `surfaces the server message in the error description`() async throws {
      ResponsesMockSSEProtocol.handler = { _ in
        (200, ResponsesMockSSE.apiError(message: "Rate limit exceeded"))
      }

      let session = LanguageModelSession(model: makeResponsesMockModel())
      do {
        _ = try await session.respond(to: "test")
        Issue.record("Expected the request to throw")
      } catch {
        #expect(error.localizedDescription.contains("Rate limit exceeded"))
      }
    }

    @Test func `includes code and param in the error description`() {
      let error = ResponsesLanguageModel.APIError(
        message: "Unsupported value",
        type: "invalid_request_error",
        param: "reasoning.effort",
        code: "unsupported_value"
      )
      #expect(
        error.localizedDescription
          == "Unsupported value (code: unsupported_value, param: reasoning.effort)"
      )
      #expect(ResponsesLanguageModel.APIError(message: "Only a message").localizedDescription == "Only a message")
    }

    @Test func `throws on response.failed event`() async throws {
      ResponsesMockSSEProtocol.handler = { _ in
        (200, ResponsesMockSSE.failed(message: "Model overloaded"))
      }

      let session = LanguageModelSession(model: makeResponsesMockModel())
      await #expect(throws: (any Error).self) {
        try await session.respond(to: "test")
      }
    }
  }
}
