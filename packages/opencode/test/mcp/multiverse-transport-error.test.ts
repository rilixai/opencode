import { describe, expect, test } from "bun:test"
import {
  MultiVerseMCPTransportError,
  multiVerseMCPTransportDiagnostic,
} from "../../src/mcp/multiverse-transport-error"

describe("MultiVerse MCP transport diagnostics", () => {
  test.each([
    [Object.assign(new Error("private"), { name: "TimeoutError" }), "timeout", "TimeoutError", undefined],
    [Object.assign(new Error("private"), { code: "ECONNRESET" }), "connection", "Error", "ECONNRESET"],
    [Object.assign(new Error("private"), { name: "McpError", code: -32603 }), "protocol", "McpError", "-32603"],
    [new Error("private"), "unknown", "Error", undefined],
  ])("classifies rejected callTool causes without retaining messages", (cause, category, name, code) => {
    expect(multiVerseMCPTransportDiagnostic(new MultiVerseMCPTransportError(cause))).toEqual({
      version: 2,
      outcome: "rejected",
      category,
      cause: name,
      ...(code ? { code } : {}),
    })
  })

  test("ignores errors that did not cross the callTool rejection boundary", () => {
    expect(multiVerseMCPTransportDiagnostic(new Error("ordinary tool error"))).toBeUndefined()
  })
})
