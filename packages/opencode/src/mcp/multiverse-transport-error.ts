const marker = Symbol("multiverse.mcp.transport.failure")

type TransportCategory = "aborted" | "connection" | "protocol" | "timeout" | "unknown"

export type MultiVerseMCPTransportDiagnostic = {
  version: 2
  outcome: "rejected"
  category: TransportCategory
  cause?: string
  code?: string
  status?: number
}

const safeToken = (value: unknown) => {
  if (typeof value !== "string" && typeof value !== "number") return
  const token = String(value)
  return /^[A-Za-z0-9_.:/@+-]{1,160}$/.test(token) ? token : undefined
}

const causeName = (input: unknown) => {
  if (input instanceof Error) return safeToken(input.name)
  if (typeof input !== "object" || input === null || !("name" in input)) return
  return safeToken(input.name)
}

const errorCode = (input: unknown) => {
  if (typeof input !== "object" || input === null || !("code" in input)) return
  return safeToken(input.code)
}

const httpStatus = (input: unknown) => {
  if (typeof input !== "object" || input === null) return
  const value = "status" in input ? input.status : "statusCode" in input ? input.statusCode : undefined
  return typeof value === "number" && Number.isInteger(value) && value >= 100 && value <= 599 ? value : undefined
}

const classify = (name: string | undefined, code: string | undefined): TransportCategory => {
  const normalizedName = name?.toLowerCase()
  const normalizedCode = code?.toUpperCase()
  if (normalizedName === "aborterror" || normalizedCode === "ABORT_ERR") return "aborted"
  if (
    normalizedName?.includes("timeout") ||
    normalizedCode === "ETIMEDOUT" ||
    normalizedCode === "UND_ERR_CONNECT_TIMEOUT" ||
    normalizedCode === "UND_ERR_HEADERS_TIMEOUT" ||
    normalizedCode === "-32001"
  )
    return "timeout"
  if (
    normalizedCode === "ECONNREFUSED" ||
    normalizedCode === "ECONNRESET" ||
    normalizedCode === "EPIPE" ||
    normalizedCode === "ENETUNREACH" ||
    normalizedCode === "EHOSTUNREACH" ||
    normalizedCode === "UND_ERR_SOCKET"
  )
    return "connection"
  if (normalizedName === "mcperror" || (code !== undefined && /^-?\d+$/.test(code))) return "protocol"
  return "unknown"
}

const inspectCause = (input: unknown) => {
  const seen = new Set<object>()
  let current = input
  for (let depth = 0; depth < 8; depth++) {
    if (typeof current !== "object" || current === null || seen.has(current)) break
    seen.add(current)
    if (!(current instanceof MultiVerseMCPTransportError)) {
      const cause = causeName(current)
      const code = errorCode(current)
      const status = httpStatus(current)
      return { category: classify(cause, code), cause, code, status }
    }
    current = "cause" in current ? current.cause : undefined
  }
  return { category: "unknown" as const }
}

export class MultiVerseMCPTransportError extends Error {
  readonly [marker] = true

  constructor(cause: unknown) {
    super("MCP transport request failed", { cause })
    this.name = "MultiVerseMCPTransportError"
  }
}

export function multiVerseMCPTransportDiagnostic(input: unknown): MultiVerseMCPTransportDiagnostic | undefined {
  const seen = new Set<object>()
  let current = input
  for (let depth = 0; depth < 8; depth++) {
    if (current instanceof MultiVerseMCPTransportError && current[marker] === true) {
      const detail = inspectCause(current)
      return {
        version: 2,
        outcome: "rejected",
        category: detail.category,
        ...(detail.cause ? { cause: detail.cause } : {}),
        ...(detail.code ? { code: detail.code } : {}),
        ...(detail.status ? { status: detail.status } : {}),
      }
    }
    if (typeof current !== "object" || current === null || seen.has(current)) return
    seen.add(current)
    current = "cause" in current ? current.cause : undefined
  }
}
