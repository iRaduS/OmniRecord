/**
 * The one interface every LLM call in the swarm goes through
 * (docs/contracts/llm-providers.md §1). Adapters: openai-compatible, anthropic, fake.
 */
export type LlmRole = 'vision' | 'editor' | 'persona';

export type LlmContent =
  | { type: 'text'; text: string }
  | { type: 'image'; mime: 'image/jpeg' | 'image/png'; data: string };

export interface LlmRequest {
  role: LlmRole;
  system: string;
  content: LlmContent[];
  schema?: { name: string; jsonSchema: Record<string, unknown> };
  maxTokens: number;
  effort?: 'low' | 'medium' | 'high';
  timeoutMs: number;
}

export interface LlmResult {
  text: string;
  model: string;
  backendId: string;
  usage?: { inputTokens?: number; outputTokens?: number };
  latencyMs: number;
}

export interface LlmProvider {
  readonly id: string;
  readonly capabilities: { images: boolean; structuredOutput: 'native' | 'prompt' };
  complete(request: LlmRequest): Promise<LlmResult>;
}
