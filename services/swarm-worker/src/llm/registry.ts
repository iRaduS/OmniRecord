/**
 * Builds one provider per declared backend and resolves roles to (provider, model).
 * Which backend answers a role is configuration: LLM_ROLE_* in env, overridable per event
 * through swarm_config.roles. Never code.
 */
import type { SwarmConfig } from '@omnirecord/contracts';
import { parseRoleTarget, type LlmBackend, type RoleTarget } from './backends';
import { FakeProvider } from './fake';
import { OpenAiCompatibleProvider, type OpenAiCompatibleDeps } from './openai-compatible';
import type { LlmProvider, LlmRequest, LlmResult, LlmRole } from './types';

export const LLM_ROLES: readonly LlmRole[] = ['vision', 'editor', 'persona'];

/** A role bound to its backend and model. */
export interface RoleClient {
  role: LlmRole;
  target: RoleTarget;
  provider: LlmProvider;
  complete(request: Omit<LlmRequest, 'role' | 'model'>): Promise<LlmResult>;
}

export interface RegistryOptions {
  /** Where apiKeyEnv is looked up. */
  env?: Readonly<Record<string, string | undefined>>;
  openAi?: OpenAiCompatibleDeps;
}

export class LlmRegistry {
  private readonly providers = new Map<string, LlmProvider>();
  private readonly byId: Map<string, LlmBackend>;

  constructor(
    backends: readonly LlmBackend[],
    private readonly defaults: Readonly<Record<LlmRole, string>>,
    private readonly options: RegistryOptions = {},
  ) {
    this.byId = new Map(backends.map((b) => [b.id, b]));
  }

  static fromEnv(
    env: {
      LLM_BACKENDS: LlmBackend[];
      LLM_ROLE_VISION: string;
      LLM_ROLE_EDITOR: string;
      LLM_ROLE_PERSONA: string;
    },
    options: RegistryOptions = { env: process.env },
  ): LlmRegistry {
    return new LlmRegistry(
      env.LLM_BACKENDS,
      { vision: env.LLM_ROLE_VISION, editor: env.LLM_ROLE_EDITOR, persona: env.LLM_ROLE_PERSONA },
      options,
    );
  }

  /** Providers are created on first use and shared, so a backend's concurrency cap is global. */
  provider(backendId: string): LlmProvider {
    const existing = this.providers.get(backendId);
    if (existing) return existing;
    const backend = this.byId.get(backendId);
    if (!backend) throw new Error(`unknown LLM backend "${backendId}"`);
    const provider = this.create(backend);
    this.providers.set(backendId, provider);
    return provider;
  }

  /** The client for a role: the event's override when it has one, else the env default. */
  role(role: LlmRole, roles: SwarmConfig['roles'] = {}): RoleClient {
    const target = parseRoleTarget(roles[role] ?? this.defaults[role]);
    const provider = this.provider(target.backendId);
    return {
      role,
      target,
      provider,
      complete: (request) => provider.complete({ ...request, role, model: target.model }),
    };
  }

  private create(backend: LlmBackend): LlmProvider {
    switch (backend.kind) {
      case 'fake':
        return new FakeProvider(backend);
      case 'openai-compatible': {
        let apiKey = backend.apiKey;
        if (!apiKey && backend.apiKeyEnv) {
          apiKey = this.options.env?.[backend.apiKeyEnv];
          if (!apiKey) {
            throw new Error(`backend "${backend.id}" needs ${backend.apiKeyEnv}, which is empty`);
          }
        }
        return new OpenAiCompatibleProvider({ ...backend, apiKey }, this.options.openAi);
      }
      case 'anthropic':
        throw new Error(
          `backend "${backend.id}": the anthropic adapter is not implemented yet; ` +
            'point the role at an openai-compatible or fake backend',
        );
    }
  }
}
