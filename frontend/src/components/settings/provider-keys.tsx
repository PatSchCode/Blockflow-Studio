import { ExternalLink } from '@/components/external-link'
import { PROVIDER_REFERRALS } from '@/lib/provider-referrals'
import type { CredentialName, KeyProvider } from '@/lib/settings/client'

/** Display metadata for the BYOK providers, shared by Settings and onboarding. */
export type ProviderKeySpec = {
  provider: KeyProvider
  credential: CredentialName
  label: string
  /** One line under the row's status, for a key that does more than generate. */
  note?: string
  /** The key also runs the Prompt Writer: refresh its providers when it changes. */
  promptWriter?: boolean
}

export const PROVIDER_KEY_SPECS: readonly ProviderKeySpec[] = [
  { provider: 'kie', credential: 'kie_api_key', label: 'Kie' },
  { provider: 'piapi', credential: 'piapi_api_key', label: 'PiAPI' },
  {
    provider: 'openrouter',
    credential: 'openrouter_api_key',
    label: 'OpenRouter',
    note: 'Also used by the Prompt Writer.',
    promptWriter: true,
  },
] as const

export function providerLabel(provider: KeyProvider): string {
  return PROVIDER_KEY_SPECS.find((s) => s.provider === provider)?.label ?? provider
}

/** "Get a Kie API key" link to the provider's sign-up page. Renders nothing
 * when `lib/provider-referrals.ts` has no URL for the provider. */
export function ProviderSignUpLink({ provider, className }: { provider: KeyProvider; className?: string }) {
  const href = (PROVIDER_REFERRALS as Partial<Record<KeyProvider, string>>)[provider]
  if (!href) return null
  return (
    <ExternalLink href={href} className={className}>
      Get {/^[AEIOU]/.test(providerLabel(provider)) ? 'an' : 'a'} {providerLabel(provider)} API key
    </ExternalLink>
  )
}
