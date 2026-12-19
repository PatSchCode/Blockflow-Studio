'use client'

import Link from 'next/link'

import { SETTINGS_KEYS_HREF } from '@/components/credits-panel'

import { CustomServer } from './custom-server'
import { LocalServers } from './local-servers'
import { SettingsHelp, SettingsLoadError, SettingsSection } from './settings-ui'
import { useCredentials } from './use-credentials'

/** Settings → Prompt Writer: the local LLM servers and the custom server. The
 * OpenRouter key is entered once, in API keys, and runs generation too. */
export function PromptWriterSection() {
  const { resource: load, retry, update } = useCredentials()
  return (
    <SettingsSection
      title="Prompt Writer"
      help="Connect an LLM to turn short ideas into full prompts. You don't need one to generate."
    >
      <SettingsHelp>
        OpenRouter uses the OpenRouter key from{' '}
        <Link href={SETTINGS_KEYS_HREF} className="text-link hover:underline">API keys</Link>.
      </SettingsHelp>
      {load.kind === 'error' && (
        <SettingsLoadError title="Could not load the API keys" message={load.message} onRetry={retry} />
      )}
      <LocalServers />
      <CustomServer
        keyStatus={load.kind === 'ready' ? load.data.custom_llm_api_key : null}
        keysFailed={load.kind === 'error'}
        onKeyStatusChange={update}
      />
    </SettingsSection>
  )
}
