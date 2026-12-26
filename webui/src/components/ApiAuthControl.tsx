import { useState, useSyncExternalStore } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { getApiTokenConfigured, subscribeApiToken } from '../api/client'
import { replaceApiToken } from '../lib/authSession'
import { Field } from './fields'
import { ToolbarMenu } from './ToolbarMenu'

/** The token of the server. It stays in the memory of this tab. */
export function ApiAuthControl() {
  const queryClient = useQueryClient()
  const [token, setToken] = useState('')
  const configured = useSyncExternalStore(subscribeApiToken, getApiTokenConfigured, getApiTokenConfigured)

  return (
    <ToolbarMenu
      name="Auth"
      button={configured ? 'Auth ✓' : 'Auth'}
      title={configured ? 'API token configured for this tab' : 'Configure API token'}
      active={configured}
      onClose={() => setToken('')}
    >
      {(close) => {
        const replace = (next: string) => {
          close()
          void replaceApiToken(queryClient, next)
        }
        return (
          <form
            className="space-y-3 p-3"
            onSubmit={(event) => {
              event.preventDefault()
              if (token.trim()) replace(token)
            }}
          >
            <Field label="API token" note="WEBAPI_AUTH_TOKEN of the server. It is gone when this tab reloads.">
              {(control) => (
                <input
                  {...control}
                  type="password"
                  autoComplete="off"
                  value={token}
                  onChange={(event) => setToken(event.target.value)}
                />
              )}
            </Field>
            <div className="flex justify-end gap-2">
              {configured && (
                <button type="button" className="btn bg-slate-600 hover:bg-slate-500" onClick={() => replace('')}>
                  Clear
                </button>
              )}
              <button type="submit" className="btn" disabled={!token.trim()}>
                Apply
              </button>
            </div>
          </form>
        )
      }}
    </ToolbarMenu>
  )
}
