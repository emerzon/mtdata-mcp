import { useRef } from 'react'
import { useMutation, useQueryClient } from '@tanstack/react-query'
import { invokeLive } from '../api/client'

/** A request that changes orders or positions. */
export type LiveRequest = { tool: string; args: Record<string, unknown> }

/** A name for one request. crypto.randomUUID is missing if the page comes over plain HTTP from another computer. */
function newKey(): string {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, '0')).join('')
}

/**
 * Sends requests that trade, one at a time. The request and what became of it stay until the user has seen them,
 * whatever happens to the panel that they came from.
 */
export function useLiveRun() {
  const queryClient = useQueryClient()
  const unanswered = useRef<{ content: string; key: string } | null>(null)
  const { mutate, reset, variables, data } = useMutation({
    mutationFn: async (request: LiveRequest) => {
      const content = JSON.stringify(request)
      // With the key of a request that may have arrived, the server never trades twice.
      const key = unanswered.current?.content === content ? unanswered.current.key : newKey()
      unanswered.current = { content, key }
      const outcome = await invokeLive(request.tool, request.args, key)
      if (outcome.kind !== 'unclear') unanswered.current = null
      return outcome
    },
    retry: false,
    networkMode: 'always', // An order must not wait until the network returns.
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: ['exposure'] })
      void queryClient.invalidateQueries({ queryKey: ['session-strip'] })
    },
  })
  return {
    request: variables,
    outcome: data,
    send: (request: LiveRequest) => mutate(request),
    /** The user has seen the outcome. */
    dismiss: reset,
  }
}

export type LiveRun = ReturnType<typeof useLiveRun>
