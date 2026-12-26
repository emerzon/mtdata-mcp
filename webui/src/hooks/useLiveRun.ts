import { useEffect, useRef } from 'react'
import { hashKey, useMutation, useQueryClient } from '@tanstack/react-query'
import { invokeLive, type LiveOutcome } from '../api/client'

/** A request that changes orders or positions. */
export type LiveRequest = { tool: string; args: Record<string, unknown> }

/** A name for one request. crypto.randomUUID is missing if the page comes over plain HTTP from another computer. */
function newKey(): string {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, '0')).join('')
}

const LIVE = ['live-run']

/**
 * Sends requests that trade, one at a time. The request and what became of it stay until the user has seen them,
 * whatever happens to the panel that they came from.
 */
export function useLiveRun() {
  const queryClient = useQueryClient()
  /** The keys of requests that may have been carried out. With the same key, the server never trades twice. */
  const unclearKeys = useRef(new Map<string, string>())
  const { mutate, reset, variables, data } = useMutation({
    mutationKey: LIVE,
    mutationFn: async (request: LiveRequest): Promise<LiveOutcome> => {
      const content = hashKey([request]) // the same in whatever order the fields were filled in
      const earlier = unclearKeys.current.get(content)
      const key = earlier ?? newKey()
      unclearKeys.current.set(content, key)
      const outcome = await invokeLive(request.tool, request.args, key)
      // A refusal is about this attempt. The earlier one can still be running, for example.
      const kind = earlier && outcome.kind === 'refused' ? 'unclear' : outcome.kind
      if (kind !== 'unclear') unclearKeys.current.delete(content)
      return { ...outcome, kind }
    },
    retry: false,
    networkMode: 'always', // An order must not wait until the network returns.
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: ['exposure'] })
      void queryClient.invalidateQueries({ queryKey: ['session-strip'] })
    },
  })
  useEffect(() => {
    if (!variables) return
    // A reload would forget the request and its key, so the browser asks first.
    const askFirst = (event: BeforeUnloadEvent) => event.preventDefault()
    window.addEventListener('beforeunload', askFirst)
    return () => window.removeEventListener('beforeunload', askFirst)
  }, [variables])
  return {
    request: variables,
    outcome: data,
    send: (request: LiveRequest) => {
      if (!queryClient.isMutating({ mutationKey: LIVE })) mutate(request)
    },
    /** The user has seen the outcome. */
    dismiss: reset,
  }
}

export type LiveRun = ReturnType<typeof useLiveRun>
