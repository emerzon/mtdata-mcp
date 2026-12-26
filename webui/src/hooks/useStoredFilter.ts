import { useMemo } from 'react'
import { useQuery } from '@tanstack/react-query'
import { getErrorMessage } from '../api/client'
import { denoiseMethodsQuery } from '../api/queries'
import { denoiseNeedsMetadata, ensureChartDenoiseCausality } from '../lib/denoiseSpec'
import type { DenoiseSpecUI } from '../types'

/** A filter that the browser has kept. Old ones lack a mode, without which the server refuses some of them. */
export function useStoredFilter(stored: DenoiseSpecUI | undefined) {
  const { data, error, refetch } = useQuery({ ...denoiseMethodsQuery, enabled: denoiseNeedsMetadata(stored) })
  const filter = useMemo(() => ensureChartDenoiseCausality(stored, data?.methods), [data, stored])
  const isReady = !denoiseNeedsMetadata(filter)
  return {
    filter,
    isReady,
    problem: isReady
      ? null
      : error
        ? `Filters: ${getErrorMessage(error)}`
        : data ? `The server has no filter '${filter?.method}' any more. Choose another one.` : null,
    refetch,
  }
}
