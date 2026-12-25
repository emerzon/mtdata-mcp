import { queryOptions } from '@tanstack/react-query'
import { getDenoiseMethods, getSessionStrip, getTimeframes } from './client'

export const timeframeCatalogQuery = queryOptions({
  queryKey: ['timeframes'],
  queryFn: getTimeframes,
})

export const denoiseMethodsQuery = queryOptions({
  queryKey: ['denoise_methods'],
  queryFn: getDenoiseMethods,
})

/** The account, and whether the market of the symbol is open. */
export const sessionStripQuery = (symbol: string) => queryOptions({
  queryKey: ['session-strip', symbol],
  queryFn: () => getSessionStrip(symbol || undefined),
})
