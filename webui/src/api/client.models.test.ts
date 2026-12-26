import { describe, expect, it, vi, beforeEach } from 'vitest'

const getMock = vi.fn()

vi.mock('axios', () => {
  const instance = {
    get: (...args: unknown[]) => getMock(...args),
    post: vi.fn(),
    interceptors: { request: { use: vi.fn() }, response: { use: vi.fn() } },
  }
  return {
    default: {
      create: () => instance,
      isAxiosError: (error: unknown) => Boolean(error && typeof error === 'object' && (error as { isAxiosError?: boolean }).isAxiosError),
    },
  }
})

describe('getModels and the method catalogs', () => {
  beforeEach(() => {
    getMock.mockReset()
    vi.resetModules()
  })

  it('returns timeframe names and durations together for query consumers', async () => {
    getMock.mockResolvedValueOnce({ data: { timeframes: ['CUSTOM'], seconds: { CUSTOM: 1800 } } })
    const { getTimeframes } = await import('./client')
    expect(await getTimeframes()).toEqual({ timeframes: ['CUSTOM'], seconds: { CUSTOM: 1800 } })
    expect(getMock).toHaveBeenCalledWith('timeframes')
  })

  it('getModels rejects a malformed models response', async () => {
    getMock.mockResolvedValueOnce({ data: { success: true } })
    const { getModels } = await import('./client')
    await expect(getModels('theta')).rejects.toThrow(
      'Models response omitted the required models collection'
    )
    expect(getMock).toHaveBeenCalled()
    const [path, config] = getMock.mock.calls[0]
    expect(String(path)).toBe('models')
    expect(config?.params).toEqual({ method: 'theta' })
  })

  it('getModels preserves models list, count, and detail level', async () => {
    getMock.mockResolvedValueOnce({
      data: {
        models: [{ model_id: 'm1', method: 'theta' }],
        count: 1,
        detail_level: 'compact',
      },
    })
    const { getModels } = await import('./client')
    const result = await getModels()
    expect(result.models).toHaveLength(1)
    expect(result.count).toBe(1)
    expect(result.detail_level).toBe('compact')
  })

  it('method clients reject missing method collections', async () => {
    getMock.mockResolvedValue({ data: { success: true } })
    const {
      getMethods,
      getVolatilityMethods,
      getDenoiseMethods,
    } = await import('./client')

    await expect(getMethods()).rejects.toThrow('required methods collection')
    await expect(getVolatilityMethods()).rejects.toThrow('required methods collection')
    await expect(getDenoiseMethods()).rejects.toThrow('required methods collection')
  })
})
