import { describe, expect, it, vi, beforeEach } from 'vitest'

const getMock = vi.fn()
const postMock = vi.fn()

vi.mock('axios', () => {
  const instance = {
    get: (...args: unknown[]) => getMock(...args),
    post: (...args: unknown[]) => postMock(...args),
    interceptors: { request: { use: vi.fn() }, response: { use: vi.fn() } },
  }
  return {
    default: {
      create: () => instance,
      isAxiosError: () => false,
    },
  }
})

describe('tools client adapters', () => {
  beforeEach(() => {
    getMock.mockReset()
    postMock.mockReset()
    vi.resetModules()
  })

  it('listTools normalizes missing tools array and hits tools', async () => {
    getMock.mockResolvedValueOnce({
      data: { success: true, detail_level: 'compact' },
    })
    const { listTools, TOOL_CATALOG_INDEX_LIMIT } = await import('./client')
    const result = await listTools({ search: 'regime' })
    expect(String(getMock.mock.calls[0][0])).toBe('tools')
    expect(getMock.mock.calls[0][1]?.params?.search).toBe('regime')
    expect(getMock.mock.calls[0][1]?.params?.detail).toBe('compact')
    expect(getMock.mock.calls[0][1]?.params?.limit).toBe(TOOL_CATALOG_INDEX_LIMIT)
    expect(result.tools).toEqual([])
    expect(result.count).toBe(0)
    expect(result.detail_level).toBe('compact')
  })

  it('getTool returns the named tool collection', async () => {
    getMock.mockResolvedValueOnce({
      data: {
        success: true,
        detail_level: 'compact',
        tool: { name: 'tools_list', surface: 'dedicated_ui' },
      },
    })
    const { getTool } = await import('./client')
    const result = await getTool('tools_list')
    expect(String(getMock.mock.calls[0][0])).toBe('tools/tools_list')
    expect(result.tool).toEqual({ name: 'tools_list', surface: 'dedicated_ui' })
    expect(result.detail_level).toBe('compact')
  })

  it('getTool fails when the required tool collection is omitted', async () => {
    getMock.mockResolvedValueOnce({ data: { success: true } })
    const { getTool } = await import('./client')
    await expect(getTool('tools_list')).rejects.toThrow(/omitted the required tool collection/)
  })

  it('getTool fails when the tool collection is not a named entry', async () => {
    getMock.mockResolvedValueOnce({ data: { success: true, tool: {} } })
    const { getTool } = await import('./client')
    await expect(getTool('tools_list')).rejects.toThrow(/omitted the required tool collection/)
  })

  it('invokeTool posts arguments and confirm flag', async () => {
    postMock.mockResolvedValueOnce({
      data: { success: true, tool: 'tools_list', result: { count: 1 } },
    })
    const { invokeTool } = await import('./client')
    const result = await invokeTool('tools_list', {
      arguments: { limit: 1 },
      confirm: false,
    })
    expect(String(postMock.mock.calls[0][0])).toBe('tools/tools_list/invoke')
    expect(postMock.mock.calls[0][1]).toEqual({
      arguments: { limit: 1 },
      confirm: false,
    })
    expect(result.success).toBe(true)
  })

  it('finds the error of a live order that is answered with HTTP 200', async () => {
    const { toolRunError } = await import('./client')
    const error = 'Order was executed, but TP/SL protection could not be verified.'
    const result = { success: false, error, execution_status: 'complete' }
    expect(toolRunError({ success: false, tool: 'trade_place', result })).toBe(error)
    expect(toolRunError({ success: true, tool: 'trade_place', result: { success: true } })).toBeNull()
  })
})
