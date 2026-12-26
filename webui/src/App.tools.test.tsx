// @vitest-environment jsdom
import { screen, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { answers } from './test/answers'
import { Failure, sentTo } from './test/page'
import { openWorkspace } from './test/workspace'

vi.mock('./components/OHLCChart')

const { tool_details } = answers
const OMITTED = { name: 'wait_event', surface: 'intentional_omit', safety: { omit_rationale: 'It would block the server.' }, input_schema: {} }
const CANCEL = { name: 'forecast_task_cancel', safety: { requires_confirmation: true }, input_schema: { properties: { task_id: { type: 'string' } }, required: ['task_id'] } }

/** The page with a daily chart and the form of one tool. */
async function openTool(name: string, changes: Parameters<typeof openWorkspace>[0] = {}) {
  const page = await openWorkspace({
    tools: { tools: [...Object.keys(tool_details), 'wait_event', 'forecast_task_cancel'].map((tool) => ({ name: tool, category: 'made_up' })) },
    ...Object.fromEntries(Object.entries(tool_details).map(([tool, detail]) => [`tools/${tool}`, detail])),
    'tools/wait_event': { tool: OMITTED },
    'tools/forecast_task_cancel': { tool: CANCEL },
    [`tools/${name}/invoke`]: { success: true, result: { success: true, note: 'It ran.' } },
    ...changes,
  })
  await page.choose('Timeframe', 'D1')
  await page.press('Tools')
  await page.user.click(await screen.findByRole('button', { name: `${name} made up` }))
  await screen.findByRole('heading', { name })
  const run = () => page.press('Run tool')
  const button = () => screen.getByRole<HTMLButtonElement>('button', { name: 'Run tool' })
  return { ...page, run, button, requests: () => sentTo(page.sent, `tools/${name}/invoke`) }
}

describe('the form of a tool', () => {
  it('starts with the chart, and sends only what the user has entered besides', async () => {
    const { choose, fill, run, requests } = await openTool('support_resistance_levels')
    expect(screen.getByLabelText<HTMLSelectElement>('timeframe').value).toBe('D1')
    await fill('min_touches', '3')
    await run()
    expect(await screen.findByText(/It ran\./)).toBeTruthy()
    await choose('timeframe', 'auto')
    expect(screen.queryByText(/It ran\./)).toBeNull() // it was for D1
    await run()
    await waitFor(() => expect(requests().map((request) => request.arguments)).toEqual([
      { symbol: 'EURUSD', timeframe: 'D1', min_touches: 3 },
      { symbol: 'EURUSD', timeframe: 'auto', min_touches: 3 },
    ]))
  })

  it('leaves the daily pivots daily', async () => {
    await openTool('pivot_compute_points', { 'tools/pivot_compute_points': tool_details.pivot_compute_points })
    expect(screen.getByLabelText<HTMLSelectElement>('timeframe').value).toBe('')
    expect(screen.getByRole('option', { name: 'D1 (default)' })).toBeTruthy()
  })

  it('offers choices and says what does not fit, before anything is sent', async () => {
    const { fill, choose, button } = await openTool('forecast_generate')
    await choose('quantity', 'return')
    await choose('async_mode', 'true')
    await fill('horizon', '0')
    expect(screen.getByText('At least 1.')).toBeTruthy()
    expect(button().disabled).toBe(true)
    await fill('horizon', '12')
    expect(button().disabled).toBe(false)
  })

  it('shows why the server refused', async () => {
    const { run } = await openTool('forecast_generate', {
      'tools/forecast_generate/invoke': new Failure(400, { success: false, error: 'No history for EURUSD.' }),
    })
    await run()
    expect((await screen.findByRole('alert')).textContent).toBe('No history for EURUSD.')
  })

  it('asks before it changes something that the server keeps', async () => {
    const { fill, button, run, user, requests } = await openTool('forecast_task_cancel')
    expect(screen.getByText('Required.')).toBeTruthy()
    await fill('task_id *', 'task-1')
    expect(button().disabled).toBe(true)
    await user.click(screen.getByRole('checkbox', { name: /^This changes what the server has stored/ }))
    await run()
    await waitFor(() => expect(requests()).toEqual([{ arguments: { task_id: 'task-1' }, confirm: true }]))
  })

  it('says why a tool is missing here', async () => {
    const { button } = await openTool('wait_event')
    expect(screen.getByRole('note').textContent).toBe('Not available on this page. It would block the server.')
    expect(button().disabled).toBe(true)
  })
})
