// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, renderHook, screen, waitFor, within } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { useLiveRun } from './hooks/useLiveRun'
import { answers } from './test/answers'
import { Failure, sentTo, serve, type SentRequest } from './test/page'
import { API, openWorkspace } from './test/workspace'

vi.mock('./components/OHLCChart')

const INVOKE = 'tools/trade_place/invoke'
type Reply = () => unknown

/** The order form with a buy order. `replies` answer the live requests, one after the other. */
async function openOrderForm(...replies: Reply[]) {
  const isLive = (request: SentRequest) => (request.params.arguments as { dry_run: boolean }).dry_run === false
  const page = await openWorkspace({
    tools: { tools: [{ name: 'trade_place', category: 'trading' }, { name: 'trade_get_open', category: 'trading' }] },
    'tools/trade_place': answers.tool_details.trade_place,
    'tools/trade_get_open': { tool: { name: 'trade_get_open', input_schema: { properties: {} } } },
    [INVOKE]: (request: SentRequest) => (isLive(request) ? replies.shift()!() : answers.order_preview),
  })
  const { user } = page
  const set = async (label: string, value: string) => {
    const field = screen.getByLabelText<HTMLInputElement>(label)
    if (field.tagName === 'SELECT') return void await user.selectOptions(field, value)
    await user.clear(field)
    await user.type(field, value)
  }
  const press = (name: string) => user.click(screen.getByRole('button', { name }))
  const button = (name: string) => screen.getByRole<HTMLButtonElement>('button', { name })
  const confirm = () => user.click(screen.getByRole('checkbox', { name: /I want that/ }))
  const preview = async () => {
    await set('dry_run', 'true')
    await press('Preview')
    await screen.findByText(/"would_send_order": false/)
  }
  const sendLive = async () => {
    await preview()
    await set('dry_run', 'false')
    await confirm()
    await press('Send live')
  }
  await press('Tools')
  await user.click(await screen.findByRole('button', { name: /^trade_place/ }))
  await screen.findByLabelText('volume *')
  await set('volume *', '0.1')
  await set('order_type *', 'BUY')
  await set('stop_loss', '1.09')
  const live = () => page.sent.filter((request) => request.path === INVOKE && isLive(request))
  return { ...page, set, press, button, confirm, preview, sendLive, live, keys: () => live().map((r) => r.headers['Idempotency-Key']) }
}

describe('a live order', () => {
  it('keeps its outcome on the page although the panel was closed, until the user has seen it', async () => {
    let answer = (_order: unknown) => {}
    const form = await openOrderForm(() => new Promise((resolve) => { answer = resolve }))
    await form.press('Close tools panel')
    await form.toggleLevel('Open exposure')
    await waitFor(() => expect(sentTo(form.sent, 'exposure')).toHaveLength(1))
    await form.press('Tools')
    await form.sendLive()
    await form.user.keyboard('{Escape}')
    expect(screen.getByText(/trade_place EURUSD BUY 0.1 was sent/)).toBeTruthy()

    answer(answers.order_filled)
    const notice = await screen.findByRole('alert')
    expect(notice.textContent).toContain('"ticket": 1001')
    await waitFor(() => expect(sentTo(form.sent, 'exposure')).toHaveLength(2))

    await form.press('Tools')
    expect(within(screen.getByRole('alert')).getByText('Done')).toBeTruthy()
    expect(screen.getByLabelText<HTMLInputElement>('dry_run').value).toBe('true')
    await form.press('I have seen this')
    expect(screen.queryByRole('alert')).toBeNull()
  })

  it('keeps its outcome on the page even if the rest breaks', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {}) // where React reports it
    const form = await openOrderForm(() => {
      serve({ ...API, exposure: { positions: 5 } })
      return answers.order_filled
    })
    await form.press('Close tools panel')
    await form.toggleLevel('Open exposure')
    await form.press('Tools')
    await form.sendLive()
    expect(await screen.findByText('This page cannot be shown.')).toBeTruthy()
    expect(screen.getByText('trade_place EURUSD BUY 0.1')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'I have seen this' })).toBeTruthy()
  })

  it('sends no second order before the outcome of the first was seen, and then only after another preview', async () => {
    const form = await openOrderForm(() => answers.order_filled, () => answers.order_filled)
    await form.sendLive()
    await screen.findByRole('alert')
    await form.preview()
    await form.set('dry_run', 'false')
    await form.confirm()
    expect(form.button('Send live').disabled).toBe(true)
    await form.press('I have seen this')
    await form.press('Send live')
    await waitFor(() => expect(form.live()).toHaveLength(2))
    const [first, second] = form.keys()
    expect(first).toMatch(/^[0-9a-f]{32}$/)
    expect(second).not.toBe(first)
  })

  it('says after a lost answer that it may have been carried out, and asks again with the same key', async () => {
    const lost = () => { throw new Error('Network Error') }
    const form = await openOrderForm(lost, () => answers.order_unclear, () => answers.order_repeated)
    await form.sendLive()
    const notice = await screen.findByRole('alert')
    expect(notice.textContent).toContain('It may have been carried out')
    expect(notice.textContent).toContain('Look at your open positions and orders first')
    await form.press('Ask again')
    await screen.findByText(/The outcome of the order is unknown/)
    await form.press('Ask again')
    expect((await screen.findByText(/^Not sent again/)).textContent).toContain('ticket 1001')
    const [first, ...others] = form.keys()
    expect(others).toEqual([first, first])
    expect(form.live().map((request) => request.params)).toEqual(Array(3).fill(form.live()[0].params))
  })

  it.each([
    ['the first request still runs', new Failure(409, answers.order_running), /has not ended: it is still running/],
    ['MT5 has lost the broker meanwhile', new Failure(503, { success: false, error: 'No connection to the broker.' }), /No connection/],
    ['the token is wrong', new Failure(401, { success: false, error: 'Missing or invalid API token' }), /invalid API token/],
  ])('does not take a refusal to say more for a refused order: %s', async (_name, refusal, reason) => {
    const lost = () => { throw new Error('Network Error') }
    const form = await openOrderForm(lost, () => refusal, () => answers.order_repeated)
    await form.sendLive()
    await screen.findByRole('alert')
    await form.press('Ask again')
    await screen.findByText(reason)
    expect(screen.getByRole('alert').textContent).toContain('It may have been carried out')
    await form.press('Ask again')
    await screen.findByText(/^Not sent again/)
    expect(new Set(form.keys()).size).toBe(1)
  })

  it('keeps the key of an unclear order for the same order, and never takes it for another one', async () => {
    const lost = () => new Failure(502, '<html>Bad gateway</html>')
    const form = await openOrderForm(lost, lost, () => answers.order_filled, () => answers.order_repeated)
    const sendAndConfirm = async (volume: string) => {
      await form.set('volume *', volume)
      await form.sendLive()
      await screen.findByRole('alert')
      await form.press('I have seen this')
    }
    for (const volume of ['0.1', '0.1', '0.2', '0.1']) await sendAndConfirm(volume)
    const [first, same, changed, later] = form.keys()
    expect(same).toBe(first)
    expect(changed).not.toBe(first)
    expect(later).toBe(first)
  })

  const renderLiveRun = () => {
    const client = new QueryClient()
    return renderHook(useLiveRun, {
      wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider>,
    }).result
  }

  it('goes out once, however fast a button is pressed', async () => {
    const sent = serve({ [INVOKE]: answers.order_filled })
    const run = renderLiveRun()
    const order = { tool: 'trade_place', args: { volume: 0.1 } }
    act(() => {
      run.current.send(order)
      run.current.send(order)
    })
    await waitFor(() => expect(run.current.outcome?.kind).toBe('done'))
    expect(sent).toHaveLength(1)
  })

  it('lets nobody reload the page by mistake before its outcome was seen', async () => {
    serve({ [INVOKE]: answers.order_filled })
    const run = renderLiveRun()
    const isAsked = () => !window.dispatchEvent(new Event('beforeunload', { cancelable: true }))
    expect(isAsked()).toBe(false)
    act(() => run.current.send({ tool: 'trade_place', args: {} }))
    await waitFor(() => expect(run.current.outcome?.kind).toBe('done'))
    expect(isAsked()).toBe(true)
    act(() => run.current.dismiss())
    await waitFor(() => expect(isAsked()).toBe(false))
  })

  it('is the same in whatever order its fields were filled in', async () => {
    const sent = serve({ [INVOKE]: answers.order_unclear })
    const run = renderLiveRun()
    for (const args of [{ symbol: 'EURUSD', volume: 0.1 }, { volume: 0.1, symbol: 'EURUSD' }]) {
      act(() => run.current.send({ tool: 'trade_place', args }))
      await waitFor(() => expect(run.current.outcome?.kind).toBe('unclear'))
      act(() => run.current.dismiss())
    }
    expect(sent).toHaveLength(2)
    expect(sent[1].headers['Idempotency-Key']).toBe(sent[0].headers['Idempotency-Key'])
  })

  it('tells a clear refusal from an unclear outcome', async () => {
    const form = await openOrderForm(() => new Failure(400, answers.order_refused))
    await form.sendLive()
    const notice = await screen.findByRole('alert')
    expect(notice.textContent).toContain('Refused. Nothing was carried out')
    expect(notice.textContent).toContain('The broker refused the order')
    expect(screen.queryByRole('button', { name: 'Ask again' })).toBeNull()
  })

  it('needs a preview of exactly these settings, and says to which account it goes', async () => {
    const form = await openOrderForm()
    await form.preview()
    await form.set('volume *', '10')
    expect(screen.queryByText(/"would_send_order"/)).toBeNull() // it was for 0.1 lots
    await form.set('dry_run', 'false')
    await form.confirm()
    expect(form.button('Send live').disabled).toBe(true)
    expect(screen.getByText(/First run a preview of exactly these settings/)).toBeTruthy()
    expect(await screen.findByText('Demo account')).toBeTruthy()
    expect(form.live()).toEqual([])
  })
})
