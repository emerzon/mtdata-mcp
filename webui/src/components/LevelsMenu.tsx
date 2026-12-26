import { useState } from 'react'
import type { ChartWorkspace } from '../features/chart-workspace/useChartWorkspace'
import type { LevelName } from '../hooks/useChartSettings'
import { formatMoment } from '../lib/format'
import {
  PIVOT_METHODS,
  PIVOT_PERIODS,
  SR_FIELDS,
  readSrControls,
  type PivotMethod,
  type PivotPeriod,
} from '../lib/overlayParams'
import { Field, NumberField } from './fields'
import { ToolbarMenu } from './ToolbarMenu'

const SR_LABELS = [
  ['lookback', 'Lookback (bars)'],
  ['min_touches', 'Min touches'],
  ['max_levels', 'Max levels'],
  ['tolerance_pct', 'Tolerance %'],
] as const

const PERIOD_NAMES: Record<string, string> = { D1: 'day', W1: 'week', MN1: 'month' }

/** Price levels, positions and orders on the chart. */
export function LevelsMenu({ workspace }: { workspace: ChartWorkspace }) {
  const { levels, pivotMethod, pivotPeriod, srControls, dayClock, change, toggleLevel } = workspace
  // The levels are requested once a value is complete, not at every key.
  const [draft, setDraft] = useState(srControls)
  const commit = () => {
    const isChanged = SR_LABELS.some(([name]) => draft[name].trim() !== srControls[name].trim())
    if (isChanged && !Object.keys(readSrControls(draft).errors).length) change({ srControls: draft })
  }
  const { period } = levels.pivots.data ?? {}
  const { tolerance } = levels.supportResistance.data ?? {}

  const levelSwitch = (name: LevelName, label: string) => {
    const { on, isLoading, updatedAt } = levels[name]
    return (
      <div className="flex items-center gap-2 text-xs font-medium text-slate-200">
        <span className="flex-1">{label}</span>
        {updatedAt !== undefined && (
          <span className="font-normal text-slate-400" title="When these levels were read">
            {formatMoment(updatedAt)}
          </span>
        )}
        <button
          type="button"
          role="switch"
          aria-checked={on}
          aria-label={label}
          className={`min-w-11 rounded border px-2 py-1 ${
            on ? 'border-sky-600 bg-sky-950 text-sky-200' : 'border-slate-700 text-slate-300 hover:bg-slate-800'
          }`}
          onClick={() => toggleLevel(name)}
        >
          {isLoading ? '…' : on ? 'On' : 'Off'}
        </button>
      </div>
    )
  }

  return (
    <ToolbarMenu
      name="Levels"
      active={Object.values(levels).some((level) => level.on)}
      disabled={!workspace.symbol}
      width="w-80"
      onClose={commit}
    >
      <div className="space-y-3 p-3">
        <div className="space-y-2">
          {levelSwitch('pivots', 'Pivots')}
          <div className="grid grid-cols-2 gap-2">
            <Field label="Period">
              {(control) => (
                <select
                  {...control}
                  value={pivotPeriod}
                  onChange={(event) => change({ pivotPeriod: event.target.value as PivotPeriod })}
                >
                  {Object.entries(PIVOT_PERIODS).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                </select>
              )}
            </Field>
            <Field label="Method">
              {(control) => (
                <select
                  {...control}
                  value={pivotMethod}
                  onChange={(event) => change({ pivotMethod: event.target.value as PivotMethod })}
                >
                  {PIVOT_METHODS.map((method) => <option key={method}>{method}</option>)}
                </select>
              )}
            </Field>
          </div>
          {period?.start && (
            <p className="text-[11px] text-slate-400">
              From the {PERIOD_NAMES[levels.pivots.data!.timeframe] ?? 'bar'} that began on {dayClock(Date.parse(period.start) / 1000)}.
            </p>
          )}
        </div>

        <div className="space-y-2 border-t border-slate-800 pt-3">
          {levelSwitch('supportResistance', 'Support / Resistance')}
          <div className="grid grid-cols-2 gap-2">
            {SR_LABELS.map(([name, label]) => (
              <NumberField
                key={name}
                label={label}
                text={draft[name]}
                rule={SR_FIELDS[name]}
                placeholder="Auto"
                onText={(text) => setDraft({ ...draft, [name]: text })}
                onCommit={commit}
              />
            ))}
          </div>
          {tolerance && (
            <p className="text-[11px] text-slate-400">
              Touches within {tolerance.price} form one level ({tolerance.basis}).
            </p>
          )}
        </div>

        <div className="space-y-2 border-t border-slate-800 pt-3">
          {levelSwitch('confluence', 'Confluence')}
          {levelSwitch('volumeProfile', 'Volume profile')}
          {levelSwitch('exposure', 'Open exposure')}
          <p className="text-[11px] text-slate-400">Exposure lines are read-only.</p>
        </div>
      </div>
    </ToolbarMenu>
  )
}
