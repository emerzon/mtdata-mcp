import { useState } from 'react'
import type { ChartWorkspace } from '../features/chart-workspace/useChartWorkspace'
import { PIVOT_METHODS, SR_FIELDS, readSrControls } from '../lib/overlayParams'
import { Field, NumberField } from './fields'
import { ToolbarMenu } from './ToolbarMenu'

const SR_LABELS = [
  ['lookback', 'Lookback (bars)'],
  ['min_touches', 'Min touches'],
  ['max_levels', 'Max levels'],
  ['tolerance_pct', 'Tolerance %'],
] as const

function LevelSwitch({ name, on, loading, onToggle }: {
  name: string
  on: boolean
  loading?: boolean
  onToggle: () => void
}) {
  return (
    <div className="flex items-center justify-between text-xs font-medium text-slate-200">
      {name}
      <button
        type="button"
        role="switch"
        aria-checked={on}
        aria-label={name}
        className={`min-w-11 rounded border px-2 py-1 ${
          on ? 'border-sky-600 bg-sky-950 text-sky-200' : 'border-slate-700 text-slate-300 hover:bg-slate-800'
        }`}
        onClick={onToggle}
      >
        {loading ? '…' : on ? 'On' : 'Off'}
      </button>
    </div>
  )
}

/** Price levels, positions and orders on the chart. */
export function LevelsMenu({ workspace }: { workspace: ChartWorkspace }) {
  const { srControls, srTolerance, exposureUpdatedAt } = workspace
  // The levels are requested once a value is complete, not at every key.
  const [draft, setDraft] = useState(srControls)
  const commit = () => {
    const changed = SR_LABELS.some(([name]) => draft[name].trim() !== srControls[name].trim())
    if (changed && !Object.keys(readSrControls(draft).errors).length) workspace.handleSrControlsChange(draft)
  }
  const isOn = {
    pivots: Boolean(workspace.pivotLevels),
    sr: Boolean(workspace.srLevels),
    confluence: Boolean(workspace.confluenceLevels?.length),
    volumeProfile: Boolean(workspace.volumeProfile),
    exposure: Boolean(workspace.exposure),
  }

  return (
    <ToolbarMenu
      name="Levels"
      active={Object.values(isOn).some(Boolean)}
      disabled={!workspace.symbol}
      width="w-72"
      onClose={commit}
    >
      <div className="space-y-3 p-3">
        <div className="space-y-2">
          <LevelSwitch
            name="Pivots"
            on={isOn.pivots}
            loading={workspace.pivotsLoading}
            onToggle={workspace.handlePivotToggle}
          />
          <Field label="Method">
            {(control) => (
              <select
                {...control}
                value={workspace.pivotMethod}
                onChange={(event) => void workspace.handlePivotMethodChange(event.target.value)}
              >
                {PIVOT_METHODS.map((method) => <option key={method}>{method}</option>)}
              </select>
            )}
          </Field>
        </div>

        <div className="space-y-2 border-t border-slate-800 pt-3">
          <LevelSwitch
            name="Support / Resistance"
            on={isOn.sr}
            loading={workspace.srLoading}
            onToggle={workspace.handleSRToggle}
          />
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
          {srTolerance && (
            <p className="text-[11px] text-slate-400">
              Touches within {srTolerance.price} form one level ({srTolerance.basis}).
            </p>
          )}
        </div>

        <div className="space-y-2 border-t border-slate-800 pt-3">
          <LevelSwitch
            name="Confluence"
            on={isOn.confluence}
            loading={workspace.confluenceLoading}
            onToggle={workspace.handleConfluenceToggle}
          />
          <LevelSwitch
            name="Volume profile"
            on={isOn.volumeProfile}
            loading={workspace.volumeProfileLoading}
            onToggle={workspace.handleVolumeProfileToggle}
          />
          <LevelSwitch
            name="Open exposure"
            on={isOn.exposure}
            loading={workspace.exposureLoading}
            onToggle={workspace.handleExposureToggle}
          />
          <p className="text-[11px] text-slate-400">
            Exposure lines are read-only.
            {isOn.exposure && exposureUpdatedAt != null && ` Updated ${new Date(exposureUpdatedAt).toLocaleTimeString()}.`}
          </p>
        </div>
      </div>
    </ToolbarMenu>
  )
}
