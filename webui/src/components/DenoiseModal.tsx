import { useMemo, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Dialog } from 'radix-ui'
import { getWavelets } from '../api/client'
import { denoiseMethodsQuery } from '../api/queries'
import type { DenoiseSpecUI, ParamDef } from '../types'
import { defaultDenoiseCausality, denoiseCausalities } from '../lib/denoiseSpec'
import { readValues } from '../lib/typedText'
import { Field, ParameterInputs } from './fields'

type Props = {
  open: boolean
  title: string
  value?: DenoiseSpecUI
  onClose: () => void
  /** Without a value, the filter is off. */
  onApply: (value?: DenoiseSpecUI) => void
}

export function DenoiseModal({ open, title, value, onClose, onApply }: Props) {
  return (
    <Dialog.Root open={open} onOpenChange={(next) => { if (!next) onClose() }}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 flex items-end justify-center bg-slate-950/80 sm:items-center sm:p-4">
          <Dialog.Content
            aria-describedby={undefined}
            className="panel max-h-[90%] w-full space-y-4 overflow-y-auto p-4 sm:w-[640px] sm:p-5"
          >
            <div className="flex items-center justify-between">
              <Dialog.Title className="text-lg font-semibold text-slate-200">{title}</Dialog.Title>
              <Dialog.Close className="btn bg-slate-700 hover:bg-slate-600" aria-label="Close">
                ×
              </Dialog.Close>
            </div>
            <FilterForm
              value={value}
              onCancel={onClose}
              onApply={(next) => {
                onApply(next)
                onClose()
              }}
            />
          </Dialog.Content>
        </Dialog.Overlay>
      </Dialog.Portal>
    </Dialog.Root>
  )
}

/** Names the filter of a forecast or backtest, and opens the dialog to change it. */
export function FilterSetting({ value, onChange }: { value?: DenoiseSpecUI; onChange: (value?: DenoiseSpecUI) => void }) {
  const [open, setOpen] = useState(false)
  return (
    <div className="flex items-center justify-between text-xs text-slate-400">
      <span>
        Filter before it learns: <span className="text-slate-200">{value?.method ?? 'none'}</span>
      </span>
      <button type="button" className="text-sky-400 hover:text-sky-300" onClick={() => setOpen(true)}>
        Configure filter
      </button>
      <DenoiseModal open={open} title="Filter of the prices" value={value} onClose={() => setOpen(false)} onApply={onChange} />
    </div>
  )
}

function FilterForm({ value, onCancel, onApply }: Pick<Props, 'value' | 'onApply'> & { onCancel: () => void }) {
  const { data: methodData } = useQuery(denoiseMethodsQuery)
  const methods = (methodData?.methods ?? []).filter((item) => item.available && item.method !== 'none')
  const [method, setMethod] = useState(value?.method ?? '')
  const [params, setParams] = useState<Record<string, unknown>>(value?.params ?? {})
  const [columns, setColumns] = useState([value?.columns ?? 'close'].flat().join(','))
  const [when, setWhen] = useState<'pre_ti' | 'post_ti'>(value?.when ?? 'post_ti')
  const [explicitMode, setExplicitMode] = useState(value?.causality)
  const [keepOriginal, setKeepOriginal] = useState(value?.keep_original ?? true)
  const [suffix, setSuffix] = useState(value?.suffix ?? '')
  const [showAdvanced, setShowAdvanced] = useState(Boolean(
    value?.columns || value?.when === 'pre_ti' || value?.causality || value?.suffix || value?.keep_original === false
  ))

  const selected = methods.find((item) => item.method === method)
  const needsWavelets = Boolean(selected?.params.some((param) => param.name === 'wavelet'))
  const { data: wavelets } = useQuery({ queryKey: ['wavelets'], queryFn: getWavelets, enabled: needsWavelets })
  const definitions: ParamDef[] = useMemo(
    () => (selected?.params ?? []).map((param) =>
      param.name === 'wavelet' && wavelets?.available ? { ...param, choices: wavelets.wavelets } : param
    ),
    [selected, wavelets]
  )

  const modes = denoiseCausalities(selected)
  const causality = explicitMode ?? defaultDenoiseCausality(selected)
  const incompatibleMode = Boolean(causality && !modes.includes(causality))
  const unavailable = Boolean(methodData && method && !selected)
  const { values, errors } = readValues(params, definitions)
  const canApply = Boolean(method && causality) && !incompatibleMode && !unavailable && !Object.keys(errors).length

  const apply = () => onApply({
    method,
    params: values,
    columns: columns.split(',').map((column) => column.trim()).filter(Boolean),
    when,
    causality,
    keep_original: keepOriginal,
    ...(keepOriginal && suffix.trim() ? { suffix: suffix.trim() } : {}),
  })

  return (
    <>
      <Field
        label="Method"
        note={unavailable
          ? 'This method is unavailable. Select another method or disable filtering.'
          : selected?.description}
      >
        {(control) => (
          <select
            {...control}
            value={method}
            onChange={(event) => {
              setMethod(event.target.value)
              setParams({})
              setExplicitMode(undefined)
              setShowAdvanced(false)
            }}
          >
            <option value="">none</option>
            {method && !selected && <option disabled value={method}>{method}</option>}
            {methods.map((item) => (
              <option key={item.method} value={item.method}>
                {item.method}
              </option>
            ))}
          </select>
        )}
      </Field>

      {method && (
        <div className="rounded-md border border-slate-800">
          <button
            type="button"
            className="flex w-full items-center justify-between px-3 py-2 text-sm font-medium text-slate-200 hover:bg-slate-800"
            aria-expanded={showAdvanced || incompatibleMode}
            onClick={() => setShowAdvanced((shown) => !shown)}
          >
            <span>Advanced settings</span>
            <span aria-hidden>{showAdvanced ? '−' : '+'}</span>
          </button>
          {(showAdvanced || incompatibleMode) && (
            <div className="grid grid-cols-2 gap-3 px-3 pb-3">
              <Field label="Columns" note="Separated by commas.">
                {(control) => <input {...control} value={columns} onChange={(event) => setColumns(event.target.value)} />}
              </Field>
              <Field label="When" note="pre_ti filters the prices before indicators read them.">
                {(control) => (
                  <select {...control} value={when} onChange={(event) => setWhen(event.target.value as 'pre_ti' | 'post_ti')}>
                    <option value="pre_ti">pre_ti</option>
                    <option value="post_ti">post_ti</option>
                  </select>
                )}
              </Field>
              <Field
                label="Causality"
                note="zero_phase also looks at later bars, so do not decide on trades with it."
                error={incompatibleMode ? 'The saved mode is unavailable for this method.' : undefined}
              >
                {(control) => (
                  <select
                    {...control}
                    value={incompatibleMode ? '' : causality ?? ''}
                    onChange={(event) => setExplicitMode(event.target.value as 'zero_phase' | 'causal')}
                  >
                    {(!causality || incompatibleMode) && <option value="" disabled>Choose causality</option>}
                    {modes.map((mode) => <option key={mode} value={mode}>{mode}</option>)}
                  </select>
                )}
              </Field>
              {keepOriginal && (
                <Field label="Suffix of the filtered columns">
                  {(control) => (
                    <input {...control} value={suffix} placeholder="_dn" onChange={(event) => setSuffix(event.target.value)} />
                  )}
                </Field>
              )}
              <label className="col-span-2 flex items-center gap-2 text-xs text-slate-300">
                <input type="checkbox" checked={keepOriginal} onChange={(event) => setKeepOriginal(event.target.checked)} />
                Keep the original columns
              </label>
            </div>
          )}
        </div>
      )}

      {method && definitions.length > 0 && (
        <ParameterInputs
          definitions={definitions}
          draft={params}
          onText={(name, text) => setParams((current) => ({ ...current, [name]: text }))}
        />
      )}

      <div className="flex items-center justify-between border-t border-slate-800 pt-3">
        <button type="button" className="btn bg-rose-700 hover:bg-rose-600" onClick={() => onApply(undefined)}>
          Disable
        </button>
        <div className="flex gap-2">
          <button type="button" className="btn bg-slate-600 hover:bg-slate-500" onClick={onCancel}>
            Cancel
          </button>
          <button type="button" className="btn" onClick={apply} disabled={!canApply}>
            Apply
          </button>
        </div>
      </div>
    </>
  )
}
