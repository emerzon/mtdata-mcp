import { useId, useState, type ReactNode } from 'react'
import type { ParamDef } from '../types'
import { COMMISSION } from '../lib/forecastContracts'
import { readText, valueText, type ValueRule } from '../lib/typedText'

/** What an input or select needs to belong to its label and its error. */
export type Control = {
  id: string
  className: string
  'aria-invalid'?: boolean
  'aria-describedby'?: string
}

export function Field({
  label,
  note,
  error,
  children,
}: {
  label: ReactNode
  note?: ReactNode
  error?: string
  children: (control: Control) => ReactNode
}) {
  const id = useId()
  const noteId = note || error ? `${id}-note` : undefined
  return (
    <div className="min-w-0">
      <label htmlFor={id} className="mb-1 block text-xs text-slate-400">
        {label}
      </label>
      {children({
        id,
        className: 'input',
        'aria-invalid': error ? true : undefined,
        'aria-describedby': noteId,
      })}
      {noteId && (
        <p id={noteId} className="mt-0.5 text-[11px] text-slate-400">
          {error && <span className="block text-amber-300">{error}</span>}
          {note}
        </p>
      )}
    </div>
  )
}

/** A number as it is typed. Whoever builds the request reads the text, so that no key changes it. */
export function NumberField({
  label,
  text,
  rule,
  onText,
  onCommit,
  note,
  placeholder,
  disabled,
}: {
  label: string
  text: string
  rule: ValueRule
  onText: (text: string) => void
  /** Called on Enter and when the field is left. */
  onCommit?: () => void
  note?: ReactNode
  placeholder?: string
  disabled?: boolean
}) {
  return (
    <Field label={label} note={note} error={readText(text, rule).error}>
      {(control) => (
        <input
          {...control}
          inputMode="decimal"
          autoComplete="off"
          value={text}
          placeholder={placeholder}
          disabled={disabled}
          onChange={(event) => onText(event.target.value)}
          onBlur={onCommit}
          onKeyDown={(event) => {
            if (event.key === 'Enter') onCommit?.()
          }}
        />
      )}
    </Field>
  )
}

/** The server asks for it if the account has no past deals in the symbol to learn it from. */
export function CommissionField({ text, onText }: { text: string; onText: (text: string) => void }) {
  return (
    <NumberField
      label="Commission (bps per side)"
      text={text}
      rule={COMMISSION}
      placeholder="Auto"
      note="For opening, and again for closing: 1 is 0.01% of the value. Auto is the average of your past deals."
      onText={onText}
    />
  )
}

/** One field for each parameter that a catalog of the server declares. */
export function ParameterInputs({
  definitions,
  draft,
  onText,
}: {
  definitions: ParamDef[]
  draft: Record<string, unknown>
  onText: (name: string, text: string) => void
}) {
  return (
    <div className="grid grid-cols-[repeat(auto-fit,minmax(9rem,1fr))] gap-3">
      {definitions.map((definition) => {
        const { name, type, required, description } = definition
        const choices = type === 'boolean' || type === 'bool' ? ['true', 'false'] : definition.choices
        const text = valueText(draft[name])
        const preset = valueText(definition.default)
        return (
          <Field
            key={name}
            label={required ? `${name} *` : name}
            note={description}
            error={readText(text, definition).error}
          >
            {(control) =>
              choices?.length ? (
                <select {...control} value={text} onChange={(event) => onText(name, event.target.value)}>
                  <option value="">{preset ? `${preset} (default)` : required ? 'Select a value' : 'default'}</option>
                  {text && !choices.includes(text) && (
                    <option disabled value={text}>
                      {text}
                    </option>
                  )}
                  {choices.map((choice) => (
                    <option key={choice} value={choice}>
                      {choice}
                    </option>
                  ))}
                </select>
              ) : (
                <input
                  {...control}
                  autoComplete="off"
                  value={text}
                  placeholder={preset}
                  onChange={(event) => onText(name, event.target.value)}
                />
              )
            }
          </Field>
        )
      })}
    </div>
  )
}

/** What most users leave alone. It opens by itself if something in it has to be corrected. */
export function AdvancedOptions({ hasErrors = false, children }: { hasErrors?: boolean; children: ReactNode }) {
  const [isOpen, setIsOpen] = useState(false)
  const isShown = isOpen || hasErrors
  return (
    <div className="space-y-3 border-y border-slate-800 py-2">
      <button
        type="button"
        className="flex w-full items-center justify-between text-xs text-slate-300 hover:text-slate-100"
        aria-expanded={isShown}
        onClick={() => setIsOpen(!isShown)}
      >
        <span>Advanced Options</span>
        <span aria-hidden>{isShown ? '−' : '+'}</span>
      </button>
      {isShown && children}
    </div>
  )
}
