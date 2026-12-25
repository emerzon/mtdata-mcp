import type { ParamDef } from '../types'

export function ParameterInputs({
  definitions,
  values,
  onChange,
}: {
  definitions: ParamDef[]
  values: Record<string, unknown>
  onChange: (definition: ParamDef, rawValue: string) => void
}) {
  return (
    <div className="grid grid-cols-2 gap-2">
      {definitions.map((definition) => (
        <label key={definition.name} className="block" title={definition.description || ''}>
          <span className="text-xs text-slate-500 mb-0.5 block">{definition.name}</span>
          <input
            className="w-full bg-slate-800 text-slate-200 text-xs rounded px-2 py-1.5 border border-slate-700"
            value={String(values[definition.name] ?? '')}
            onChange={(event) => onChange(definition, event.target.value)}
            placeholder={String(definition.default ?? '')}
          />
        </label>
      ))}
    </div>
  )
}
