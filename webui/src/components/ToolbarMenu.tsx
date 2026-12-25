import { Popover } from 'radix-ui'
import { useState, type ReactNode } from 'react'
import { ChevronDown } from '../features/chart-workspace/toolbarIcons'

/** A button of the toolbar with a small window below it, which never leaves the screen. */
export function ToolbarMenu({
  name,
  button = name,
  title = name,
  active = false,
  disabled,
  width = 'w-60',
  onClose,
  children,
}: {
  name: string
  /** What the button shows. */
  button?: ReactNode
  title?: string
  /** Something in this menu is switched on. */
  active?: boolean
  disabled?: boolean
  width?: string
  onClose?: () => void
  children: ReactNode | ((close: () => void) => ReactNode)
}) {
  const [open, setOpen] = useState(false)
  const change = (next: boolean) => {
    setOpen(next)
    if (!next) onClose?.()
  }
  return (
    // As modal, the click that closes the menu does nothing else, such as setting an anchor on the chart.
    <Popover.Root modal open={open} onOpenChange={change}>
      <Popover.Trigger className={`toolbar-btn min-h-9 ${active ? 'text-sky-300' : ''}`} disabled={disabled} title={title}>
        {button}
        <ChevronDown />
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          aria-label={name}
          align="start"
          sideOffset={6}
          collisionPadding={8}
          className={`panel z-50 max-h-(--radix-popover-content-available-height) max-w-[calc(100vw-1rem)] overflow-y-auto ${width}`}
        >
          {typeof children === 'function' ? children(() => change(false)) : children}
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  )
}

export function MenuCheckbox({ label, checked, onChange }: { label: string; checked: boolean; onChange: () => void }) {
  return (
    <label className="flex cursor-pointer items-center gap-2 rounded px-3 py-1.5 text-sm text-slate-200 hover:bg-slate-800">
      <input type="checkbox" className="accent-sky-500" checked={checked} onChange={onChange} />
      {label}
    </label>
  )
}
