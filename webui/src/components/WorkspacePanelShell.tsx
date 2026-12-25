import { Dialog } from 'radix-ui'
import { useRef, type ReactNode } from 'react'
import type { LayoutBreakpoint } from '../lib/layout'

type Props = {
  open: boolean
  onClose: () => void
  layoutBreakpoint?: LayoutBreakpoint
  side?: 'left' | 'right'
  label: string
  closeLabel: string
  header: ReactNode
  children: ReactNode
  bodyClassName?: string
}

const SHEET = 'fixed inset-x-0 bottom-0 z-30 max-h-[92%] rounded-t-xl border border-b-0'
const DRAWER = {
  left: 'w-[min(360px,50%)] shrink-0 border-r',
  right: 'w-[min(420px,55%)] shrink-0 border-l',
}

/** A panel beside the chart, or on phones a sheet over it. The page around it stays usable. */
export function WorkspacePanelShell({
  open,
  onClose,
  layoutBreakpoint = 'desktop',
  side = 'right',
  label,
  closeLabel,
  header,
  children,
  bodyClassName = 'flex-1 overflow-y-auto overscroll-contain p-4 min-h-0',
}: Props) {
  const isSheet = layoutBreakpoint === 'mobile'
  const openedFrom = useRef<Element | null>(null)
  return (
    <Dialog.Root open={open} modal={false} onOpenChange={(next) => { if (!next) onClose() }}>
      {open && isSheet && <div className="fixed inset-0 z-20 bg-slate-950/50" />}
      <Dialog.Content
        aria-describedby={undefined}
        className={`${isSheet ? SHEET : DRAWER[side]} flex flex-col border-slate-800 bg-slate-900 ${isSheet ? 'shadow-2xl' : ''}`}
        onOpenAutoFocus={() => { openedFrom.current = document.activeElement }}
        onCloseAutoFocus={(event) => {
          event.preventDefault()
          if (openedFrom.current instanceof HTMLElement) openedFrom.current.focus()
        }}
        onInteractOutside={(event) => {
          // Only the darkened page behind a sheet closes it, and not the notice about an order.
          if (!isSheet || (event.target as Element).closest?.('[data-keeps-panel]')) event.preventDefault()
        }}
      >
        <Dialog.Title className="sr-only">{label}</Dialog.Title>
        <div className="flex shrink-0 items-center justify-between border-b border-slate-800 px-4 py-3">
          {header}
          <Dialog.Close className="min-h-9 min-w-9 text-xl text-slate-400 hover:text-slate-200" aria-label={closeLabel}>
            ×
          </Dialog.Close>
        </div>
        <div className={bodyClassName}>{children}</div>
      </Dialog.Content>
    </Dialog.Root>
  )
}
