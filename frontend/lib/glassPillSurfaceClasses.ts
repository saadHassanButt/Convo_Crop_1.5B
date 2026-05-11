/** Shared with auth CTAs and GlassPillButton — same glass + drop-shadow behaviour as login. */
export const GLASS_PILL_BUTTON_WRAPPER =
  'group block w-full p-0 m-0 cursor-pointer rounded-[25px] border-0 shadow-none appearance-none bg-transparent text-[#252525] leading-none opacity-90 outline-none focus:outline-none focus-visible:outline-none disabled:opacity-55 disabled:cursor-not-allowed'

export function glassAuthSurfaceClassName(disabled?: boolean) {
  const base =
    'glass-surface--auth w-full pointer-events-none transition-[filter] duration-200 ease-out drop-shadow-none'
  const interactive =
    'group-hover:drop-shadow-[0_6px_20px_rgba(37,37,37,0.18)] group-focus:drop-shadow-[0_6px_20px_rgba(37,37,37,0.18)]'
  return `${base} ${disabled ? '' : interactive}`
}
