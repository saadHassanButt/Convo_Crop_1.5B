'use client'

import GlassSurface from '@/components/GlassSurface'
import { heroActionGlassSurfacePreset } from '@/lib/glassSurfacePresets'
import { GLASS_PILL_BUTTON_WRAPPER, glassAuthSurfaceClassName } from '@/lib/glassPillSurfaceClasses'
import type { ButtonHTMLAttributes, ReactNode } from 'react'

type GlassPillButtonProps = {
  children: ReactNode
  className?: string
  /** Pixel height for GlassSurface (default 50, matches login CTAs). */
  height?: number
} & Omit<ButtonHTMLAttributes<HTMLButtonElement>, 'className' | 'children'>

export default function GlassPillButton({
  children,
  className = '',
  disabled,
  height: heightProp,
  type = 'button',
  ...rest
}: GlassPillButtonProps) {
  const height = heightProp ?? 50
  return (
    <button
      suppressHydrationWarning
      type={type}
      disabled={disabled}
      style={{ height }}
      className={`${GLASS_PILL_BUTTON_WRAPPER} w-full ${className}`}
      {...rest}
    >
      <GlassSurface
        {...heroActionGlassSurfacePreset}
        width="100%"
        height={height}
        className={glassAuthSurfaceClassName(disabled)}
      >
        <span className="text-[#252525] font-medium text-sm sm:text-base">{children}</span>
      </GlassSurface>
    </button>
  )
}
