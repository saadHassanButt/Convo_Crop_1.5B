'use client'

import GlassSurface from '@/components/GlassSurface'
import { heroActionGlassSurfacePreset } from '@/lib/glassSurfacePresets'
import { GLASS_PILL_BUTTON_WRAPPER, glassAuthSurfaceClassName } from '@/lib/glassPillSurfaceClasses'
import type { ButtonHTMLAttributes, ReactNode } from 'react'

type GlassAuthButtonProps = {
  children: ReactNode
  className?: string
} & Omit<ButtonHTMLAttributes<HTMLButtonElement>, 'className'>

export function GlassAuthButton({
  children,
  className = '',
  disabled,
  type = 'button',
  ...rest
}: GlassAuthButtonProps) {
  return (
    <button
      suppressHydrationWarning
      type={type}
      disabled={disabled}
      style={{ height: 50 }}
      className={`${GLASS_PILL_BUTTON_WRAPPER} ${className}`}
      {...rest}
    >
      <GlassSurface
        {...heroActionGlassSurfacePreset}
        width="100%"
        height={50}
        className={glassAuthSurfaceClassName(disabled)}
      >
        <span className="text-[#252525] font-medium text-lg">{children}</span>
      </GlassSurface>
    </button>
  )
}
