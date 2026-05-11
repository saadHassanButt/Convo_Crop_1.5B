'use client'

import GlassSurface from '@/components/GlassSurface'
import { heroActionGlassSurfacePreset } from '@/lib/glassSurfacePresets'
import Link from 'next/link'
import type { ReactNode } from 'react'

type GlassAuthLinkProps = {
  href: string
  children: ReactNode
  className?: string
  width?: number
}

const authGlassBase =
  'glass-surface--auth pointer-events-none h-[50px] transition-[filter] duration-200 ease-out drop-shadow-none'

const authGlassShadowInteractive =
  'group-hover:drop-shadow-[0_6px_20px_rgba(37,37,37,0.18)] group-focus:drop-shadow-[0_6px_20px_rgba(37,37,37,0.18)]'

export function GlassAuthLink({ href, children, className = '', width = 160 }: GlassAuthLinkProps) {
  return (
    <Link
      href={href}
      className={`
        group inline-flex h-[50px] align-middle rounded-[25px] no-underline
        opacity-90 shadow-none ring-0 ring-offset-0
        outline-none focus:outline-none focus-visible:outline-none active:outline-none
        [-webkit-tap-highlight-color:transparent]
        ${className}
      `}
    >
      <GlassSurface
        {...heroActionGlassSurfacePreset}
        width={width}
        height={50}
        className={`${authGlassBase} ${authGlassShadowInteractive}`}
      >
        <span className="text-[#252525] font-medium text-lg px-2">{children}</span>
      </GlassSurface>
    </Link>
  )
}
