'use client'

import { AuthBrandLogo } from '@/components/auth/AuthBrandLogo'
import Image from 'next/image'
import type { ReactNode } from 'react'

const HERO_IMAGE = '/pexels-ilya-batorshin-175967339-11111287.jpg'

function FormCard({ children }: { children: ReactNode }) {
  return (
    <div className="rounded-2xl shadow-[0_8px_32px_rgba(0,0,0,0.08)] border border-white/50 bg-[hsla(0,0%,100%,0.55)] backdrop-blur-[30px] supports-[backdrop-filter]:bg-[hsla(0,0%,100%,0.45)]">
      <div className="px-8 pt-8 pb-8 md:px-10 md:pt-10 md:pb-10">
        <AuthBrandLogo />
        {children}
      </div>
    </div>
  )
}

/**
 * Desktop: image absolute right half (z-0). Form ~54% width (z-10) so overlap is modest (~4%).
 */
export default function AuthSplitShell({ children }: { children: ReactNode }) {
  return (
    <main className="min-h-screen min-h-[100dvh] bg-[#ebebeb] flex items-center justify-center px-4 py-8 md:py-12">
      <div className="w-full max-w-5xl mx-auto">
        {/* Mobile: image first, card overlaps upward */}
        <div className="flex flex-col md:hidden">
          <div className="relative z-0 min-h-[240px] w-full rounded-2xl overflow-hidden shadow-[0_8px_32px_rgba(0,0,0,0.12)]">
            <Image src={HERO_IMAGE} alt="" fill className="object-cover" sizes="(max-width: 767px) 96vw" priority />
          </div>
          <div className="relative z-10 -mt-10 px-0.5">
            <FormCard>{children}</FormCard>
          </div>
        </div>

        {/* Desktop: left form overlaps right image */}
        <div className="relative hidden md:flex md:items-center md:min-h-[520px] w-full">
          <div
            className="absolute inset-y-0 right-0 z-0 w-1/2 rounded-2xl overflow-hidden shadow-[0_8px_32px_rgba(0,0,0,0.12)]"
            aria-hidden
          >
            <Image src={HERO_IMAGE} alt="" fill className="object-cover" sizes="50vw" priority />
          </div>
          <section className="relative z-10 w-[54%] min-w-0 shrink-0">
            <FormCard>{children}</FormCard>
          </section>
        </div>
      </div>
    </main>
  )
}
