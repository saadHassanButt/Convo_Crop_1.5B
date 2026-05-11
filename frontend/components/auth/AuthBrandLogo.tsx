'use client'

import Image from 'next/image'
import { CONVOCROP_LOGO_SRC } from '@/lib/assets'

export function AuthBrandLogo() {
  return (
    <div className="flex justify-center w-full mb-4">
      <div className="relative w-44 h-11 md:w-48 md:h-12">
        <Image src={CONVOCROP_LOGO_SRC} alt="Convo Crop" fill sizes="192px" className="object-contain" priority />
      </div>
    </div>
  )
}
