import type { GlassSurfaceProps } from '@/components/GlassSurface'

/** Home hero "Get Started" / "Profile" — compact pill CTAs */
export const heroActionGlassSurfacePreset: Partial<GlassSurfaceProps> = {
  borderRadius: 25,
  mixBlendMode: 'normal',
}

/** Home header nav pill (logo + links bar) — stronger chromatic glass */
export const headerNavGlassSurfacePreset: Partial<GlassSurfaceProps> = {
  borderWidth: 0.12,
  brightness: 32,
  opacity: 0.9,
  blur: 18,
  displace: 3,
  backgroundOpacity: 0.1,
  saturation: 1.1,
  distortionScale: -140,
  redOffset: 0,
  greenOffset: 20,
  blueOffset: 46,
  xChannel: 'R',
  yChannel: 'G',
  mixBlendMode: 'normal',
}
