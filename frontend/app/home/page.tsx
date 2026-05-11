'use client'

import { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'
import Image from 'next/image'
import GlassSurface from '@/components/GlassSurface'
import SplitText from '@/components/SplitText'
import FloatingLines from '@/components/FloatingLines'
import PlantViewer from '@/components/PlantViewer'
import AboutSection from '@/components/AboutSection'
import { CONVOCROP_LOGO_SRC } from '@/lib/assets'
import { getMe, logout, User } from '@/lib/api'
import { headerNavGlassSurfacePreset, heroActionGlassSurfacePreset } from '@/lib/glassSurfacePresets'

export default function HomePage() {
  const router = useRouter()
  const [profileOpen, setProfileOpen] = useState(false)
  const [me, setMe] = useState<User | null>(null)

  useEffect(() => {
    async function boot() {
      try {
        const res = await getMe()
        setMe(res.user)
      } catch {
        router.replace('/login')
      }
    }
    boot()
  }, [router])

  async function handleLogout() {
    await logout()
    router.replace('/login')
  }

  return (
    <div className="min-h-screen relative overflow-x-hidden">
      <div className="fixed inset-0 w-full h-full z-0 bg-[#ebebeb]">
        <FloatingLines
          enabledWaves={['top']}
          lineCount={5}
          lineDistance={5}
          bendRadius={5}
          bendStrength={-0.5}
          interactive
          parallax
          linesGradient={['#a8ffbf', '#00a71b', '#0b5b2a']}
          mixBlendMode="multiply"
        />
      </div>

      <div className="relative z-10 min-h-screen flex flex-col px-4 py-6 md:py-10">
        <div className="hidden lg:block absolute inset-0 z-0 pointer-events-none overflow-hidden">
          <PlantViewer />
        </div>

        <header className="w-full flex justify-center relative z-20 pb-2">
          <GlassSurface
            {...headerNavGlassSurfacePreset}
            overflowVisible
            width="100%"
            height={64}
            borderRadius={999}
            className="max-w-6xl px-4 md:px-8 flex items-center"
          >
            <div className="relative w-full flex items-center">
              <div className="-ml-2 md:-ml-4 lg:-ml-6 flex items-center gap-2 md:gap-3">
                <div className="relative w-32 h-8 md:w-40 md:h-10">
                  <Image src={CONVOCROP_LOGO_SRC} alt="Convo Crop logo" fill sizes="(max-width: 768px) 128px, 160px" className="object-contain" priority />
                </div>
                <div className="hidden md:flex items-center gap-2">
                  <div className="h-8 w-px bg-[#252525]/30" />
                  <div className="relative w-8 h-8 md:w-9 md:h-9">
                    <Image src="/logos/bahria-university-logo.png" alt="Bahria University" fill sizes="36px" className="object-contain" priority />
                  </div>
                  <div className="text-sm md:text-base font-light text-[#252525]">+</div>
                  <div className="relative w-9 h-9 md:w-10 md:h-10">
                    <Image src="/logos/image-removebg-preview.png" alt="NCAI" fill sizes="40px" className="object-contain" priority />
                  </div>
                </div>
              </div>

              <nav className="absolute left-1/2 -translate-x-1/2 flex items-center justify-center gap-4 md:gap-8 text-sm md:text-base font-medium text-[#252525]">
                <button type="button" onClick={() => router.push('/home')} className="hover:text-[#00a71b] transition-colors">Home</button>
                <button type="button" onClick={() => router.push('/chat')} className="hover:text-[#00a71b] transition-colors">Chat</button>
                <button type="button" onClick={() => router.push('/field-severity')} className="hover:text-[#00a71b] transition-colors">Field Severity</button>
              </nav>

              <div className="ml-auto relative z-30">
                <button
                  type="button"
                  aria-expanded={profileOpen}
                  aria-haspopup="menu"
                  onClick={() => setProfileOpen((p) => !p)}
                  className="w-9 h-9 rounded-full bg-white/70 border border-[#252525]/15 flex items-center justify-center text-[#252525]"
                >
                  <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5.121 17.804A9 9 0 1118.9 17.8M15 11a3 3 0 11-6 0 3 3 0 016 0z" />
                  </svg>
                </button>
                {profileOpen && (
                  <div
                    role="menu"
                    className="absolute right-0 top-full mt-2 w-56 rounded-xl border border-[#252525]/10 bg-white shadow-lg p-2 z-50"
                  >
                    <div className="px-3 py-2 border-b border-[#252525]/10">
                      <p className="text-sm font-semibold text-[#252525]">{me?.full_name || 'User'}</p>
                      <p className="text-xs text-[#252525]/60 truncate">{me?.email}</p>
                    </div>
                    <button onClick={() => router.push('/profile')} className="w-full text-left px-3 py-2 text-sm hover:bg-[#f4f6f4] rounded-lg">Profile settings</button>
                    <button onClick={handleLogout} className="w-full text-left px-3 py-2 text-sm text-red-700 hover:bg-red-50 rounded-lg">Logout</button>
                  </div>
                )}
              </div>
            </div>
          </GlassSurface>
        </header>

        <div className="flex flex-col flex-1 justify-center max-w-7xl mx-auto w-full relative z-10">
          <div className="flex flex-col lg:flex-row items-center gap-8 lg:gap-4 w-full">
            <div className="flex-1 max-w-2xl flex flex-col items-start pl-4 md:pl-12 lg:pl-16">
              <SplitText
                text="Convo-Crop"
                tag="h1"
                className="text-6xl md:text-8xl font-extrabold text-[#252525] drop-shadow-light"
                delay={50}
                duration={1.25}
                ease="power3.out"
                splitType="chars"
                from={{ opacity: 0, y: 40 }}
                to={{ opacity: 1, y: 0 }}
                threshold={0.1}
                rootMargin="-100px"
                textAlign="left"
              />

              <p className="mt-6 max-w-xl text-sm md:text-base text-[#252525] opacity-80 text-justify">
                An AI-powered assistant that helps farmers detect crop diseases early using images.
                Get instant diagnosis, treatment advice, and preventive measures anytime. Empowering
                smarter decisions, higher yields, and reduced losses.
              </p>

              <div className="mt-8 flex flex-wrap gap-4">
                <GlassSurface
                  {...heroActionGlassSurfacePreset}
                  width={160}
                  height={50}
                  onClick={() => router.push('/chat')}
                  className="cursor-pointer hover:opacity-90 transition-opacity"
                >
                  <span className="text-[#252525] font-medium text-lg">Get Started</span>
                </GlassSurface>
                <GlassSurface
                  {...heroActionGlassSurfacePreset}
                  width={160}
                  height={50}
                  onClick={() => router.push('/profile')}
                  className="cursor-pointer hover:opacity-90 transition-opacity"
                >
                  <span className="text-[#252525] font-medium text-lg">Profile</span>
                </GlassSurface>
              </div>
            </div>
          </div>
        </div>
      </div>

      <AboutSection
        teamMembers={[
          {
            name: 'Saad Hassan',
            image: '/2faa39a1-76f0-403f-8896-742ac9c4a5ab.jpg',
            linkedin: 'https://linkedin.com/in/saad-hassan',
            imageScale: 1.6,
          },
          { name: 'Qurat ul ain Fatima', image: '/a9761351-ac7e-4c32-9a7c-14fddaabfce2.jpg', linkedin: 'https://linkedin.com/in/qurat-ul-ain-fatima' },
          { name: 'Anwar Iqbal Sanjrani', image: '/1754662920733.jpg', linkedin: 'https://linkedin.com/in/anwar-iqbal-sanjrani' },
          { name: 'Dr. Asfand e yar', image: '/images (2).jpg', linkedin: 'https://linkedin.com/in/dr-asfand-e-yar' },
        ]}
      />
    </div>
  )
}
