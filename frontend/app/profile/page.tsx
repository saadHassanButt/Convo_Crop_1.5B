'use client'

import { useEffect, useState } from 'react'
import { useRouter } from 'next/navigation'
import { getMe, logout, User } from '@/lib/api'

export default function ProfilePage() {
  const router = useRouter()
  const [me, setMe] = useState<User | null>(null)

  useEffect(() => {
    async function loadMe() {
      try {
        const res = await getMe()
        setMe(res.user)
      } catch {
        router.replace('/login')
      }
    }
    loadMe()
  }, [router])

  async function handleLogout() {
    await logout()
    router.replace('/login')
  }

  return (
    <main className="min-h-screen bg-[#ebebeb] flex items-center justify-center px-4">
      <div className="w-full max-w-lg rounded-2xl border border-[#252525]/10 bg-white/70 p-6 space-y-4">
        <h1 className="text-2xl font-bold text-[#252525]">Profile settings</h1>
        <div className="rounded-xl border border-[#252525]/10 p-4 bg-white">
          <p className="text-xs uppercase text-[#252525]/60">Name</p>
          <p className="text-sm font-semibold text-[#252525]">{me?.full_name || 'N/A'}</p>
          <p className="text-xs uppercase text-[#252525]/60 mt-3">Email</p>
          <p className="text-sm font-semibold text-[#252525]">{me?.email || 'N/A'}</p>
        </div>
        <div className="flex gap-3">
          <button type="button" onClick={() => router.push('/home')} className="rounded-lg border border-[#252525]/20 px-4 py-2 text-sm text-[#252525]">Back home</button>
          <button type="button" onClick={handleLogout} className="rounded-lg bg-red-600 px-4 py-2 text-sm text-white">Logout</button>
        </div>
      </div>
    </main>
  )
}
