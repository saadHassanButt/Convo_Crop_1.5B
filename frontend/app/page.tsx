'use client'

import LoginScreen from '@/components/auth/LoginScreen'
import { getMe } from '@/lib/api'
import { useRouter } from 'next/navigation'
import { useEffect, useState } from 'react'

export default function EntryPage() {
  const router = useRouter()
  const [checking, setChecking] = useState(true)

  useEffect(() => {
    async function checkSession() {
      try {
        await getMe()
        router.replace('/home')
      } catch {
        setChecking(false)
      }
    }
    checkSession()
  }, [router])

  if (checking) {
    return (
      <main className="min-h-screen min-h-[100dvh] bg-[#ebebeb] flex items-center justify-center">
        <p className="text-[#252525]/70 text-sm">Checking session...</p>
      </main>
    )
  }

  return <LoginScreen />
}