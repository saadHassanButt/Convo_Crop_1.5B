'use client'

import AuthSplitShell from '@/components/auth/AuthSplitShell'
import { GlassAuthButton } from '@/components/auth/GlassAuthButton'
import { GlassAuthLink } from '@/components/auth/GlassAuthLink'
import { signup } from '@/lib/api'
import { useRouter } from 'next/navigation'
import { FormEvent, useState } from 'react'

export default function SignupScreen() {
  const router = useRouter()
  const [firstName, setFirstName] = useState('')
  const [lastName, setLastName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)

  async function handleSubmit(e: FormEvent) {
    e.preventDefault()
    setLoading(true)
    setError(null)
    const full_name = [firstName.trim(), lastName.trim()].filter(Boolean).join(' ') || undefined
    try {
      await signup({ full_name, email, password })
      router.replace('/home')
    } catch (err: unknown) {
      const msg =
        err && typeof err === 'object' && 'response' in err
          ? (err as { response?: { data?: { detail?: string } } }).response?.data?.detail
          : null
      setError(typeof msg === 'string' ? msg : 'Signup failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <AuthSplitShell>
      <form onSubmit={handleSubmit} suppressHydrationWarning className="text-center space-y-6">
        <h1 className="text-2xl md:text-3xl font-bold text-[#252525] mb-2">Sign up now</h1>
        <p className="text-sm text-[#252525]/65">Create an account to continue.</p>

        <div className="space-y-4 text-left">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <label className="block">
              <span className="mb-1.5 block text-xs font-medium uppercase tracking-wide text-[#252525]/55">
                First name
              </span>
              <input
                suppressHydrationWarning
                value={firstName}
                onChange={(e) => setFirstName(e.target.value)}
                type="text"
                autoComplete="given-name"
                className="w-full rounded-xl border border-[#252525]/12 bg-white/50 px-3.5 py-3 text-[#252525] outline-none ring-[#1266f1]/30 placeholder:text-[#252525]/35 focus:border-[#1266f1]/40 focus:ring-2"
                placeholder="First name"
              />
            </label>
            <label className="block">
              <span className="mb-1.5 block text-xs font-medium uppercase tracking-wide text-[#252525]/55">
                Last name
              </span>
              <input
                suppressHydrationWarning
                value={lastName}
                onChange={(e) => setLastName(e.target.value)}
                type="text"
                autoComplete="family-name"
                className="w-full rounded-xl border border-[#252525]/12 bg-white/50 px-3.5 py-3 text-[#252525] outline-none ring-[#1266f1]/30 placeholder:text-[#252525]/35 focus:border-[#1266f1]/40 focus:ring-2"
                placeholder="Last name"
              />
            </label>
          </div>
          <label className="block">
            <span className="mb-1.5 block text-xs font-medium uppercase tracking-wide text-[#252525]/55">
              Email address
            </span>
            <input
              suppressHydrationWarning
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              type="email"
              autoComplete="email"
              required
              className="w-full rounded-xl border border-[#252525]/12 bg-white/50 px-3.5 py-3 text-[#252525] outline-none ring-[#1266f1]/30 placeholder:text-[#252525]/35 focus:border-[#1266f1]/40 focus:ring-2"
              placeholder="you@example.com"
            />
          </label>
          <label className="block">
            <span className="mb-1.5 block text-xs font-medium uppercase tracking-wide text-[#252525]/55">
              Password
            </span>
            <input
              suppressHydrationWarning
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              type="password"
              autoComplete="new-password"
              required
              minLength={6}
              className="w-full rounded-xl border border-[#252525]/12 bg-white/50 px-3.5 py-3 text-[#252525] outline-none ring-[#1266f1]/30 placeholder:text-[#252525]/35 focus:border-[#1266f1]/40 focus:ring-2"
              placeholder="At least 6 characters"
            />
          </label>
        </div>

        {error && (
          <p className="text-left text-sm text-red-700" role="alert">
            {error}
          </p>
        )}

        <GlassAuthButton type="submit" disabled={loading}>
          {loading ? 'Creating account...' : 'Sign up'}
        </GlassAuthButton>

        <div className="text-sm text-[#252525]/70 flex flex-wrap items-center justify-center gap-x-1.5 gap-y-2">
          <span>Already have an account</span>
          <GlassAuthLink href="/login">Log in</GlassAuthLink>
        </div>
      </form>
    </AuthSplitShell>
  )
}
