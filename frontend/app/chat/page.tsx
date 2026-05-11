'use client'

import { Suspense, useEffect, useMemo, useRef, useState } from 'react'
import Image from 'next/image'
import { useRouter } from 'next/navigation'
import GlassSurface from '@/components/GlassSurface'
import GlassPillButton from '@/components/GlassPillButton'
import ImageUpload from '@/components/ImageUpload'
import MessageList from '@/components/MessageList'
import {
  ChatMessage,
  ChatSessionDetail,
  ChatSessionItem,
  Field,
  FieldMetricsState,
  getChatSession,
  getChatSessions,
  getFields,
  getMe,
  logout,
  sendChatMessage,
  User,
} from '@/lib/api'
import { getNextPromptSuggestions } from '@/lib/nextPromptSuggestions'
import { CONVOCROP_LOGO_SRC } from '@/lib/assets'

interface LocalChatSession extends ChatSessionItem {
  messages: ChatMessage[]
  image: string | null
  imageRejected: boolean
  /** Echo from last /api/chat response for guidance compaction */
  fieldMetricsEcho?: FieldMetricsState
}

const MODEL_PROGRESS_STEPS = [
  'Analyzing image',
  'Detecting severity',
  'Checking visual disease markers',
  'Fetching agronomy guidance',
  'Cross-validating field context',
  'Confirming disease hypothesis',
  'Finalizing response',
]

function ChatLoadingFallback() {
  return <div className="h-screen w-screen flex items-center justify-center bg-[#ebebeb]">Loading...</div>
}

function ChatPageInner() {
  const router = useRouter()
  const [ready, setReady] = useState(false)
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [sessions, setSessions] = useState<LocalChatSession[]>([])
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null)
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [currentImage, setCurrentImage] = useState<string | null>(null)
  const [input, setInput] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [fields, setFields] = useState<Field[]>([])
  const [me, setMe] = useState<User | null>(null)
  const [profileOpen, setProfileOpen] = useState(false)
  const [modelProgressIndex, setModelProgressIndex] = useState(0)
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  const activeSession = sessions.find((s) => s.id === activeSessionId) ?? null
  const hasMessages = messages.length > 0
  const suggestedPrompts = useMemo(() => getNextPromptSuggestions(messages, 2), [messages])
  const currentImageDataUrl = useMemo(
    () => (currentImage ? `data:image/jpeg;base64,${currentImage}` : null),
    [currentImage],
  )
  const activeFieldLabel = useMemo(() => {
    const id = activeSession?.selected_field_id
    if (!id) return null
    return fields.find((f) => f.id === id)?.name ?? null
  }, [activeSession?.selected_field_id, fields])
  const activeProgressLabel = MODEL_PROGRESS_STEPS[modelProgressIndex % MODEL_PROGRESS_STEPS.length]

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, isLoading])

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 120)}px`
    }
  }, [input])

  useEffect(() => {
    if (!isLoading) {
      setModelProgressIndex(0)
      return
    }
    const timer = window.setInterval(() => {
      setModelProgressIndex((prev) => (prev + 1) % MODEL_PROGRESS_STEPS.length)
    }, 1300)
    return () => window.clearInterval(timer)
  }, [isLoading])

  useEffect(() => {
    async function boot() {
      try {
        const auth = await getMe()
        setMe(auth.user)
        const [fieldRows, sessionRows] = await Promise.all([getFields(), getChatSessions()])
        setFields(fieldRows)
        const hydrated: LocalChatSession[] = []
        for (const item of sessionRows) {
          const detail: ChatSessionDetail = await getChatSession(item.id)
          hydrated.push({
            ...item,
            image: detail.session.image_base64 ?? item.image_base64 ?? null,
            messages: detail.messages.map((m) => ({
              id: m.id,
              role: m.role,
              content: m.content,
              imageQualityIssue: m.image_quality_issue ?? undefined,
              fieldSurveyCta: m.field_survey_cta_shown,
            })),
            imageRejected: detail.messages.some((m) => m.image_rejected),
          })
        }
        setSessions(hydrated)
        if (hydrated.length > 0) {
          setActiveSessionId(hydrated[0].id)
          setMessages(hydrated[0].messages)
          setCurrentImage(hydrated[0].image)
        }
        setReady(true)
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

  function createNewChat() {
    const id = crypto.randomUUID()
    const session: LocalChatSession = {
      id,
      title: 'New Chat',
      selected_field_id: null,
      started_at: new Date().toISOString(),
      updated_at: new Date().toISOString(),
      messages: [],
      image: null,
      imageRejected: false,
    }
    setSessions((prev) => [session, ...prev])
    setActiveSessionId(id)
    setMessages([])
    setCurrentImage(null)
    setError(null)
  }

  function handleSelectChatField(fieldId: string) {
    if (!activeSessionId) return
    setMessages((prev) => {
      const next = prev.map((m) =>
        m.role === 'assistant' && m.fieldChoicePrompt
          ? {
              ...m,
              fieldChoicePrompt: false,
              fieldChoiceOptions: undefined,
              fieldChoicePromptText: undefined,
            }
          : m,
      )
      setSessions((sess) =>
        sess.map((s) =>
          s.id === activeSessionId ? { ...s, selected_field_id: fieldId, messages: next } : s,
        ),
      )
      return next
    })
  }

  function switchSession(id: string) {
    const target = sessions.find((s) => s.id === id)
    if (!target) return
    setActiveSessionId(id)
    setMessages(target.messages)
    setCurrentImage(target.image)
    setError(null)
  }

  async function handleSend() {
    if (!activeSession || !currentImage || !input.trim() || isLoading) return
    const question = input.trim()
    const userMsg: ChatMessage = { role: 'user', content: question }
    const history = messages.map((m) => ({ role: m.role, content: m.content }))
    const nextMessages = [...messages, userMsg]
    setMessages(nextMessages)
    setInput('')
    setIsLoading(true)
    setError(null)
    try {
      const response = await sendChatMessage({
        image: currentImage,
        question,
        conversation_history: history,
        max_new_tokens: 64,
        chat_session_id: activeSession.id,
        selected_field_id: activeSession.selected_field_id ?? undefined,
        field_metrics_state: activeSession.fieldMetricsEcho,
      })
      const assistant: ChatMessage = {
        role: 'assistant',
        content: response.response,
        fieldSurveyCta: response.field_survey_cta,
        fieldSurveyCtaText: response.field_survey_cta_text ?? undefined,
        imageQualityIssue: response.image_quality_issue ?? undefined,
        fieldChoicePrompt: response.field_choice_prompt,
        fieldChoiceOptions: response.field_choice_options,
        fieldChoicePromptText: response.field_choice_prompt_text ?? undefined,
      }
      const merged = [...nextMessages, assistant]
      setMessages(merged)
      setSessions((prev) =>
        prev.map((s) =>
          s.id === activeSession.id
            ? {
                ...s,
                title: s.messages.length === 0 ? question.slice(0, 40) : s.title,
                messages: merged,
                image: currentImage,
                imageRejected: response.image_rejected === true,
                selected_field_id: response.selected_field_id ?? s.selected_field_id,
                fieldMetricsEcho: response.field_metrics_state ?? s.fieldMetricsEcho,
              }
            : s,
        ),
      )
    } catch (e: unknown) {
      const msg =
        e && typeof e === 'object' && 'response' in e
          ? (e as { response?: { data?: { detail?: string } } }).response?.data?.detail
          : null
      setError(typeof msg === 'string' ? msg : 'Unable to send message.')
      setMessages(messages)
    } finally {
      setIsLoading(false)
    }
  }

  if (!ready) {
    return <ChatLoadingFallback />
  }

  return (
    <div className="h-screen w-screen overflow-hidden relative flex">
      <div className="fixed inset-0 z-0 bg-[#ebebeb]" />
      <aside className={`relative z-20 flex flex-col h-full transition-all duration-300 ${sidebarOpen ? 'w-64' : 'w-0'} overflow-hidden shrink-0`}>
        <div className="flex flex-col h-full w-64 border-r border-[#252525]/12 bg-[#e0e0e0]">
          <div className="px-3 pt-4 pb-1">
            <button
              type="button"
              onClick={() => router.push('/home')}
              className="flex items-center gap-2 w-full text-left text-sm font-medium text-[#252525]/75 hover:text-[#252525] transition-colors"
            >
              <svg className="w-4 h-4 shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden>
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 19l-7-7 7-7" />
              </svg>
              Back to home
            </button>
          </div>
          <div className="px-4 pt-2 pb-3 flex items-center gap-2">
            <div className="relative w-32 h-8 cursor-pointer" onClick={() => router.push('/home')}>
              <Image src={CONVOCROP_LOGO_SRC} alt="Convo Crop" fill sizes="128px" className="object-contain" priority />
            </div>
          </div>
          <div className="px-3 pb-3">
            <GlassPillButton onClick={createNewChat} type="button">
              New Chat
            </GlassPillButton>
          </div>
          <div className="flex-1 overflow-y-auto px-3 space-y-1 min-h-0">
            {sessions.map((session) => (
              <button
                key={session.id}
                onClick={() => switchSession(session.id)}
                className={`w-full text-left px-3 py-2.5 rounded-lg text-sm truncate transition-colors ${session.id === activeSessionId ? 'bg-[#00a71b]/15 text-[#252525] font-medium' : 'text-[#252525]/70 hover:bg-[#252525]/5'}`}
              >
                {session.title}
              </button>
            ))}
          </div>
          <div className="relative shrink-0 p-3 border-t border-[#252525]/10 flex items-center gap-2">
            <button
              type="button"
              aria-expanded={profileOpen}
              aria-haspopup="menu"
              onClick={(e) => {
                e.stopPropagation()
                setProfileOpen((p) => !p)
              }}
              className="shrink-0 w-9 h-9 rounded-full bg-white/70 border border-[#252525]/15 flex items-center justify-center text-[#252525] hover:bg-white/90 transition-colors"
            >
              <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5.121 17.804A9 9 0 1118.9 17.8M15 11a3 3 0 11-6 0 3 3 0 016 0z" />
              </svg>
            </button>
            <p className="text-[10px] leading-snug text-[#252525]/55 flex-1 min-w-0">
              AI can make mistakes, always consult an agronomist before taking any action.
            </p>
            {profileOpen && (
              <div
                role="menu"
                className="absolute bottom-full left-0 mb-2 w-56 rounded-xl border border-[#252525]/10 bg-white shadow-lg p-2 z-50"
              >
                <div className="px-3 py-2 border-b border-[#252525]/10">
                  <p className="text-sm font-semibold text-[#252525]">{me?.full_name || 'User'}</p>
                  <p className="text-xs text-[#252525]/60 truncate">{me?.email}</p>
                </div>
                <button
                  type="button"
                  onClick={() => router.push('/profile')}
                  className="w-full text-left px-3 py-2 text-sm hover:bg-[#f4f6f4] rounded-lg"
                >
                  Profile settings
                </button>
                <button
                  type="button"
                  onClick={handleLogout}
                  className="w-full text-left px-3 py-2 text-sm text-red-700 hover:bg-red-50 rounded-lg"
                >
                  Logout
                </button>
              </div>
            )}
          </div>
        </div>
      </aside>
      <main className="relative z-10 flex-1 flex flex-col h-full min-w-0">
        <div className="flex items-center gap-3 px-4 py-3 shrink-0 flex-wrap">
          <button onClick={() => setSidebarOpen(!sidebarOpen)} className="p-2 rounded-lg hover:bg-[#252525]/5 transition-colors text-[#252525]/60">
            <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 6h16M4 12h16M4 18h16" /></svg>
          </button>
          {activeSession && <h2 className="text-sm font-medium text-[#252525]/70 truncate min-w-0 flex-1">{activeSession.title}</h2>}
          {activeSession && (
            <div className="flex items-center gap-2 min-w-0 shrink">
              {activeFieldLabel ? (
                <span className="text-xs text-[#252525]/75 truncate max-w-[min(220px,42vw)]" title={activeFieldLabel}>
                  {activeFieldLabel}
                </span>
              ) : (
                <span className="text-xs text-[#252525]/50 hidden sm:inline">No field linked</span>
              )}
              <button
                type="button"
                className="text-xs border px-3 py-1.5 rounded-lg border-[#252525]/20 text-[#252525]/80 shrink-0"
                onClick={() =>
                  router.push(
                    activeSession.selected_field_id
                      ? `/field-severity?fieldId=${encodeURIComponent(activeSession.selected_field_id)}`
                      : '/field-severity',
                  )
                }
              >
                Field Severity
              </button>
            </div>
          )}
        </div>
        <div className="flex-1 overflow-y-auto px-4 md:px-8 lg:px-16">
          {!activeSession ? (
            <div className="h-full flex items-center justify-center">Start a new chat</div>
          ) : !currentImage && !hasMessages ? (
            <div className="flex flex-col items-center justify-center h-full max-w-lg mx-auto gap-4">
              <h3 className="text-xl font-bold text-[#252525] mb-2">Upload a Plant Image</h3>
              <ImageUpload onImageSelect={setCurrentImage} />
            </div>
          ) : (
            <div className="max-w-3xl mx-auto py-4">
              {!currentImage && hasMessages && (
                <div className="mb-4 rounded-2xl border border-[#252525]/10 bg-white/35 p-3 sm:p-4">
                  <p className="text-sm font-medium text-[#252525]/80 mb-2">
                    This chat history is loaded. Upload an image to continue this conversation.
                  </p>
                  <ImageUpload onImageSelect={setCurrentImage} />
                </div>
              )}
              {currentImageDataUrl && (
                <div className="mb-4 rounded-2xl border border-[#252525]/10 bg-white/40 p-3 sm:p-4">
                  <p className="text-xs font-semibold uppercase tracking-wide text-[#252525]/55 mb-2">Uploaded image</p>
                  <div className="flex justify-center">
                    <img
                      src={currentImageDataUrl}
                      alt="Uploaded crop sample"
                      className="w-full max-w-[220px] sm:max-w-[260px] max-h-44 object-contain rounded-xl border border-[#252525]/10 bg-white/70"
                    />
                  </div>
                </div>
              )}
              {error && <div className="bg-red-50 border-l-4 border-red-500 text-red-700 p-3 mb-4 rounded text-sm">{error}</div>}
              <MessageList
                messages={messages}
                onOpenFieldSurvey={() => router.push('/field-severity')}
                onSelectChatField={handleSelectChatField}
                suggestedPrompts={suggestedPrompts}
                onSuggestionClick={(prompt) => setInput(prompt)}
              />
              {isLoading && (
                <div className="mt-3 w-full flex justify-start">
                  <div className="inline-flex items-center gap-3 rounded-xl border border-[#252525]/10 bg-white/70 px-3 py-2.5 backdrop-blur-md">
                    <div className="relative w-5 h-5 animate-spin">
                      <Image src="/logos/favicon.png" alt="" fill sizes="20px" className="object-contain" />
                    </div>
                    <div className="text-xs sm:text-sm text-[#252525]/75">
                      <span className="font-semibold text-[#252525]/85">{activeProgressLabel}</span>
                      <span className="animate-pulse">...</span>
                    </div>
                  </div>
                </div>
              )}
              <div ref={messagesEndRef} />
            </div>
          )}
        </div>
        {activeSession && currentImage && (
          <div className="shrink-0 px-4 md:px-8 lg:px-16 pb-4 pt-2">
            <div className="max-w-3xl mx-auto">
              <GlassSurface width="100%" height={56} borderRadius={16} className="overflow-hidden">
                <div className="flex items-center w-full h-full px-4 gap-3">
                  <textarea
                    ref={textareaRef}
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' && !e.shiftKey) {
                        e.preventDefault()
                        handleSend()
                      }
                    }}
                    placeholder="Ask about this plant..."
                    disabled={isLoading}
                    rows={1}
                    className="flex-1 bg-transparent text-[#252525] placeholder-[#252525]/40 text-sm font-medium focus:outline-none resize-none disabled:opacity-50 leading-normal"
                    style={{ maxHeight: '80px' }}
                  />
                  <button onClick={handleSend} disabled={isLoading || !input.trim()} className="shrink-0 w-9 h-9 flex items-center justify-center rounded-full bg-[#00a71b] hover:bg-[#00a71b]/90 disabled:opacity-30 disabled:cursor-not-allowed transition-colors">
                    <svg className="w-4 h-4 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M5 12h14M12 5l7 7-7 7" /></svg>
                  </button>
                </div>
              </GlassSurface>
            </div>
          </div>
        )}
      </main>

    </div>
  )
}

export default function ChatPage() {
  return (
    <Suspense fallback={<ChatLoadingFallback />}>
      <ChatPageInner />
    </Suspense>
  )
}
