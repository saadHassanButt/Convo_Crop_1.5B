import axios from 'axios'

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000'

export interface FieldChoiceOption {
  id: string
  name: string
}

export interface ChatMessage {
  id?: string
  role: 'user' | 'assistant'
  content: string
  /** Assistant only: show field survey line + button inside the bubble */
  fieldSurveyCta?: boolean
  fieldSurveyCtaText?: string
  imageQualityIssue?: string
  /** After model reply: ask which field when user has multiple severity records */
  fieldChoicePrompt?: boolean
  fieldChoiceOptions?: FieldChoiceOption[]
  fieldChoicePromptText?: string
}

export type AreaUnit = 'm2' | 'kanal' | 'marla' | 'acre' | 'ha'

export function fieldMetricsStorageKey(sessionId: string): string {
  return `convocrop_field_metrics_${sessionId}`
}

/** Persisted when navigating to /field-severity so /chat can restore the same session */
export const CHAT_SESSION_SNAPSHOT_KEY = 'convocrop_chat_snapshot_v1'

export interface RatingCount {
  rating: number
  count: number
}

export interface FieldSample {
  quadrant_id?: number
  total_plants: number
  infected_plants: number
  rating_counts?: RatingCount[]
}

export interface FieldSamplingReport {
  field_id: string
  total_field_area: number
  area_unit: AreaUnit
  quadrat_radius_m?: number
  samples: FieldSample[]
}

export interface FieldMetricsState {
  sampling_guidance_offered?: boolean
  last_avg_incidence_pct?: number
  last_num_samples?: number
  last_estimated_infected_area_display?: string
  last_avg_severity_pct?: number
  last_estimated_infected_area_ha?: number
  last_field_area_ha?: number
  field_severity_tier?: 'low' | 'moderate' | 'high' | 'critical'
  last_detected_disease?: 'blast' | 'blight' | 'brownspot'
}

export interface FieldMetricsResult {
  per_sample_incidence_pct: number[]
  average_incidence_pct: number
  num_samples: number
  estimated_infected_area: number
  estimated_infected_area_unit: AreaUnit
  total_field_area: number
  quadrat_area_m2?: number
  per_sample_severity_pct?: number[]
  average_severity_pct?: number
  narrative: string
}

export interface FieldMetricsCalculateResponse {
  field_metrics: FieldMetricsResult
  field_metrics_state: FieldMetricsState
}

export interface ChatRequest {
  image: string
  question: string
  conversation_history?: ChatMessage[]
  max_new_tokens?: number
  field_metrics_state?: FieldMetricsState
  chat_session_id?: string
  selected_field_id?: string
  session_id?: string
  signal?: AbortSignal
}

export interface ChatResponse {
  response: string
  disease_detected?: string
  image_rejected?: boolean
  image_quality_issue?: string | null
  context_status?: string
  field_metrics?: FieldMetricsResult
  field_metrics_state?: FieldMetricsState
  sampling_guidance_appended?: boolean
  field_survey_cta?: boolean
  field_survey_cta_text?: string | null
  chat_session_id?: string
  selected_field_id?: string
  field_choice_prompt?: boolean
  field_choice_options?: FieldChoiceOption[]
  field_choice_prompt_text?: string | null
}

export interface User {
  id: string
  email: string
  full_name?: string | null
  created_at: string
}

export interface AuthResponse {
  user: User
}

export interface LoginRequest {
  email: string
  password: string
}

export interface SignupRequest extends LoginRequest {
  full_name?: string
}

export interface Field {
  id: string
  name: string
  location_label?: string | null
  area_value?: number | null
  area_unit?: AreaUnit | null
  created_at: string
  updated_at: string
}

export interface FieldAssessment {
  id: string
  field_id: string
  detected_disease?: string | null
  average_incidence_pct: number
  average_severity_pct?: number | null
  estimated_infected_area: number
  estimated_infected_area_unit: AreaUnit
  total_field_area: number
  field_severity_tier?: string | null
  narrative: string
  created_at: string
}

export interface ChatSessionItem {
  id: string
  title: string
  selected_field_id?: string | null
  image_base64?: string | null
  started_at: string
  updated_at: string
}

export interface ChatSessionDetail {
  session: ChatSessionItem
  messages: ChatSessionMessage[]
}

export interface ChatSessionMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  disease_detected?: string | null
  context_status?: string | null
  image_rejected: boolean
  image_quality_issue?: string | null
  field_survey_cta_shown: boolean
  created_at: string
}

export interface HealthResponse {
  status: string
  model_loaded: boolean
  device: string
  model_path: string
}

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 300000, // 5 minutes for CPU inference
  withCredentials: true,
  headers: {
    'Content-Type': 'application/json',
  },
})

const MAX_CHAT_RETRIES = 2
const RETRYABLE_STATUS = new Set([408, 429, 500, 502, 503, 504])

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

function shouldRetry(error: unknown): boolean {
  if (!axios.isAxiosError(error)) return false
  if (error.code === 'ERR_CANCELED') return false
  if (error.code === 'ECONNABORTED') return true
  if (!error.response) return true
  return RETRYABLE_STATUS.has(error.response.status)
}

export const checkHealth = async (): Promise<HealthResponse> => {
  const response = await api.get<HealthResponse>('/api/health')
  return response.data
}

export const sendChatMessage = async (
  request: ChatRequest
): Promise<ChatResponse> => {
  const { signal, ...rest } = request
  const payload: ChatRequest = {
    ...rest,
    conversation_history: rest.conversation_history?.map(({ role, content }) => ({
      role,
      content,
    })),
  }
  let lastError: unknown = null
  for (let attempt = 0; attempt <= MAX_CHAT_RETRIES; attempt += 1) {
    try {
      const response = await api.post<ChatResponse>('/api/chat', payload, {
        signal,
      })
      return response.data
    } catch (error) {
      lastError = error
      if (!shouldRetry(error) || attempt === MAX_CHAT_RETRIES) {
        throw error
      }
      await sleep(400 * (attempt + 1))
    }
  }
  throw lastError
}

export const calculateFieldMetrics = async (
  report: FieldSamplingReport
): Promise<FieldMetricsCalculateResponse> => {
  const response = await api.post<FieldMetricsCalculateResponse>(
    '/api/field-metrics/calculate',
    report
  )
  return response.data
}

export const signup = async (payload: SignupRequest): Promise<AuthResponse> => {
  const response = await api.post<AuthResponse>('/api/auth/signup', payload)
  return response.data
}

export const login = async (payload: LoginRequest): Promise<AuthResponse> => {
  const response = await api.post<AuthResponse>('/api/auth/login', payload)
  return response.data
}

export const logout = async (): Promise<void> => {
  await api.post('/api/auth/logout')
}

export const getMe = async (): Promise<AuthResponse> => {
  const response = await api.get<AuthResponse>('/api/auth/me')
  return response.data
}

export const getFields = async (): Promise<Field[]> => {
  const response = await api.get<Field[]>('/api/fields')
  return response.data
}

export const createField = async (payload: {
  name: string
  location_label?: string
  area_value?: number
  area_unit?: AreaUnit
}): Promise<Field> => {
  const response = await api.post<Field>('/api/fields', payload)
  return response.data
}

export const getFieldAssessments = async (fieldId: string): Promise<FieldAssessment[]> => {
  const response = await api.get<FieldAssessment[]>(`/api/fields/${fieldId}/assessments`)
  return response.data
}

export const getChatSessions = async (): Promise<ChatSessionItem[]> => {
  const response = await api.get<ChatSessionItem[]>('/api/chat-sessions')
  return response.data
}

export const getChatSession = async (chatSessionId: string): Promise<ChatSessionDetail> => {
  const response = await api.get<ChatSessionDetail>(`/api/chat-sessions/${chatSessionId}`)
  return response.data
}

export const uploadImageAndChat = async (
  file: File,
  question: string,
  maxNewTokens: number = 200
): Promise<ChatResponse> => {
  const formData = new FormData()
  formData.append('file', file)
  formData.append('question', question)
  formData.append('max_new_tokens', maxNewTokens.toString())

  const response = await api.post<ChatResponse>('/api/upload', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
  })
  return response.data
}
