import axios, { AxiosError, type AxiosInstance } from 'axios';
import type {
  CacheEntriesResponse,
  CacheSettingsResponse,
  CacheSettingsUpdateRequest,
  CacheStatsResponse,
  ClearCacheResponse,
  DeleteEntryResponse,
  HealthResponse,
  QueryRequest,
  QueryResponse,
} from '../types/api';

export function resolveApiBaseUrl(
  rawUrl: string | undefined,
  isProd: boolean,
): string {
  const cleaned = rawUrl?.trim().replace(/\/+$/, '') ?? '';
  if (cleaned) {
    return cleaned;
  }
  return isProd ? '' : 'http://localhost:8000';
}

export const API_BASE_URL = resolveApiBaseUrl(
  import.meta.env.VITE_API_BASE_URL,
  import.meta.env.PROD,
);

export class ApiClientError extends Error {
  status: number | null;
  isNetworkError: boolean;
  detail: string;

  constructor(message: string, status: number | null, isNetworkError: boolean, detail?: string) {
    super(message);
    this.name = 'ApiClientError';
    this.status = status;
    this.isNetworkError = isNetworkError;
    this.detail = detail ?? message;
  }
}

interface ErrorPayload {
  detail?: string | Array<{ msg?: string; loc?: Array<string | number> }>;
  message?: string;
}

export function normalizeApiError(error: unknown): ApiClientError {
  if (error instanceof ApiClientError) {
    return error;
  }

  if (axios.isAxiosError(error)) {
    const axiosErr = error as AxiosError<ErrorPayload>;
    if (!axiosErr.response) {
      return new ApiClientError(
        `Unable to reach CacheFlow backend at ${API_BASE_URL}. Verify the FastAPI server is running.`,
        null,
        true,
        axiosErr.message,
      );
    }

    const status = axiosErr.response.status;
    const data = axiosErr.response.data;
    let detail = axiosErr.message;

    if (data && typeof data === 'object') {
      if (typeof data.detail === 'string') {
        detail = data.detail;
      } else if (Array.isArray(data.detail) && data.detail.length > 0) {
        detail = data.detail
          .map((item) => {
            const path = Array.isArray(item.loc) ? item.loc.slice(1).join('.') : '';
            return path ? `${path}: ${item.msg ?? 'Invalid value'}` : (item.msg ?? 'Invalid value');
          })
          .join('; ');
      } else if (typeof data.message === 'string') {
        detail = data.message;
      }
    }

    return new ApiClientError(detail, status, false, detail);
  }

  if (error instanceof Error) {
    return new ApiClientError(error.message, null, false, error.message);
  }

  return new ApiClientError('An unexpected error occurred.', null, false);
}

export const httpClient: AxiosInstance = axios.create({
  baseURL: API_BASE_URL,
  timeout: 90000,
  headers: {
    'Content-Type': 'application/json',
  },
});

function assertApiConfigured(): void {
  if (!API_BASE_URL) {
    throw new ApiClientError(
      'VITE_API_BASE_URL is not configured. Set it to your deployed Render backend URL in Vercel Environment Variables.',
      null,
      false,
    );
  }
}

export const cacheFlowApi = {
  async getHealth(): Promise<HealthResponse> {
    assertApiConfigured();
    try {
      const response = await httpClient.get<HealthResponse>('/health', {
        validateStatus: (status) => status === 200 || status === 503,
      });
      if (!response.data || typeof response.data.status !== 'string') {
        throw new ApiClientError(
          'Received malformed health payload from backend.',
          response.status,
          false,
        );
      }
      return response.data;
    } catch (error) {
      throw normalizeApiError(error);
    }
  },

  async runQuery(payload: QueryRequest): Promise<QueryResponse> {
    assertApiConfigured();
    try {
      const response = await httpClient.post<QueryResponse>('/api/query', payload);
      return response.data;
    } catch (error) {
      throw normalizeApiError(error);
    }
  },

  async getCacheStats(): Promise<CacheStatsResponse> {
    assertApiConfigured();
    try {
      const response = await httpClient.get<CacheStatsResponse>('/api/cache/stats');
      return response.data;
    } catch (error) {
      throw normalizeApiError(error);
    }
  },

  async getCacheEntries(params?: {
    namespace?: string;
    limit?: number;
    offset?: number;
  }): Promise<CacheEntriesResponse> {
    assertApiConfigured();
    try {
      const cleanParams: Record<string, string | number> = {};
      if (params?.namespace?.trim()) {
        cleanParams.namespace = params.namespace.trim();
      }
      if (typeof params?.limit === 'number') {
        cleanParams.limit = params.limit;
      }
      if (typeof params?.offset === 'number') {
        cleanParams.offset = params.offset;
      }
      const response = await httpClient.get<CacheEntriesResponse>('/api/cache/entries', {
        params: cleanParams,
      });
      return response.data;
    } catch (error) {
      throw normalizeApiError(error);
    }
  },

  async deleteCacheEntry(entryId: string): Promise<DeleteEntryResponse> {
    assertApiConfigured();
    try {
      const response = await httpClient.delete<DeleteEntryResponse>(
        `/api/cache/entries/${encodeURIComponent(entryId)}`,
      );
      return response.data;
    } catch (error) {
      throw normalizeApiError(error);
    }
  },

  async clearCache(): Promise<ClearCacheResponse> {
    assertApiConfigured();
    try {
      const response = await httpClient.delete<ClearCacheResponse>('/api/cache/clear');
      return response.data;
    } catch (error) {
      throw normalizeApiError(error);
    }
  },

  async getCacheSettings(): Promise<CacheSettingsResponse> {
    assertApiConfigured();
    try {
      const response = await httpClient.get<CacheSettingsResponse>('/api/cache/settings');
      return response.data;
    } catch (error) {
      throw normalizeApiError(error);
    }
  },

  async updateCacheSettings(
    payload: CacheSettingsUpdateRequest,
  ): Promise<CacheSettingsResponse> {
    assertApiConfigured();
    try {
      const response = await httpClient.put<CacheSettingsResponse>('/api/cache/settings', payload);
      return response.data;
    } catch (error) {
      throw normalizeApiError(error);
    }
  },
};
