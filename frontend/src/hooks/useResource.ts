import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiError } from '@/lib/api';
import { activeWorkspace } from '@/lib/session';

// The last good response per screen, kept for the life of the tab. A screen
// reopened from the sidebar shows what it showed before and refreshes
// underneath, instead of blanking to a spinner for data seen seconds ago.
// Keys carry the workspace so one workspace never paints another's numbers.
const remembered = new Map<string, unknown>();

export interface Resource<T> {
  data: T | undefined;
  error: string | undefined;
  /** True only on the first load, so a poll does not blank the screen. */
  loading: boolean;
  refreshing: boolean;
  reload: () => void;
}

/**
 * Fetches once and re-fetches when `deps` change, optionally on an interval.
 *
 * Every screen in this app reads live evaluation data, and every one of them has
 * three states worth distinguishing: never loaded, loaded-and-refreshing, and
 * failed. Collapsing them is how a stale number ends up presented as current.
 */
export function useResource<T>(
  fetcher: () => Promise<T>,
  deps: unknown[],
  options: {
    pollMs?: number;
    enabled?: boolean;
    pollWhile?: (data: T) => boolean;
    /** Names this read so a later visit can show the previous result while it refreshes. */
    cacheKey?: string;
  } = {},
): Resource<T> {
  const { pollMs, enabled = true, cacheKey } = options;
  const storeKey = cacheKey ? `${activeWorkspace() ?? ''}|${cacheKey}` : undefined;
  const recall = () => (storeKey ? (remembered.get(storeKey) as T | undefined) : undefined);
  const [data, setData] = useState<T | undefined>(recall);
  const [error, setError] = useState<string | undefined>(undefined);
  const [loading, setLoading] = useState(() => enabled && recall() === undefined);
  const [refreshing, setRefreshing] = useState(false);
  const [nonce, setNonce] = useState(0);

  // Keeps the effect from depending on a function identity the caller
  // re-creates on every render.
  const fetcherRef = useRef(fetcher);
  fetcherRef.current = fetcher;
  const pollWhileRef = useRef(options.pollWhile);
  pollWhileRef.current = options.pollWhile;

  useEffect(() => {
    const previous = storeKey ? (remembered.get(storeKey) as T | undefined) : undefined;
    setData(previous);
    setError(undefined);
    setLoading(enabled && previous === undefined);
    setRefreshing(false);
    if (!enabled) {
      return;
    }

    let cancelled = false;
    let loaded = previous !== undefined;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const fetchCurrent = fetcherRef.current;

    const run = async () => {
      let continuePolling = true;
      if (loaded) setRefreshing(true);
      try {
        const result = await fetchCurrent();
        if (cancelled) return;
        setData(result);
        if (storeKey) remembered.set(storeKey, result);
        setError(undefined);
        continuePolling = pollWhileRef.current?.(result) ?? true;
      } catch (err) {
        if (cancelled) return;
        setError(err instanceof ApiError ? err.message : 'Something went wrong.');
      } finally {
        if (!cancelled) {
          loaded = true;
          setLoading(false);
          setRefreshing(false);
          // Wait for each response before polling again. This prevents a slow
          // network from building an ever-growing stack of stale reads.
          if (pollMs && continuePolling) timer = setTimeout(run, pollMs);
        }
      }
    };

    void run();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, pollMs, enabled, nonce, storeKey]);

  const reload = useCallback(() => setNonce((n) => n + 1), []);

  return { data, error, loading, refreshing, reload };
}
