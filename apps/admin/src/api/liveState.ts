import { createContext, useContext } from 'react';

export type LiveStatus = 'off' | 'connecting' | 'live' | 'reconnecting';

/** Orgs whose live stream is connected right now. Polling fallbacks in queries.ts skip them. */
const connected = new Set<string>();

export const isLive = (orgId: string) => connected.has(orgId);
export const markLive = (orgId: string, on: boolean) =>
  on ? connected.add(orgId) : connected.delete(orgId);

export const LiveContext = createContext<LiveStatus>('off');
/** Whether this org's screens are receiving pushed updates (`off` on demo data). */
export const useLiveStatus = () => useContext(LiveContext);
