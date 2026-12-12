import type { Member, OrgRole } from '@omnirecord/contracts';

/** A membership row with its user, as the admin shows it. */
export function toMember(m: {
  userId: string;
  role: OrgRole;
  createdAt: Date;
  user: { email: string; displayName: string };
}): Member {
  return {
    userId: m.userId,
    email: m.user.email,
    displayName: m.user.displayName,
    role: m.role,
    joinedAt: m.createdAt.toISOString(),
  };
}
