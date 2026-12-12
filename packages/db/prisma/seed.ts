// Seeds data every environment needs. Idempotent: safe to run again.
import { Algorithm, hash, verify } from '@node-rs/argon2';
import { PrismaClient } from '@prisma/client';

const CONSENT_VERSION = '2026-12-12.1';
const CONSENT_TEXT = `DRAFT, legal wording to be confirmed (docs/ROADMAP.md, open question 7).

By uploading, you confirm that you filmed these clips yourself (or with the people you list), and you allow the event organizer and the artist to use them, edited and combined with other fans' clips, in videos they publish, with credit where possible. Your clips are processed by automated systems, including AI models, to create and evaluate edits. Your name and email are used to credit you and to contact you about your clips, and are never sold.`;

const DEMO_ORG = { name: 'OmniRecord Demo', slug: 'omnirecord-demo', kind: 'organizer' as const };

/**
 * The demo org and its owner. The password comes from SEED_DEMO_PASSWORD (yarn env:init generates
 * one) and is never hard-coded; without it the user is skipped. A changed password is applied on
 * the next run.
 */
async function seedDemo(prisma: PrismaClient): Promise<void> {
  const org = await prisma.organization.upsert({
    where: { slug: DEMO_ORG.slug },
    update: {},
    create: DEMO_ORG,
  });
  console.log(`Seeded org ${org.name}.`);

  const email = (process.env.SEED_DEMO_EMAIL ?? 'demo@omnirecord.local').trim().toLowerCase();
  const password = process.env.SEED_DEMO_PASSWORD ?? '';
  if (password.length < 8) {
    console.log('SEED_DEMO_PASSWORD is not set (8+ characters): skipped the demo user.');
    return;
  }
  const existing = await prisma.user.findUnique({ where: { email } });
  let userId: string;
  if (!existing) {
    const created = await prisma.user.create({
      data: {
        email,
        displayName: 'Demo Organizer',
        passwordHash: await hash(password, { algorithm: Algorithm.Argon2id }),
      },
    });
    userId = created.id;
  } else {
    userId = existing.id;
    if (!(await verify(existing.passwordHash, password).catch(() => false))) {
      await prisma.user.update({
        where: { id: existing.id },
        data: { passwordHash: await hash(password, { algorithm: Algorithm.Argon2id }) },
      });
    }
  }
  await prisma.membership.upsert({
    where: { orgId_userId: { orgId: org.id, userId } },
    update: { role: 'owner' },
    create: { orgId: org.id, userId, role: 'owner' },
  });
  console.log(`Seeded demo user ${email} as owner of ${org.name}.`);
}

async function main() {
  const prisma = new PrismaClient();
  try {
    await prisma.consentVersion.upsert({
      where: { version: CONSENT_VERSION },
      update: {},
      create: { version: CONSENT_VERSION, text: CONSENT_TEXT },
    });
    console.log(`Seeded consent version ${CONSENT_VERSION}.`);
    await seedDemo(prisma);
  } finally {
    await prisma.$disconnect();
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
