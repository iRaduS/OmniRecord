// Seeds data every environment needs. Idempotent: safe to run again.
import { PrismaClient } from '@prisma/client';

const CONSENT_VERSION = '2026-12-12.1';
const CONSENT_TEXT = `DRAFT, legal wording to be confirmed (docs/ROADMAP.md, open question 7).

By uploading, you confirm that you filmed these clips yourself (or with the people you list), and you allow the event organizer and the artist to use them, edited and combined with other fans' clips, in videos they publish, with credit where possible. Your clips are processed by automated systems, including AI models, to create and evaluate edits. Your name and email are used to credit you and to contact you about your clips, and are never sold.`;

async function main() {
  const prisma = new PrismaClient();
  try {
    await prisma.consentVersion.upsert({
      where: { version: CONSENT_VERSION },
      update: {},
      create: { version: CONSENT_VERSION, text: CONSENT_TEXT },
    });
    console.log(`Seeded consent version ${CONSENT_VERSION}.`);
  } finally {
    await prisma.$disconnect();
  }
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
