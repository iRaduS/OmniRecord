-- CreateEnum
CREATE TYPE "submission_source" AS ENUM ('fan', 'organizer');

-- AlterTable
ALTER TABLE "submissions" ADD COLUMN     "source" "submission_source" NOT NULL DEFAULT 'fan',
ADD COLUMN     "uploaded_by" UUID,
ALTER COLUMN "upload_link_id" DROP NOT NULL,
ALTER COLUMN "consent_version_id" DROP NOT NULL,
ALTER COLUMN "consent_accepted_at" DROP NOT NULL;

-- AddForeignKey
ALTER TABLE "submissions" ADD CONSTRAINT "submissions_uploaded_by_fkey" FOREIGN KEY ("uploaded_by") REFERENCES "users"("id") ON DELETE SET NULL ON UPDATE CASCADE;

-- Fan submissions keep their upload link and accepted consent; only organizer uploads go without.
-- (Prisma doesn't model CHECK constraints; it leaves this one alone.)
ALTER TABLE "submissions" ADD CONSTRAINT "submissions_fan_link_and_consent" CHECK (
  "source" = 'organizer'
  OR ("upload_link_id" IS NOT NULL AND "consent_version_id" IS NOT NULL AND "consent_accepted_at" IS NOT NULL)
);
