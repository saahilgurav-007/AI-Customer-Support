import type { Metadata } from "next";
import { StaffApp } from "@/components/StaffApp";

const appName = process.env.NEXT_PUBLIC_APP_NAME || "DMax Assistant";

export const metadata: Metadata = {
  title: `Staff Portal — ${appName}`,
  description: `Staff ticket management portal for ${appName}.`,
};

export default function StaffPage() {
  return <StaffApp />;
}
