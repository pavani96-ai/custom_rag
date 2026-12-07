import type { ReactNode } from "react";

// Fonts are bundled from npm (Fontsource), so builds never fetch from Google.
// Plex Sans carries the interface; Source Serif carries answers and headings.
import "@fontsource-variable/ibm-plex-sans";
import "@fontsource-variable/source-serif-4";

import "./globals.css";

export const metadata = {
  title: "Evidence desk",
  description: "Ask questions of your documents and check every answer against its source.",
};

/**
 * Root layout for the workspace UI.
 * @param props.children The page content rendered inside the layout.
 */
export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
