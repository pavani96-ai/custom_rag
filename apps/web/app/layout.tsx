import type { ReactNode } from "react";

// Fonts are bundled from npm (Fontsource), so builds never fetch from Google.
// Plex Sans carries the interface, the answers and the headings.
import "@fontsource-variable/ibm-plex-sans";
import "@fontsource-variable/source-serif-4";

import "./globals.css";
import { AuthGate } from "./components/auth-gate";

export const metadata = {
  title: "Knowledge Studio",
  description: "Ask questions of your documents and check every answer against its source.",
};

/**
 * Root layout for the workspace UI.
 * @param props.children The page content rendered inside the layout.
 */
export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>
        <AuthGate>{children}</AuthGate>
      </body>
    </html>
  );
}
