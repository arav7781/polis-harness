import { Nav } from "@/components/landing/Nav";
import { Hero } from "@/components/landing/Hero";
import { Providers } from "@/components/landing/Providers";
import { Stack } from "@/components/landing/Stack";
import { Bento } from "@/components/landing/Bento";
import { HowItWorks } from "@/components/landing/HowItWorks";
import { Memory } from "@/components/landing/Memory";
import { SelfHost } from "@/components/landing/SelfHost";
import { Compare } from "@/components/landing/Compare";
import { FinalCta, Footer } from "@/components/landing/Closing";
import { LandingMotion } from "@/components/landing/Motion";

/** The public landing page. Server-rendered, no client JavaScript of its own. */
export default function Home() {
  return (
    <>
      <LandingMotion />
      <a href="#main"
         className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-lg focus:bg-ink focus:px-3 focus:py-2 focus:text-paper">
        Skip to content
      </a>
      <Nav />
      <main id="main">
        <Hero />
        <Providers />
        <Stack />
        <Bento />
        <HowItWorks />
        <Memory />
        <SelfHost />
        <Compare />
        <FinalCta />
      </main>
      <Footer />
    </>
  );
}
