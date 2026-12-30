---
title: Why I started (and stopped) building a mobile app
description: What I've spent much time this year building, how agentic development affected the process / me and some lessons learned
tags: ['Writing', 'Coding']
date: 2026-12-21
layout: layouts/post.njk
eleventyNavigation:
  key: why_i_started_and_stopped_building_a_mobile_app
  parent: writing
---

## Introduction

I've been building a mobile app as a little side-project for the last year—furiously coding into the wee hours because I believed in the *why* of what I was bringing into the world. But unfortunately, in June, progress slowed. How come?

Partly, because I wanted to go outside...only proper gremlins are spending their summers glued to a screen! More pertinently, in April, I was finally beguiled by the Claude Code hype-train. I started firing off feature-implementations from my phone—speaking code into existence. And I caught the bug, enthralled.

But agentic development was a new skill. I was naive. I started to let this rot slip into a codebase that I'd nurtured from birth. By May, I'd divorced myself from my own creation. My reduced cognitive input directly lowered my capacity to care—about the very product that I believed in.

So, how did this happen? And what have I learnt from the process?

## The Why

It's obvious that Web 2.0 has been a disaster. The [kids are depressed and anxious](https://www.anxiousgeneration.com/research/HaidtRausch_WHR_2026_Jan14.pdf). Your Mum is [addicted to Facebook reels](https://pubmed.ncbi.nlm.nih.gov/33550200/#:~:text=Subgroup%20analysis%20and,differ%20by%20classification&text=The%20meta-analysis%20involved,seven%20world%20regions.). You [lose an evening to rot](https://journals.sagepub.com/doi/10.1177/00332941261450856) and [forget to go outside](https://pmc.ncbi.nlm.nih.gov/articles/PMC13732205/#:~:text=The%20overall%20time,boys%20back%20in%E2%80%A6). Big Tech has [colonised our attention for profit](https://www.un.org/sites/un2.un.org/files/attention_economy_feb.pdf). Clearly something about our digital lives needs to change.

So, when a non-technical friend proposed an app focused on getting you *off* your phone, into the real world, socialising with your friends, I jumped at the chance to use (and develop) my technical skills for good. To help re-build the internet as it was meant to be: fostering human connection rather than smothering it.

We settled on the name *murmr*. Think a murmuration of starlings. The idea is simple: an events app for mates. Send a link for any occasion—walks, dinners, footie in the park. An idea to an invite without the faff of a thousand group-chats or countless individual DMs across fractured messaging apps.

![murmuration 1](./murmuration-1.jpg)

Source: [Soren Solkaer](https://sorensolkaer.shop/)

After a beautiful period of vision-alignment, the overarching goals were set. I then delved into research. What would a values-aligned tech-stack look like?

## The Stack

I quickly stumbled into *Matrix*. It stems from a radical, powerful and increasingly essential idea: what if you had full control over your own communication?

Because currently, our critical communications systems depend on a handful of monopolistic providers. I'll spell out the perils of this reliance with three examples:

1. Firstly, dependence is an **economic** threat. Just last month, Microsoft 365 went down for a full 24 hours, leaving millions unable to access critical services for their work. The cost of so many companies being locked into the Microsoft ecosystem? An [estimated 7 billion](https://www.infoworld.com/article/4249394/microsofts-outage-should-terrify-every-enterprise.html).


2. Secondly, dependence is a **political** threat. In June 2025, when Trump was peeved at judges from the ICJ, he summarily ordered their communication provider, Microsoft, to suspend service access. The judges crucial data lives on Microsoft's servers in the US. And the US Cloud Act compels US Big Tech to hand over control at a whim. So these judges were locked out of the means of their own communication, unable to do their work. Caused by an unaccountable *political choice* rather than an IT failure.


3. Finally, dependence is a **social** threat. Billions use Facebook to access niche communities online, to connect with far-away family, as a lens to view the world. But [numerous](https://gnet-research.org/2025/12/12/the-feed-that-shapes-us-extremism-and-adolescence-in-the-age-of-algorithms/) [studies](https://pubmed.ncbi.nlm.nih.gov/38051772/#:~:text=We%20do%20not,ideological%20extremity%20of&text=Although%20the%20proportion,of%20very-right%20users.) have shown [just how warped](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2025.1523649/full) this feed can become. However, as much as you might *want* to leave, as long as your friends and family connect using these tools, you can't escape. Just like the companies locked into Microsoft Office's productivity suite, so too are individuals—clamped to these closed social media ecosystems.

So how is this dependence created? 
## The Walls

Tech companies have spent the last 20 years carefully constructing a walled garden around their users. You've been tempted in with treats, unaware that the drawbridge has been pulled up behind you.

Consider the modern chat applications. It's a maze. Some communities use Slack, others use Whatsapp; some friends message on Instagram, others on Facebook or Snapchat. The same concept—communication—split up into incompatible empires.

![Pasted image 20261122093147](./Pasted-image-20261122093147.png)

Source: [Beeper Blog](https://blog.beeper.com/2020/06/09/the-universal-communication-bus-42dfb9a141ad/)

So, when Microsoft's servers go down, stopping you from working; when a political storm disables your teams access; or when you want to leave social media but you simply can't because your friends stubbornly remain, you're at peril in these different scenarios because you've been lured into these walled gardens with no means of escape.

## Breaking out

In the walled garden, the relationship between a *service* and the *provider* of that service has been linked inextricably. To break out, you need to break *open* that iron-clad bond. Concretely, when you want to access a particular service (say chat), there should be a plethora of providers. And all these providers must be able to speak to each other; they must be able to *interoperate*.

Take the golden example of email. There's a single, defined, universal standard—Simple Mail Transfer Protocol (SMTP). This means that if `alice@gmail.com` wants to contact `bob@bob.com` then Alice can open up the Gmail app and email Bob (who uses his own mail service) without a hitch. While Alice and Bob use different service *providers*, they can still enjoy the same *service* because the world has agreed on certain (boring!) rules that allow these systems to speak to each other.

*Matrix* is trying to do for modern communications, what SMTP did for email: providing a standard for interoperable communications that can build bridges between the different walled gardens of our digital lives.

The EU has already enabled this with chat. [Article Seven of the Digital Markets Act](https://digital-markets-act.ec.europa.eu/businesses-portal/messaging-interoperability_en) forced platforms to interoperate messaging. By prying to door open, Matrix could then build these *bridges* between different popular social networking sites, meaning different chat applications can all speak to each other, just like email. Just checkout *Beeper* to see this working in practice!

But why stop at chat? Imagine Instagram, but with an algorithm that you can *choose*. Instead of being locked into their pig-trough of rage-bait and slop that optimises for attention, you could pick an [alternative algorithm](https://en.panoptykon.org/sites/default/files/2025-07/towards-algorithmic-pluralism-in-the-eu-policy_pvbt-discussion-paper_04072025.pdf). Perhaps, a feed of just the people you follow, sorted in reverse chronological order, with dials to select your interests, rather than those interests being inferred via surveillance[^1].

## Opening Up

Applied to *murmr*, adopting the Matrix open standard enabled simplification. Using the bridges inside the *Matrix* ecosystem, we can let a user connect their Instagram or WhatsApp accounts, and then send out links to events wherever their friends live, rather than needing to find them again on a new application. This frictionless user experience moves towards the a web that [many want to see](https://www.hostingadvice.com/studies/users-seek-algorithm-control-social/#:~:text=HostingAdvice%20commissioned%20a,drive%20their%20own%E2%80%A6): where we can choose technology that serves us, rather than the profit margins of a few powerful companies who lock us in.

With the tech-stack aligned with our deeper mission, I was excited to dive into the code and actually build the future I wanted to see.
## The Build

#### Pre-requisites

Stemming from that fundamental principle of *openness*, Matrix has open-sourced the code required to spin up their full communication stack: the [Element Server Suite](https://github.com/element-hq/ess-helm?tab=readme-ov-file). But skimming the repo's setup instructions gave me that familiar, *deliciously* terrifying feeling of intellectual collapse. I had *no idea* what was going on. Helm charts? Kubernetes? DNS records? TCP? I was a maths noob with no experience spinning up infrastructure and exposing it to the public web...

![Pasted image 20261122094301](./Pasted-image-20261122094301.png)

But I'd been here before. I distinctly remember looking at that those A-Level formulae sheets and asking *'what the hell do any of these symbols mean?!?!'* But, if fired-up with curiosity, if you put in the hours of diligent, hard work, you get there. The mist clears.

Again, studying maths at Uni, bamboozled in a lecture, asking, *'what the HELL is going on here?!?!'* But you put in the work, the mist clears and you discover a beauty that was previously hidden to you. 

You learn that complex technical structures are broken down into layers of abstraction. You start by proving simple building blocks and slowly piece them together. So, to understand a new topic, you simply peer one layer down, and explore.

This made things clear. If Kubernetes, DNS Records and comprehending the Matrix spec was the goal, then I had to get hands-on at the layer below. A website exposed to the public web via `ngnix`. User-triggered API calls to database that I've spun up on my own virtual machine. And containerising the full-stack application with Docker. If I could understand these foundational concepts, then I could then look back up at Kubernetes with confidence.

A website for one of my bands made a perfect test-case. After a couple of months work [how the band site got built](/writing/deploying_nextjs_site_to_vps/), www.balloontomb.band was born.
## The Process

This was an embodied, engaging process, because I learnt *so much* as I built[^2]. Yes, I leaned on *ChatGPT* heavily, but used it as a mentor and guide: rapidly teaching me the fundamentals, while always reading the underlying documentation to genuinely *understand*. 

I felt alive. I enjoyed the process. The friction of copy-pasting code snippets encouraged me to slow down. I even typed sections out *by hand*, character by character, to [properly think through the logic](https://ankursethi.com/blog/prevent-cognitive-debt-by-manually-retyping-llm-generated-code/). I was LLM-enabled, but still felt in-control. A true-centaur: using my fleshy hands to whip this powerful machine into line for *my* benefit[^3].

![Pasted image 20261220182623](./Pasted-image-20261220182623.png)

Source: [Tim Foxon](https://www.timfoxon.com/product/centaur-reversed-x-2)

With that project under my belt, I felt confident enough to spin up the backend infrastructure on my own virtual private server; to tackle that previously incomprehensible calamity of an API contract that is the [Matrix spec](https://spec.matrix.org/v1.20/). And finally, the rich ecosystem of server implementations and SDKs built up around *Matrix* made sense. 

As I was building the mobile app using Flutter, I could simply pick the `matrix-dart-sdk` from Famedly off the shelf. Understanding the mechanics of the API calls happening in the layer below meant I was happy to delegate responsibility, allowing the SDK to do all the heavy lifting for me—providing a clean, simple abstraction layer for my mobile app to speak *Matrix*. 

And—now grounded in a solid understanding of web-development and infrastructure—I could comprehend (and even enjoy!) the process of setting up my DNS records, of using helm commands to spin up the Matrix stack. 

Seeing the different pods that make up the backend of Matrix spin up via [k9s](https://k9scli.io)' gorgeous TUI was a rich reward after hours of struggle towards understanding. Finally, it all *made sense*.

![Pasted image 20261122100527](./Pasted-image-20261122100527.png)

With the stack spun up, I pressed forward—still coding slowly, to understand—reaching the point where one account could send an event, and the other could receive it. A seemingly trivial sequence, undergirded by those months of hard work. A great success!

<video autoplay loop muted playsinline width="100%">
  <source src="./murmr_demo.mp4" type="video/mp4">
</video>

## Leaning into the slop

At this point, the 'hard stuff'—defining the tech stack, setting up the infrastructure, getting the first buttons working—was done. I'd worked slowly, by hand, understanding everything and was now moving into a period of 'just' feature implementation: adding maps, enabling settings configuration, making UI tweaks... that long backlog that needed to be churned through. Straight software engineering.

And at that time (April 2026), ravings about Claude Code had reached a fever pitch[^4]. I had to try it out. And while at work, I had started adopting GitHub Copilot more cautiously, this project offered an opportunity to *really go ham* integrating LLMs into the development experience, pushing the tools to their limits.

So I did. And honestly? Superficially, the experience was incredible. Being able to speak into your phone, define a coding task, let Claude spin up a VM with the right permissions, clone the codebase, branch off main, plan and implement the request and then come back with the completed feature pushed, so you can review the PR in the GitHub app, all fired-off from my mobile? It's a delightful UX. And for a recovering [productivity-bro](https://productivitybro.com) , that busy-body feeling—firing off agents whilst you're on the loo—it's alluring. You're enticed to deliver *more* features with *less* time. It's the golden promise of AI, delivered, right?

So I kept pushing and pushing. What can it not do? Adding more and more, trying to lean into the future with these tools, accepting the offloading of cognitive work. And in this frantic rush, the more I built, the less I cared about implementation details. *Just make it, as long as it works...* My reviews became lazy, not bothering to dive into the detail.
## My decline in care

Now my feature-list was quashed, I finally decided to settle down and properly end-to-end test the app. But quickly, I realised something terrible.

Flicking through the app—now on a physical device, rather than an iPhone emulator—I noticed this despicable jankiness in the search bar; an ugly unusability. As if some smelly rot had crept into a house that I'd worked so hard to lay the foundations for.

How did this happen?

For that search feature—in that spur-of-the-moment token-haze, as I furiously added an inhuman number of features to an app, in a coding language I'd barely reached maturity in—I'd fired off some, moderately detailed prompt. As code generation was now cheap, I cared less about the change (I'd put fewer hours into it after all; it could always be modified later) so, pathetically, didn't bother to throughly test the resulting UX. I'd have rather got another hit from the prompt casino, another PR to say 'I reviewed' before cavalierly merging into `main`. Terrible!
## Repairing spaghetti

But then to go back in and fix it? Before, the codebase was this little baby—I cared about every detail, the feel of every page, the cleanliness of my abstractions. But now, there was this new element. This lack of care, which I'd force-fed my own child, all in the name of 'productivity'. 

In this search to increase my 'productivity', I'd divorced myself from my own work. And—perhaps necessarily—my intrinsic motivation to deliver this side-project just *collapsed*. While shitting out 30 features in a month might have felt efficient at the time, it introduced a carelessness into the codebase which would take serious work to clean out. This, combined with some other factors[^5], ground progress to a halt.
## My Lessons

I'm a materialist. So, while job satisfaction is important, the moanings and moral aggrandisement of a disgruntled developer are ultimately subordinate to the tangible value a product delivers. So, if an LLM, post-trained on verifiable rewards inside a coding harness can help to deliver that value faster, then perhaps there's cause for celebration.

But, if wielded without thought, these slop-cannons can rot a codebase from the inside. If you keep on pasting sticking-plasters over wounds with one hand, whilst gashing new wounds open with the other, then these patches *just* accumulate. Too many and your application could self-implode from heat-exhaustion! So, the question becomes *how* should we use these tools?

To conclude, I'll try and write down some principles that I've gathered from this process.
#### 1. Avoid delegating below your cognitive capacity

Unless you're whipping up a throwaway demo, you need to be able to discern the quality from the slop. If an LLM throws a new concept at you, you cannot just blindly accept. *Go read the docs!* You need to understand the trade-offs between different engineering decisions. 

This is particularly difficult for those at the start of their careers. Junior devs are no Boris Cherny, [conspicuously flaunting the 400 PRs](https://youtu.be/We7BZVKbCVw?si=DbSe-tywjOdRpU5e&t=982) they've smashed out in an Uber on their way to the office. We've not been top-devs in top-firms, sans-LLM-assistance, refining our expert judgement for years. You need to develop that sense of judgement to be able to properly guide these systems. Building up the layers, piece by piece.

Because, if you appropriately ground and constrain your agents, I think it's possible to have a *great* time using these tools. Instead of drowning in PR-reviews, acting as an accountability sink for the automata, you can experience a polite, measured uptick in productivity, without losing your mind. 
#### 2. Bubble-wrap your agents

Looking back at my naive use of Claude Code, I let a bull run through a china shop. I got addicted to the slop-machine, smashing out more features than I could properly review—a child, prioritising quick dopamine hits over the long-term health of my project.

To avoid this fate, constraints must be added. For example,

- Proper architectural planning before implementation—[get grilled](https://raw.githubusercontent.com/satya-janghu/agent-skills/main/skills/grill-me/SKILL.md)!
- [Aggressive linting](https://dart-falcon.jacobdevelops.com/linter/rules/max-lines-for-file) to stop file-size exploding
- [PR length limits](https://www.em-tools.io/engineering-metrics/pull-request-size) to reduce review burden
- Gate code using [sloppiness metrics](https://earendil.com/posts/measuring-code-sloppiness/) to avoid redundancy
- Thoroughly test (perhaps via CI)

As long as you're understanding the architecture, rigorously testing outcomes and considering the long-term health of the codebase, then this productivity boost *can* work[^6].

But why stop there? Some want to push LLMs further, building so called 'dark software factories', where issue triage, development, verification, testing, infrastructure and deployment are all rolled into a single, autonomous, integrated SDLC.

![Pasted image 20261124005329](./Pasted-image-20261124005329.png)

But in rears this nebulous issue of maintainability—a metric that's [hard to RL-on](https://ai.engineer/talks/Ib5GBkD555M-why-software-factories-fail). Eventually, an issue creeps in that the agents "*cannot* solve". What to do? In one example, wannabe developer-industrialist Dex Horthy had to "dig into the codebase [he] stopped reading three months ago", and was left with no choice but to re-write his application from scratch. The China-smashing bull I let loose in April has returned...

So, if we trace this story, we've gone from deeply enjoying the development experience—learning, growing, understanding—in control of the machine, to an alienated process, where you slop-boss a little to close to the sun and and crash out.

![CDN media](./girl-boss-lyric.jpeg)

Clearly, there's a sensible middle ground—a light software factory—where you appropriately constrain your machines, understand the code and care about long-term maintainability, receiving the promised productivity boost of LLMs without the code descending into slopghetti.

#### 3. It's OK to mourn the lost joy

But what's been lost? How has our process of creation changed, and how does that effect our relationship with the product we're building?

Consider an artisanal clocksmith. They put a little piece of their soul into each time-piece they craft, enraptured in the *process* of creation. But equally, that clocksmith also derives immense joy from the *product* of their labour: the knowledge that somebody out there will be using the clock they built for time immemorial. As Marx puts it, there's a pleasure in the knowledge that you've ["satisfied a human need by my work"](https://www.marxists.org/archive/marx/works/1844/james-mill/) — the *Comments on James Mill*, written in 1844.

To truly enjoy your work, you need *both* these aspects: the joy of the *process* and a sense of satisfaction in delivering the *product*. But, depending on your temperament, different folks may place a stronger emphasis on one side.

Typically, before LLMs, nerdy programmers lean towards process. They just *love* the act of solving knotty technical problems. They're emotionally invested in the quality of their codebase: they've spent hours painstakingly chipping away at it's coal-face, honing it's idiosyncrasies in the image of it's maker. So, given this inherent joy-*through*-process, these developers can be ambivalent about the actual *product* that's being delivered. As long as there's an interesting problem to solve, they're happy.

From this perspective, perhaps grandiosely, these pre-LLM developers mirror the protagonist of Camus' *The Myth of Sisyphus*. While your ultimate task may be pointless—condemned to forever push a boulder up to the top of the hill, and then watch it fall back down to the bottom every evening—there's a certain joy in the *struggle* of the task. And struggle begets joy. We are told to "imagine Sisyphus smiling".

There's a joy to solving difficult technical problems—a joy in getting lost in the weeds for hours, using your own ingenuity to escape. 

But with LLM-assistance, the site of the struggle has shifted for many technical jobs. It's easier to fix bugs. You're now abstracted away from the detail of the development process, reasoning about systems, architecture, sweeping logic, rather than wrestling through the granular details of the development process. Maybe this is brilliant—we can focus on higher-order thinking. But, as Camus' absurdist fable hints, a diminished struggle implies diminished joy. And it's OK to mourn that loss.
#### 4. Stay laser-focused on the 'why'

Finally, returning to that definition of meaningful work—joy from the process; satisfaction in the output—if LLMs steal some of the joy-through-struggle that you get from the *process* of development, then necessarily, the *why* of what you're making starts to form a larger part of what it means to do enjoyable, non-alienated technical work.

So, in this age of slop-wading, programmers are learning a fact that's long been known to any product-minded individual: the code was never the hard part. *What* you build, and the *why* behind it matters more than ever.

With that said, I'm pleased to be [open-sourcing the repositories](https://github.com/oliverkiranbrown/murmr-mobile-app) for *murmr*—an app to get you off your phone and socialising in-person. It's been quite the journey—learning how to slop, appropriately in this new era of programming—but I'm proud of what I've built and most importantly, the *why* behind it.

[^1]: Instagram has started to add [some level of user customisability](https://about.instagram.com/blog/announcements/reels-algorithm-control), but stayed clear of any change to the core of the [addictive design patterns](https://irihs.ihs.ac.at/id/eprint/7369/11/wiesboeck-wang-et-al-2026-addict-addictive-design-digutal-consumer-technologies.pdf#:~:text=Our%20two%20case,Our%20two%20case&text=In%20concrete%20terms%2C,40%20high-risk%20elements.).
[^2]: Checkout [this blogpost](/writing/deploying_nextjs_site_to_vps/) for a write-up of the process [here](/writing/deploying_nextjs_site_to_vps/)
[^3]: For an excellent guide to reasoned AI-criticism, have a gander at [The Reverse Centaur's Guide to Life After AI](https://craphound.com/category/reversecentaur/), it slaps! 
[^4]: On reflection, it was the veritable quite before the shattering storm of '[Black October](https://en.wikipedia.org/wiki/Black_October_%28information_security%29)', when people really woke up to the power of LLM + coding harness.
[^5]: Firstly, further market research uncovered some practically identical competitors, like [Venga](https://venga.app) and [Partiful](https://partiful.com) (how had I not found them before!!!), proving that while the *idea* was a good one, others had got there first. And while the gap of an open-source alternative without surveillance remained, the material function of the app already existed, reducing that 'first-to-market' incentive.

    Secondly, I'd bought a dirt-cheap, second-hand android and spare phone-number for (a) testing and (b) developing the WhatsApp bridge experience. But the phone's OS was too old to support the tools I needed so I needed to buy a *third phone*, ridiculous! 

    Finally, sweet Bristol summer had landed and being outside, away from screens felt right...
[^6]: But just keep an eye on that token bill! When VC-funding dries up and investors demand a return, you'll face the *real* costs of running these LLMs. So, regardless of whether you pay full-wack for the latest and greatest from an American frontier lab, or count your pennies using a cut-throat inference provider running open-weight Chinese models on sovereign GPUs, you'll have to pay those *real* electricity and water costs *somehow*, *someday*.