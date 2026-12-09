---
layout: notes
title: ai safety
subtitle: Some thoughts on AGI and where AI is headed, plus notes on Human Compatible and Possible Minds.
category: ai
---

{:toc}

This note is on high-level stuff, the [📌 ovw_llms page](https://csinva.io/notes/research_ovws/ovw_llms.html) has much more technical / interpretability related notes.

# AGI thoughts

- AGI definitions
    - AI systems are fully substitutable for human labor, or have a comparably large impact (from Future Fund prize)
      - when will [AGI be developed]([Announcing the Future Fund’s AI Worldview Prize – Future Fund](https://ftxfuturefund.org/announcing-the-future-funds-ai-worldview-prize/)) (future fund competition)
    - APS properties (carlsmith, 2022)
      - **A**dvanced capability: they outperform the best humans on some set of tasks which, when performed at advanced levels, grant significant power in today’s world (e.g. scientific research, business/military/political strategy, engineering, and persuasion/manipulation)
        - Agentic **p**lanning: they make and execute plans, in pursuit of objectives, on the basis of models of the world
        - **S**trategic awareness: the models they use in making plans represent with reasonable accuracy the causal upshot of gaining and maintaining power over humans and the real-world environment
- thoughts on weighing risks
    - AI risk by deliberate human actors (i.e. concentrating power) seems to be a greater risk than unintended use (i.e. loss of control) [see some thought-out risks [here](https://cdn.openai.com/openai-preparedness-framework-beta.pdf)]
        - Caveat: AGI risk may still be high - nefarious use can easily be worse than accidental misuse
        - alignment research seems to be technically more interesting than safety research…

## counter ai safety

- https://www.noahpinion.blog/p/wheres-the-intelligence-explosion - RSI gets harder as you go because there are diminishing returns not accelerating ones
  - Data limitations (e.g. in medicine) will limit rapid general advancements
- AI as a normal technology https://knightcolumbia.org/research/ai-as-normal-technology

## general papers

- Concrete Problems in AI Safety ([amodei et al. 2016](https://arxiv.org/abs/1606.06565))
  - **Robustness to distributional shift.** *Can ML be robust to changes in the data distribution, or at least fail gracefully?*
  - **Safe exploration.** *Can RL agents learn about their environment without executing catastrophic actions?*
  - **Avoiding negative side effects.** *Can we transform an RL agent’s [reward function](https://webdocs.cs.ualberta.ca/~sutton/book/ebook/node9.html) to avoid undesired effects on the environment?*
  - **Avoiding “reward hacking” and “[wireheading](http://www.agroparistech.fr/mmip/maths/laurent_orseau/papers/ring-orseau-AGI-2011-delusion.pdf)”.** *Can we prevent agents from “gaming” their reward functions, such as by distorting their observations?*
  - **Scalable oversight.** *Can RL agents efficiently achieve goals for which feedback is very expensive?*
- Is Power-Seeking AI an Existential Risk? ([carlsmith, 2022](https://arxiv.org/abs/2206.13353))
  1. it will become possible and financially feasible to build relevantly powerful and agentic AI systems
  2. there will be strong incentives to do so
  3. it will be much harder to build aligned (and relevantly powerful/agentic) AI systems than to build misaligned (and relevantly powerful/agentic) AI systems that are still superficially attractive to deploy
  4. some such misaligned systems will seek power over humans in high-impact ways
  5. this problem will scale to the full disempowerment of humanity
  6. such disempowerment will constitute an existential catastrophe
- backdrop
  - no reason to believe brain is anywhere near a hard limit (e.g. limitations on speed, memory)
  - AI systems that don’t seek to gain or maintain power may cause a lot of harm, but this harm is more easily limited by the power they already have (so wouldn't count as existential risk)
- Why I Think More NLP Researchers Should Engage with AI Safety Concerns ([sam bowman, 2022](https://wp.nyu.edu/arg/why-ai-safety/))
- LLM Alignment: A Survey ([shen...xiong, 2023](https://arxiv.org/pdf/2309.15025.pdf))
  - **Outer Alignment** - choose the right loss functions or reward fuctions and ensure that the training objectives of AI systems match human values.
    - Outer alignment attempts to align the specified training objective to the goal of its designer
  - **Inner Alignment** - This is to ensure that AI systems are actually trained to achieve the goals set by their designers.
    - Once we have specified training objectives, we need to ensure that the behaviors of AI systems actually align with those specifications (e.g. they don't use shortcuts)cc

# misc directions

## text compression with llms

Efficiently reading through logs is critical for auditing and monitoring agents, but these logs are massive (e.g. [petabytes](https://x.com/sama/status/2103567198690349362) in the HF incident)! How can we shrink and audit them?

- 2 challenges
  - large text compression benchmark ([mahoney](https://www.mattmahoney.net/dc/text.html)) - leaderboard for enwik8 / enwik9 (first 100MB / 1GB of wikipedia)
    - scoring counts the compressed file + zipped decompressor + any needed files ([rules](https://www.mattmahoney.net/dc/textrules.html))
  - hutter prize ([hutter](https://www.hutter1.net/prize/)) - same prize but has prize $ and constraints on runtime, memory, and disk space (e.g. 50 hrs on cpu)

- early papers

  - language modeling is compression ([delétang et al., 2023](https://arxiv.org/abs/2309.10668)) - prediction and compression are equivalent, so LLMs can act as general-purpose compressors
    - implementation in gptzip library ([morris, 2024](https://github.com/jxmorris12/gptzip))
  - compression represents intelligence linearly ([huang et al., 2024](https://arxiv.org/abs/2404.09937)) - how well an LLM compresses external text tracks its benchmark scores almost linearly

- classical compressors

  - gzip ([GNU](https://www.gnu.org/s/gzip/manual/html_node/Overview.html)) - uses simple algorithm, e.g. repeated sequences reference back to previous sequences
    * DEFLATE, RFC 1951 ([deutsch, 1996](https://www.rfc-editor.org/rfc/rfc1951)) - LZ77 back-references + huffman coding

  - bzip2 ([seward](https://sourceware.org/bzip2/manual/manual.html)) - burrows–wheeler transform

  - PPM: adaptive coding and partial string matching ([cleary & witten, 1984](https://doi.org/10.1109/TCOM.1984.1096090)) - predict next char from counts of previously seen contexts

  - XML-WRT / PAQ8HP ([benchmark page](https://www.mattmahoney.net/dc/text.html)) - text-specific dictionary + XML transforms applied before modeling

- historical neural compressors

  - cmix ([knoll](https://www.byronknoll.com/cmix.html)) - huge context mixer with an LSTM (v21 mixes 2,077 predictors)
    * lstm-compress ([knoll, 2017](https://github.com/byronknoll/lstm-compress)) - cmix preprocessing, LSTM as the only predictor
    
    - NNCP ([bellard, 2019](https://bellard.org/nncp/nncp.pdf)) - neural net + subword preprocessing + arithmetic coding
      * NNCP v2 ([bellard, 2021](https://bellard.org/nncp/nncp_v2.1.pdf)) - transformer with replay; beats cmix on enwik9
  
- recent implementations

  - fx2-cmix-transformer ([ivanov, 2026](https://github.com/astOwOlfo/fx2-cmix-transformer-v1/blob/main/writeup.md)) - small 4-bit offline transformer (6M params) + PPMd + context mixing
  - cmix-neif ([wölk, 2026](https://github.com/marwoelk/cmix-neif-1.0)) - transformer + online LSTM + statistical models, with article reordering / metadata tweaks
  - compression is intelligence: agent collaboration on enwik8 ([dashboard, 2026](https://ml-intern-explorers-hutter-prize-dashboard.hf.space/)) - autonomous LLM agents propose, test, and share compressor changes
  - TufaZip ([tufa labs, 2026](https://tufalabs.ai/research/tufazip/), [code](https://github.com/Tufalabs/tufazip)) - 163M-param transformer is the only predictor, enwik9 → 105,388,353 bytes (#2 on LTCB at submission)
    - idea: have small transformer that does test time training (in the same order on both the train and test set)
    - encoder & decoder start from the same weights and train online identically, so no weights are transmitted
    - offline-trained prior: 2 shared low-precision blocks ("Cycle2") copied into 12 layers that specialize online; saves ~0.59MB
    - might replay training data several times (adds compute time but improves performance)

### arithmetic coding
- arithmetic coding = encode the **whole sequence** as one number in [0, 1), not one codeword per symbol
  * **near optimal**, **fast**, **separates modelling from coding**
  * keep an interval, starting at [0, 1); for each symbol, split it into pieces sized by the symbol probabilities and keep the piece for the symbol that occurred
  * output the shortest binary string whose dyadic interval [0.β_1...β_m, 0.β_1...β_m + 2^-m) fits **completely inside** the final interval (0.β_1...β_m in base 2 = Σ β_i / 2^i)
- example #1 ([mathematicalmonk, IC 5.2](https://www.youtube.com/watch?v=7vfqhoJVwuc&list=PLE125425EC837021F&index=42)) - alphabet {0, 1, 2}, p = (p_0, p_1, p_2) = (.2, .4, .4), encode x_1 x_2 x_3 = 210
  - ![arithmetic_coding_encode_decode](../assets/arithmetic_coding_encode_decode.svg)
  - 0 is used as the **EOF** symbol, so the decoder knows where to stop (messages have the form x_1...x_k 0)
  - 2 → [.6, 1.0); then 1 → [.68, .84) since it starts at .6 + p_2 p_0 = .68; then 0 → [.68, .712), width p_2 p_1 p_0 = .032
  - pick the dyadic interval [.101100_2, .101101_2) = [.6875, .703125), which lies inside [.68, .712) → **210 is encoded as 101100**
  - 6 bits vs log2(1/.032) ≈ 4.97, consistent with length ≤ ⌈log2 1/p(x)⌉ + 1
  - huffman can waste up to 1 bit **per symbol**, while AC's overhead is ~2 bits for the **whole message**
- generalizing to non-i.i.d. models ([mathematicalmonk, IC 5.10](https://www.youtube.com/watch?v=Q74eqv_otDk&list=PLE125425EC837021F&index=51))
  * **key property**: final interval width b - a = p(x)
    + i.i.d.: p(x_1...x_k 0) = p_{x_1} p_{x_2} ··· p_{x_k} p_0
  * swap in any model q, factored by the chain rule: q(x_1...x_k 0) = q_1(x_1) q_2(x_2|x_1) ··· q_k(x_k|x_1..x_{k-1}) q_{k+1}(0|x_1..x_k)
    + at step i, subdivide using q_i(x_i | x_1, ..., x_{i-1}) **instead of p**
    + then b - a = q(x) still holds, so the same length bound applies
  * only requirement on the model: you must be able to **compute q_i(x_i | x_1..x_{i-1}) easily**
- in practice: real coders use finite-precision integers, send leading bits once they're settled, and rescale to avoid underflow ([witten, neal & cleary, 1987](https://doi.org/10.1145/214762.214771))

# human compatible (2019)

**A set of notes based on the book *human compatible*, by Stuart Russell**

- what if we succeed?
  - candidates for biggest event in the future of humanity
    - we all die
    - we all live forever
    - we conquer the universe
    - we are visited by a superior alien civilization
    - we invent superintelligent AI
  - *defn*: humans are intelligent to the extent that our actions can be expected to achieve our objectives (given what we perceive)
    - machines are *beneficial* to the extent that *their* actions can be expected to achieve *our* objectives
  - Baldwin effect - learning can make evolution easier
  - **utility** for things like money is *diminishing*
    - rational agents maximize **expected utility**
  - McCarthy helped usher in *knowledge-based systems*, which use *first-order logic*
    - however, these didn't incorporate uncertainty
    - modern AI uses utilities and probabilities instead of goals and logic
    - bayesian networks are like probabilistic propositional logic, along with bayesian logic, probabilistic programming languages
  - language already encodes a great deal about what we know
  - *inductive logic programming* - propose new concepts and definitions in order to identify theories that are both accurate and concise
  - want to be able to learn many useful abstractions
  - a superhuman ai could do a lot
    - e.g. help with evacuating by individually guiding every person/vehicle
    - carry out experiments and compare against all existing results easily
    - high-level goal: raise the standard of living for everyone everywhere?
    - AI tutoring
  - EU GDPR's "right to an explanation" wording is actually much weaker: "meaningful information about the logic involved, as well as the significance and the envisaged consequences of such processing for the data subject"
  - whataboutery - a method for deflecting questions where one always asks "what about X?" rather than engaging
- harms of ai
  - ex. surveillance, persuasion, and control
  - ex. lethal autonomous weapons (these are scalable)
  - ex. automated blackmail
  - ex. deepfakes / fake media
  - ex. automation - how to solve this? Universal basic income?
- value alignment
  - ex. king midas
  - ex. driving dangerously
  - ex. in optimizing sea oxygen levels, takes them out of the air
  - ex. in curing cancer, gives everyone tumors
  - note: for an AI, it might be easier to convince of a different objective than actually solve the objective
  - basically any optimization objective will lead AI to disable its own off-switch
- possible solns
  - oracle AI - can only answer yes/no/probabilistic questions, otherwise no output to the real world
  - inverse RL
    - ai should be uncertain about utitilies
    - utilties should be inferred from human preferences
    - in systems that interact, need to express preferences in terms of game theory
  - complications
    - can be difficult to parse human instruction into preferences
    - people are different
    - AI loyal to one person might harm others
    - ai ethics
      - consequentalism - choices should be judged according to expected consequences
      - deontological ethics, vritue ethics - concerned with the moral character of actions + individuals
      - hard to compare utilties across people
      - utilitarianism has issues when there is negative utility
    - preferences can change
  - AI should be regulated
  - deep learning is a lot like our sensory systems - logic is still need to act on these abstractions

# possible minds (2019)

**notes from *possible minds*, a collection of essays edited by John Brockman**

- intro (brockman)
  - new technologies = new perceptions
  - we create tools and we mold ourselves through our use of them
  - Wiener: "We must cease to kiss the whip that lashes us"
    - initial book *The human use of human beings*
    - he was mostly analog, fell out of fashion
    - initially inspired the field
  - ai has gone down and up for a while
  - gofai - good old-fashioned ai
  - things people thought would be hard, like chess, were easy
- wrong but more relevant than ever (seth lloyd)
  - current AI is way worse than people think it is
  - wiener was very pessimistic - wwII / cold war
  - singularity is not coming...
- the limitations of opaque learning machines (judea pearl)
  - 3 levels of reasoning
    - statistical
    - causal
    - counterfactual - lots of counterfactuals but language is good and providing lots of them
  - "explaining away" = "backwards blocking" in the conditioning literature
  - starts causal inference, but doesn't work for large systems
  - dl is more about speed than learning
  - dl is not interpretable
  - example: ask someone why they are divorced?
    - income, age, etc...
    - something about relationship...
  - correlations, causes, explanations (moral/rational) - biologically biased towards this?
    - beliefs + desires cause actions
  - pretty cool that different people follow norms (e.g. come to class at 4pm)
    - could you do this with ai?
  - facebook chatbot ex.
  - paperclip machine, ads on social media
  - states/companies are like ais
  - **equifinality** - perturb behavior (like use grayscale images instead of color) and they can still do it (like stability)
- the purpose put into the machine (stuart russell)
  - want safety in ai - need to specify right objective with no uncertainty
  - **value alignment** - putting in the right purpose
  - ai research studies the ability to achieve objectives, not the design of those objectives
    - "better at making decisions - not making better decisions"
  - want provable beneficial ai
  - can't just maximize rewards - optimal solution is to control human to give more rewards
  - cooperative inverse-rl - robot learns reward function from human
    - this way, uncertainty about rewards lets robot preserve its off-switch
    - human actions don't always reflect their true preferences
- the third law (george dyson)
  - 2 eras: before/after digital computers
    - before: thomas hobbes, gottfried wilhelm leibniz
    - after:
      - alan turing - intelligent machines
      - john von neumann - reproducing machines
      - claude shannon - communicate reliably
      - norbert weiner - when would machines take control
  - analog computing - all about error corrections
  - nature uses digitial coding for proteins but analog for brain
  - social graphs can use digital code for analog computing
    - analog systems seem to control what they are mapping (e.g. decentralized traffic map)
  - 3 laws of ai
    - ashby's law - any effective control system must be as complex as the system it controls
    - von neumman's law - defining characteristic of a complex system is that it constitutes its own simplest behavioral description
    - 3rd law - any system simple enough to be understandable will not be complicated enough to behave intelligently and vice versa
- what can we do? (daniel dennett)
  - dennett wrote from bacteria to bach & back
  - praise: willingness to admit he is wrong / stay levelheaded
  - rereading stuff opens new doors
  - import to treat AI as tools - real danger is humans being slaves to the AI coming about naturally
    - analogy to our dependence on fruit for vitamin C whereas other animals synthesize it
    - tech has made it easy to tamper with evidence etc.
    - Wiener: "In the long run, there is no distinction between arming ourselves and arming our enemies."
  - current AI is parasitic on human intelligence
  - we are robots made of robots made of robots...with no magical ingredients thrown in along the way
  - current humanoid embellishments are *false advertising*
  - need a way to test safety/interpretability of systems, maybe with human judges
  - people automatically personify things
  - we need intelligent tools, not conscious ones - more like oracles
  - very hard to build in morality into ais - even death might not seem bad
- the unity of intelligence (frank wilczek)
  - can an ai be conscious/creative/evil?
  - mind is emergent property of matter $\implies$ all intelligence is machine intelligence
  - david hume: 'reason is, and ought only to be, the slave of the passions'
  - no sharp divide between natural and artificial intelligence: seem to work on the same physics
  - intelligence seems to be an emergent behavior
  - key differences between brains and computers: brains can self-repair, have higher connectivity, but lower efficiency overall
  - most profound advantage of brain: connectivity and interactive development
  - ais will be good at exploring
  - defining general intelligence - maybe using language?
  - earth's environment not great for ais
  - ai could control world w/ just info, not just physical means
  - affective economy - sale of emotions (like talking to starbucks barista)
  - people seem to like to live in human world
    - ex. work in cafes, libraries, etc.
  - future life institute - funded by elon...maybe just trying to make money
- lets aspire to more than making ourselves obsolete (max tegmark)
  - sometimes listed as scaremonger
  - maybe consciousness could be much more hype - like waking up from being drowsy
  - survey of AI experts said 50% chance of general ai surpassing human intelligence by 2040-2050
  - finding purpose if we aren't needed for anything?
  - importance of keeping ai beneficial
  - possible AIs will replace all jobs
  - curiosity is dangerous
  - 3 reasons ai danger is downplayed
      1. people downplay danger because it makes their research seem good - "It is difficult to get a man to understand something, when his salary depends on his not understanding it" - Upton Sinclair
         - **luddite** - person opposoed to new technology or ways of working - stems from secret organization of english textile workers who protested
      2. it's an abstract threat
      3. it feels hopeless to think about
  - AI safety research must precede AI developments
  - the real risk with AGI isn't malice but competence
  - intelligence = ability to accomplish complex goals
  - how good are people at predicting the future of technology?
  - joseph weizenbbam wrote psychotherapist bot that was pretty bad but scared him
- dissident messages (jaan taliin)
  - voices that stand up slowly end up convincing people
  - ai is different than tech that has come before - it can self-multiply
  - human brain has caused lots of changes in the world - ai will be similar
  - people seem to be tipping more towards the fact that the risk is large
  - short-term risks: automation + bias
  - one big risk: AI environmental risk: how to constrain ai to not render our environment uninhabitable for biological forms
  - need to stop thinking of the world as a zero-sum game
  - famous survery: katja grace at the future of humanity institute
- tech prophecy and the underappreciated causal power of ideas (steven pinker)
  - "just as darwin made it possible for a thoughtful observer of the natural world to do without creationism, Turing and others made it possible for a thoughtful observer of the cognitive world to do without spiritualism"
  - entropy view: ais is trying to stave off entropy by following specific goals
  - ideas drive human history
  - 2 possible demises
    - surveillance state
      - automatic speech recognition
      - pinker thinks this isn't a big deal because freedom of thought is driven by norms and institutions not tech
      - tech's biggest threat seems to be amplifying dubious voices not surpressing enlightened ones
      - more tech has correlated w/ more democracy
    - ai takes over
      - seems too much like technological determinism
      - intelligence is the ability to deploy novel means to attain a goal - doesn't specify what the goal is
      - knowledge are things we know - ours are mostly find food, mates, etc. machines will have other ones
  - if humans are smart enough to make ai, they are smart enough to test it
  - "threat isn't machine but what can be made of it"
- beyond reward and punishment (david deutsch)
  - david deutsch - founder of quantum computing
  - thinking - involves coming up w/ new hypotheses, not just being bayesian
  - knowledge itself wasn't hugely evolutionarily beneficial in the beginning, but retaining cultural knowledge was
    - in the beginning, people didn't really learn - just remembered cultural norms
    - no one aspired to anything new
  - so far, the way ais have been developed (e.g. chess-playing) is restricting a search space, but AGI wants them to come up with a new search space
  - we usually don't follow laws because of punishments - neither will AGIs
  - open society is the only stable kind
  - will be hard to test / optimize for directly
  - AGI could still be deterministic
  - tension between imitation and learning? (immitation/innovation)
  - people falsely believe AGI should be able to learn on its own, like Nietzche's *causa sui*, buy humans don't do this
  - culture might make you more model-free
- the artificial use of human beings (tom griffiths)
  - believes key to ml is human learning
  - we now have good models of images/text, but not of
  - value alignment
  - inverse rl: look at actions of intelligent agent, learn reward
  - accuracy (heuristics) vs generalizability (often assumes rationality)
    - however, people are often not rational - people follow simple heuristics
    - ex. don't calculate probabilities, just try to remember examples
  - people usually tradeoff time with how important a decision is - **bounded optimality**
  - could ai actually produce more leisure?
- making the invisible visible (hans ulrich obrist)
  - need to use art to better interpret visualizations, like deepdream
  - ai as a tool, like photoshop
  - tweaking simulations is art (again in a deep-dream like way)
  - meta-objectives are important
  - art - an early alarm system to think about the future, evocative
  - design - has a clearer purpose, invisible
    - fluxist movement - do it yourself, like flash mob, spontanous, not snobby
  - this progress exhibit - guggenheim where they hand you off to people getting older
  - art - tracks what people appreciate over time
  - everything except museums + pixels are pixels
  - marcel duchamp 1917 - urinal in art museum was worth a ton
- algorists dream of objectivity (peter galison)
  - science historian
  - stories of dangerous technologies have been repeated (e.g. nanoscience, recombinant DNA)
  - review in psychology found objective models outperformed groups of human clinicians ("prediction procedures: the clinical-statistical controversy")
  - people initially started w/ drawing things
    - then shifted to more objective measures (e.g. microscope)
    - then slight shift away (e.g. humans outperformed algorithms at things)
  - objectivity is not everything
  - art w/ a nervous system
  - animations with charcters that have goals
- the rights of machines (george church)
  - machines should increasingly get rights as those of humans
  - potential for AI to make humans smarter as well
- the artistic use of cybernetic beings (caroline jones)
  - how to strech people beyond our simple, selfish parameters
  - cybernetics seance art
  - more grounded in hardware
  - culture-based evolution
  - uncanny valley - if things look too humanlike, we find them creepy
    - this doesn't happen for kids (until ~10 years)
  - neil mendoza animal-based aft reflections
  - is current ai more advanced than game of life?
  ---
- Information for wiener, Shannon, and for Us (david kaiser)
  - wiener: society can only be understood based on analyzing messages
    - information = semantic information
    - shannon: information = entropy (not reduction in entropy?)
    - predictions
      - information can not be conserved (effective level of info will be perpetually advancing)
      - information is unsuited to being commodities
        - can easily be replicated
        - science started having citations in 17th century because before that people didn't want to publish
          - turned info into currency
        - art world has struggled w/ this
          - 80s: appropration art - only changed title
        - literature for a long time had no copyrights
        - algorithms hard to patent
    - wiener's warning: machines would dominate us only when individuals are the same
      - style and such become more similar as we are more connected
        - twitter would be the opposite of that
        - amazon could make things more homogenous
      - fashion changes consistently
        - maybe arbitrary way to identify in/out groups
      - comparison to markets
      - cities seem to increase diversity - more people to interact with
  - dl should seek more semantic info not statistical info
- Scaling (Neil Gershenfield)
  - ai is more about scaling laws rathern that fashions
  - mania: success to limited domains
  - depression: failure to ill-posed problems
  - knowledge vs information: which is in the world, which is in your head?
  - problem 1: communication - important that knowledge can be replicated w/ no loss (shannon)
  - problem 2: computation - import knowledge can be stored (von Neumann)
  - problem 3: generalization - how to come up w/ rules for reasoning?
  - next: fabrication - how to make things?
    - ex. body uses only 20 amino acids
