---
layout: notes
title: embeddings
category: research
subtitle: Notes on embedding models
---


{:toc}

See related papers in the [📌 llm basics](https://csinva.io/notes/ai/llms.html) and [📌 llm research](https://csinva.io/notes/research_ovws/ovw_llms.html) pages.

**Embedding models** take in unstructured input (here, often text) and transform it into a vector representation that is usually used for search. Key considerations include: fast inference for embedding a new input, small/quantized embeddings for efficient storage, indexability for fast search with retrieval algorithms.

# overviews

- detailed overview of info retrieval ([bruch, 2024](https://arxiv.org/abs/2401.09350.pdf))
- introductory [blog post](https://osanseviero.github.io/hackerllama/blog/posts/sentence_embeddings/) on embeddings

# embedding model distinctions

- leading models as of summer 2026: google (gemini embedding), voyage (voyage series, open-source voyage-4-nano), alibaba (qwen embedding, GTE), cohere, openai (relatively outdated), BAAI (BGE), Jina (bought by elastic), NVIDIA (NV-Embed), Microsoft (E5), nomic (nomic-embed)
- embedding approaches: ![embedding_interaction_levels](../assets/embedding_interaction_levels.svg)
- 3 levels of interaction
1. bi-encoder: separately encode query & doc into a single vec

2. late-interaction encoder: separately encode but keep a vector per token & learn some params on how to compute similarity between them
   - e.g. ColBERT ([khattab & zaharia, 2020](https://arxiv.org/abs/2004.12832)) uses maxsim to compare, which keeps the vector for each token and then for each token in the query, finds the candidate token it matches best (highest cosine similarity), then averages those best-match scores across all query tokens
   - Your Embedding Model is SMARTer Than You Think ([zhang...lee, 2026](https://arxiv.org/abs/2605.24938)) - use the maxsim score (along with the original last-token score) to do late interaction without requiring post-training
3. cross-encoder: encode query and doc together

# best practices for training

- basic training pipeline
  1. standard self-supervised pre-training, e.g. BERT or off-the-shelf model like Qwen
  2. weak unsupervised pre-training, e.g. weakly related text pairs, such as QA pairs from forums like StackExchange and Quora
  3. high-quality contrastive finetuning on curated paired data, e.g. QA from web searches
- after retrieving results, a reranker model that takes in both the inputs and the query can be used to quickly improve performance
- key tricks to improve performance
  - training-time
    - instruction/task conditioning: prompt or prefixes like *search query*, *search document*, *classification*, *clustering* before embedding so model knows how to customize the embedding
    - synthetic data from LLMs: generate tuples of (task, query, positive, hard negative) for contrastive training, especially crafting good hard negatives
    - distillation from more compute-intensive model: e.g. cross-encoder to bi-encoder or post-reranker to before reranker
    - quantization-aware training
    - MoE training
    - sparse representation learning (e.g. UHD-BERT ([jang...seo, 2021](https://arxiv.org/abs/2104.07198)))
    - joint learning with index
    - prior work: query expansion, term dependency model (e.g. tf-idf), topic model, translation model
    - matryoshka representation learning - apply the contrastive loss simultaneously at dims 256, 512, 1024, 2048, etc so users can truncate to tradeoff acc for storage/speed
    - tailoring to specialized domains (e.g. medical, finance)
    - sharing embedding spaces across different model sizes (like in [voyage-4](https://blog.voyageai.com/2026/01/15/voyage-4/)) so different sizes can be used for embedding/querying
    - same backbone across modalities (like in [voyage-3.5-multimodal](https://blog.voyageai.com/2026/01/15/voyage-multimodal-3-5/)) so that inputs aren't biased towards any one modality
    - minor tricks: model souping / checkpoint merging on different task mixtures, loss balancing across tasks, curriculum over data quality stages, long-context extensions
  - document embedding-time
    - contextualized chunking - generate chunk embeddings for multiple chunks in one forward pass so they have context (could even aggregate context across chunks)
  - query inference-time
    - query expansion & reweighting
    - hybrid retrieval, combining with BM-25
    - reranking with a cross-encoder for topk results

# losses
- $$\mathcal{L}_{\text{InfoNCE}} = -\,\mathbb{E}\left[\log\frac{\textcolor{teal}{\exp\!\left(\operatorname{sim}(\mathbf{z}_i,\mathbf{z}_i^{+})/\textcolor{orange}{\tau}\right)}}{\textcolor{purple}{\sum_{j=0}^{N}\exp\!\left(\operatorname{sim}(\mathbf{z}_i,\mathbf{z}_j)/\textcolor{orange}{\tau}\right)}}\right]\quad\textcolor{teal}{\text{positive pair}},\;\textcolor{purple}{\text{all pairs (norm.)}},\;\textcolor{orange}{\tau=\text{temperature}}$$
  - large batch sizes are important, can speed up computation with gradcache ([gao et al. 2021](https://arxiv.org/abs/2101.06983)) (computes loss wrt embs, then backprops through whole computation different examples at at time)
  - low temp. signals "focus on the hardest cases" while high temp says "treat all negatives equally"
  - note: this is the same as cross-entropy loss using the exp(similarity score) as the probability
  - this is what is used in CLIP, SimCLR, most popular
  - issue: can be computationally annoying to have large batch sizes / compute the denominator
- $$ L_{BCE} = -\mathbb{E} \Big[\, {\color{teal}y_{ij}}\log\sigma\big({\color{green}t} \cdot {\color{purple}\text{sim}(z_i, z_j)} + {\color{orange}b}\big) + (1-{\color{teal}y_{ij}})\log\big(1-\sigma({\color{green}t} \cdot {\color{purple}\text{sim}(z_i, z_j)} + {\color{orange}b})\big) \,\Big] $$ Where: - $\color{teal}y_{ij}$ = label (1 if true positive pair, 0 otherwise) and $\color{green}t$ = learnable temperature (scale) - $\color{orange}b$ = learnable bias
  - can be easier to compute because it doesn't require large batches / normalization
  - easier to integrate in graded information, not just pos/neg (infoNCE sturggles because we don't usually have graded labels across examples in the batch; if you did, could use them directly)
  - used in SigLIP and more
- Proxy-NCA ([movshovitz-attias et al. 2017](https://arxiv.org/abs/1703.07464)) generalizes this by learning a proxy embedding per class and comparing samples to proxies, sidestepping the combinatorial explosion of pair/triplet sampling

# top-performing models

*Can monitor model popularity via [openrouter](https://openrouter.ai/models?output_modalities=embeddings) and some evals at [artificial analysis index](https://artificialanalysis.ai/agents/search-api)*

- baseline simple models
  - BM25 - uses TF-IDF based on word counts and document frequences
  - Simple but Tough-to-Beat Baseline for Sentence Embeddings ([arora, liang & ma, 2017](https://openreview.net/forum?id=SyK00v5xx))
    - average word embeddings in a sentence, downweighting words by their frequency
    - to remove the "common background direction", compute the top pca component from many sentence embeddings then remove that direction
  - Luxical ([merrick, datologyai, 2025](https://www.datologyai.com/blog/introducing-luxical-embeddings)) - adds a small MLP on top of BM25 that distills from a teacher model (fast, even on cpu)
  - [model2vec](https://github.com/MinishLab/model2vec) - compute word embeddings with big transformer model then cache them per-word
  - Aug-imodels ([singh, askari, caruana & gao, 2022](https://arxiv.org/abs/2209.11799)) - compute ngram embeddings then cache them
- early models just trained with bi-encoders, e.g. SBERT=Sentence BERT ([reimers & gurevych, 2019](https://arxiv.org/abs/1908.10084)), SimCSE ([gao, yao & chen, 2021](https://arxiv.org/abs/2104.08821))
  - PromptBERT ([jiang...furu wei...zhang, 2022](https://arxiv.org/abs/2201.04337)): `This sentence: “ [text] ” means [MASK]` then use the embedding of the mask token - this prevents how all raw embeddings have similar cosine similarities
    - Scaling Sentence Embeddings with LLMs ([jiang, ..., zhuang, 2023](https://arxiv.org/abs/2307.16645)): `This sentence: “ [text] ” means in one word:` then use the embedding of the final token
- next era of models started using contrastive pre-training, e.g. E5 ([wang...wei, 2022](https://arxiv.org/abs/2212.03533)), GTE ([li...zhang, 2023](https://arxiv.org/abs/2308.03281)), and BGE ([github](https://github.com/FlagOpen/FlagEmbedding))
  - this era included instruction-conditioned embeddings, e.g. Instructor ([su, ..., smith, zettlemoyer, yu, 2022](https://instructor-embedding.github.io))
  - synthetic data became important here, e.g. Promptagator ([dai…wei chang, 2022](https://arxiv.org/abs/2209.11755)) and Gecko ([lee...naim, 2024](https://arxiv.org/abs/2403.20327))
  - Nomic Embed ([nussbaum, morris, duderstadt, & mulyar, 2024](https://static.nomic.ai/reports/2024_Nomic_Embed_Text_Technical_Report.pdf)), ([blog post](https://blog.nomic.ai/posts/nomic-embed-text-v1))
  - Jina Embeddings 2 ([gunther...xiao, 2024](https://arxiv.org/abs/2310.19923)) - achieves long context (8192 tokens)
- next, models initialized using a pre-trained LLM, e.g. E5-mistral-instruct ([wang...wei, 2023](https://arxiv.org/abs/2401.00368)), SGPT ([muennighoff, 2022](https://arxiv.org/abs/2202.08904))
  - during post-training, remove attention masking so stuff is bidirectional, e.g. NV-Embed ([lee...ping, 2024](https://arxiv.org/abs/2405.17428)), LLM2Vec ([behnamghader...reddy, 2024](https://arxiv.org/abs/2404.05961))
  - Nemotron-3-Embed ([blog post, 2026](https://huggingface.co/blog/nvidia/nemotron-3-embed-wins-rteb)) - 3 sizes: 8B (BF16), 1B (BF16), 1B (NVFP4), all available with very permissive `openmdw-1.1` license
    - 8B model is adapted from Ministral-3-8B-Instruct-2512 ([mistral, jan 2026](https://arxiv.org/abs/2601.08584))
    - 1B model is adapted in two stages, first post-training Ministral-3-3B-Instruct-2512, then distilling it to 2B and posttraining, then distilling it to 1B and posttraining
    - Nemotron 3.5 Embed and Rerank ([babakhin...oldridge, 2026](https://arxiv.org/abs/2612.02850)) - keeps the text backbone fixed but adds an image encoder onto it
- query inference-time expansions
  - query2doc expansion
    - HyDE ([gao…callan, 2022](https://arxiv.org/abs/2212.10496.pdf)) - at inference time, generate synthetic doc from query + instruction & find match for that doc
  - multi-query fusion
    - InPars ([bonifacio…nogueira, 2022](https://dl.acm.org/doi/abs/10.1145/3477495.3531863)) – generate questions with GPT-3; retrieve with BM25
    - retrieve based on multiple paraphrases and then average their reciprocal ranks to get the final reciprocal ranks
  - doc2query ([noguiera, … cho, 2019](https://arxiv.org/abs/1904.08375)) – train passage-to-query model on MS MARCO then retrieve with BM-25
  - Iterative Query Expansion with Retrieval-Grounded Relevance Feedback ([bigdeli...bagheri, 2026](https://arxiv.org/abs/2606.13905)) - at inference time, expand query (with LLM), retrieve docs for expanded query, measure similarity *to original query*, then re-expand and repeat (with LLM given context)
  - Adaptive Re-Ranking ([genc, korukluoglu & allan, 2026](https://arxiv.org/abs/2606.25249)) - sends each query to the cheapest effective re-ranking strategy, cutting latency by avoiding heavy cross-encoders on simple queries
  - distilling query expansions during training time
    - SoftQE ([pimpalkhute et al., 2024](https://arxiv.org/abs/2402.12663)) - trains the query encoder to match embeddings of LLM-expanded queries
      - ExpandR ([yao et al., 2025](https://arxiv.org/abs/2502.17057)) - jointly trains the retriever on LLM expansions while aligning the LLM with DPO
    - CAPSTONE ([he et al., 2023](https://arxiv.org/pdf/2212.09114)) - moves expansion to the document side with curriculum sampling, so all generation cost is paid at indexing rather than query time
    - Retrieval-Feedback Distillation + Preference Alignment ([li & zhou, 2026](https://arxiv.org/html/2603.13776)) - Transfers retrieval-friendly expansion behavior from a teacher LLM to a compact student via retrieval feedback
      - AQE ([yang et al., 2025](https://arxiv.org/abs/2507.11042)) - finetune small LLM to generate retrieval-optimized expansions
- rerankers
  - 3 common versions: pointwise (score each document independently), pairwise (learn "A beats B"), listwise (optimize the ordering of the whole list, targeting metrics like NDCG directly)
  - early models like ms-marco-MiniLM were cross-encoders, people later found that prompting an LLM did well but was expensive, so these were distilled
  - newer models like Rank1 use reasoning for reranking
  - voyage rerank-2.5 ([aug 2025](https://blog.voyageai.com/2025/08/11/rerank-2-5/)) - includes instruction following, e.g. “Prioritize the title and ignore the abstract”
  - Retrieving a Set, Not Independent Passages: Set-Level Compatibility Learning for Efficient Set Exploration ([song & lee, 2026](https://arxiv.org/abs/2607.05712)) - Introduces a set-level retrieval framework for multi-hop QA that scores query–passage-set compatibility instead of ranking passages independently
  - jina-reranker-v3.5: An Efficient Listwise Reranker with Hybrid Attention and Self-Distillation ([nasika, wang, krasakis & xiao, 2026](https://arxiv.org/abs/2607.18152))
- contextualized chunking
  - voyage does this via explicitly training a model to output separate vectors for each chunk
  - jina does this via [late chunking](https://jina.ai/news/late-chunking-in-long-context-embedding-models/) (embed whole doc, get embeddings for a chunk by mean pooling over its tokens)
  - Contextual retreival ([anthropic blog post, 2024](https://www.anthropic.com/news/contextual-retrieval)) - prepends an LLM-generated summary to every chunk before embedding
  - pplx-embed-v2-context-9b-preview ([perplexity & turbopuffer, sep 2026](https://www.perplexity.ai/hub/blog/contextual-embedding-beyond-the-gold-passage)) ([HF](https://huggingface.co/perplexity-ai/pplx-embed-v2-context-9b-preview)) - contextual (late-chunking) embedding model trained to retrieve the answer chunk plus its supporting context, rather than a single gold passage
  - more researchy
    - RAPTOR ([sarthi...manning, 2024](https://arxiv.org/abs/2401.18059)) - build hierarchical index by embedding, clustering, summarizing, and embedding the summaries
    - Contextual Document Embeddings ([morris & rush, 2024](https://arxiv.org/abs/2410.02525)) - embed docs conditioned on other docs (requires training to do this well)

## multimodal embeddings

- image-text starts with CLIP ([openai, 2021](https://arxiv.org/abs/2103.00020)), open-source replications like OpenCLIP ([LAION/stability, 2022](https://arxiv.org/abs/2212.07143)), and improvements like MetaCLIP ([meta, 2023](https://arxiv.org/abs/2309.16671)) and EVA-CLIP ([BAAI, 2023](https://arxiv.org/abs/2303.15389))
  - SigLIP ([zhai…beyer, 2023](https://arxiv.org/abs/2303.15343)) - replace softmax InfoNCE with a pairwise sigmoid loss so each image-text pair is an independent binary problem (no batch-wide normalization → works at small batch sizes, cheaper); SigLIP 2 ([tschannen…zhai, 2025](https://arxiv.org/abs/2502.14786)) adds captioning + self-distillation + masked-prediction losses and native-resolution variants - now the default vision tower inside most VLMs (e.g. Qwen3-VL, PaliGemma)
  - LLM2CLIP ([huang…furu wei, 2024](https://arxiv.org/abs/2411.04997)) - swap CLIP's text tower for a contrastively finetuned LLM to fix the 77-token limit and bag-of-words text understanding
  - Perception Encoder ([bolya…feichtenhofer; meta, 2025](https://arxiv.org/abs/2504.13181)) - contrastive vision-language pretraining alone yields strong general features, but the best ones live in intermediate layers and need alignment tuning to pull out
- known weaknesses of dual encoders: modality gap - image and text embeddings occupy disjoint cones even after training ([liang…zou, 2022](https://arxiv.org/abs/2203.02053)); can't embed interleaved text+image; bag-of-words behavior on compositional queries
  - can have many modality embeddings aligned through images ImageBind ([meta, 2023](https://arxiv.org/abs/2305.05665)) or through text LanguageBind ([PKU, 2023](https://arxiv.org/abs/2310.01852))
  - audio-text analogue of CLIP: CLAP ([elizalde…wang; microsoft, 2022](https://arxiv.org/abs/2206.04769)), LAION-CLAP ([wu…dubnov, 2023](https://arxiv.org/abs/2211.06687))
  - EmbeddingGemma 2: Unified and Efficient Multimodal Representations ([vera...seyedhosseini, 2026](https://arxiv.org/abs/2610.37364))
    - Each modality has its own encoder feeding into a shared backbone, so you can load only what you need
- more modern multimodal embeddings are built by post-training existing large multimodal models (single backbone sees interleaved text+images, so a screenshot or PDF page is embedded directly with no OCR/ETL), e.g. VLM2Vec ([salesforce/waterloo, 2024](https://arxiv.org/abs/2410.05160)), GME ([alibaba, 2024](https://arxiv.org/abs/2412.16855)), voyage-multimodal-3 ([voyage AI, 2024](https://blog.voyageai.com/2024/11/12/voyage-multimodal-3/)), jina-embeddings-v4 ([jina AI, 2025](https://arxiv.org/abs/2506.18902)), Gemini Embedding ([google deepmind, 2025](https://arxiv.org/abs/2503.07891)), Cohere Embed v4 ([cohere, 2025](https://docs.cohere.com/docs/cohere-embed))
  - precursors that framed "universal multimodal retrieval" (any-modality query → any-modality doc, instruction-conditioned): UniIR / M-BEIR benchmark ([wei…chen, 2023](https://arxiv.org/abs/2311.17136)), MagicLens ([zhang…chang; google, 2024](https://arxiv.org/abs/2403.19651)) - mines implicitly related image pairs from the same web page and has an LLM write the relation as the instruction
  - E5-V ([BUAA/microsoft, 2024](https://arxiv.org/abs/2407.12580)): even with a *shared* MLLM encoder, untuned image and text embeddings still show a modality gap; they train on text-only NLI pairs with a "summarize in one word" prompt and it transfers to images
  - MM-Embed ([NVIDIA, 2024](https://arxiv.org/abs/2411.02571)): MLLM retrievers exhibit *modality bias* (asked for an image, they retrieve text), fixed with modality-aware hard-negative mining + a continued text-only finetuning stage to keep MTEB scores
  - hard-negative tricks: LLaVE ([lan…tang, 2025](https://arxiv.org/abs/2503.04812)) weights in-batch negatives by hardness; UniME ([gu…deng, 2025](https://arxiv.org/abs/2504.17432)) distills from a text LLM then does hard-negative finetuning, and UniME-V2 ([gu…bing, 2025](https://arxiv.org/abs/2510.13515)) uses an MLLM-as-judge to score candidates and train against *soft* matching scores rather than binary pos/neg; QQMM ([2025](https://arxiv.org/abs/2510.xxxxx)) explicitly amplifies the gradient from hard negatives in InfoNCE
  - keeping generative ability: VladVA ([ouali…tzimiropoulos, 2024](https://arxiv.org/abs/2412.04378)) and CAFe ([yu…, 2025](https://arxiv.org/abs/2503.19900)) add an autoregressive LM loss alongside contrastive loss so the embedder doesn't forget how to generate
  - MoEMB ([sep 2026](https://arxiv.org/abs/2609.08663)) - finds one embedder trained jointly over all tasks underperforms per-task models (gradient interference or capacity), motivating sparse MoE embedders
  - Douyin Multimodal Embedding ([chen…dou; bytedance, aug 2026](https://arxiv.org/abs/2608.02148)) - industrial recipe: large-scale contrastive pretraining for a broad space, then a stage that recovers the fine-grained discrimination of CoT-based models without paying generation cost at serving time
- visual document retrieval (embed page screenshots instead of extracted text)
  - DSE: Document Screenshot Embedding ([ma…lin, 2024](https://arxiv.org/abs/2406.11251)) - single-vector version
  - ColPali ([faysse…colombo, 2024](https://arxiv.org/abs/2407.01449)) - late interaction over VLM patch tokens: each page → ~1024 patch embeddings (128-d), scored with MaxSim against query tokens; introduced ViDoRe; skips chunking entirely
    - family: ColQwen2/2.5/3 (Qwen-VL backbones), ColSmol, ColModernVBERT ([teiletche…, 2025](https://arxiv.org/abs/2510.01149)) - 250M params within 0.6 nDCG of ColPali, Nemotron ColEmbed V2 ([NVIDIA, 2026](https://arxiv.org/abs/2602.03992)) - Qwen3-VL 4B/8B with bidirectional attention; projecting to 128-d keeps ~95% accuracy at 3% storage, but 1M pages still need ~180GB
    - jina-embeddings-v4 outputs *both* a 2048-d dense vector (MRL-truncatable to 128) and 128-d per-token vectors from one model, so you can trade indexing cost for precision without switching models
    - MetaEmbed ([meta, 2025](https://arxiv.org/abs/2509.18095)) - append a small set of learnable "meta tokens" and train so any prefix of them works as a multi-vector embedding → test-time scaling of retrieval quality vs cost (matryoshka over *number* of vectors)
    - storage is the pain point → training-free multi-vector compression via token pooling / anchor pruning (e.g. Structural Anchor Pruning ([2026](https://arxiv.org/abs/2601.20107))), or MUVERA-style fixed-dimensional encodings that let multi-vector sets use standard ANN
    - visual-token efficiency for single-vector models: Magic-MM-Embedding ([li…liu, 2026](https://arxiv.org/abs/2602.05275)) reduces visual tokens before pooling
  - **OpenEmbed: A Family of Frontier Multimodal Embedding Models with Open Data, Code, and Weights  ([liu...xie, 2026](https://arxiv.org/abs/2612.02432))** - start from Qwen3.5 (which is natively multimodal) and provide open post-training to get quite strong results at sizes 0.8B, 2B, 4B, and 9B
- reasoning-driven embeddings - let the MLLM think before emitting the vector
  - UME-R1 ([2025](https://arxiv.org/abs/2511.00405)) - generate a CoT then pool; RL-trained; big gains on compositional/instruction tasks but impractical to serve online
  - Embed-RL ([jiang…tang, 2026](https://arxiv.org/abs/2602.13823)) - Embedder-Reasoner RL loop where the embedder supervises the reasoner so CoT traces stay aligned with embedding tasks
  - PLUME ([he…wang, 2026](https://arxiv.org/abs/2604.02073)) - latent (non-verbal) reasoning tokens instead of explicit CoT to recover most of the gain at bi-encoder cost
- omni-modal (text + image + video + audio in one space)
  - Omni-Embed-Nemotron ([NVIDIA, 2025](https://arxiv.org/abs/2511.10954)), LCO-Embedding ([2025](https://arxiv.org/abs/2510.11693)) - language-centric omnimodal training on Qwen2.5-Omni
  - Gemini Embedding 2 ([google deepmind, may 2026](https://arxiv.org/abs/2605.27295)) - native multimodal from Gemini; arbitrary interleaved text/image/video/audio/document inputs; multi-task multi-stage contrastive training; SoTA across unimodal, cross-modal, and mixed-modal retrieval simultaneously (69.9 MTEB multilingual, 84.0 MTEB code)
  - jina-embeddings-v5-omni ([jina, 2026](https://jina.ai/news/jina-embeddings-v5-omni-multimodal-embeddings-for-text-image-audio-and-video/)) - nano (0.95B) / small (1.57B); bolts SigLIP2 vision + Whisper audio encoders onto the frozen v5 text model so text quality is bit-identical; small matches 7B omni baselines on average, video is the remaining gap
  - Conan-embedding-v3 ([2026](https://arxiv.org/abs/2606.09331)) - *merge* separately trained modality-specialist backbones; works for vision/video/doc but audio regresses because the projector was calibrated to the audio-specialist backbone ("projector drift"), fixed by re-tuning the projector with backbone frozen
  - Ovis-Omni-Embedding-3B - initialize from Qwen2.5-Omni Thinker (drop Talker + LM head), last-token pooling; leads MMEB-V3 aggregate
- video - usually samples frames and embeds them rather than explicit temporal modeling
  - voyage-multimodal-3.5 ([jan 2026](https://blog.voyageai.com/2026/01/15/voyage-multimodal-3-5/)) - videos are represented as an ordered sequence of frames and input to the model as images - every 1120 pixels of a video counts as a token, for a maximum of 32k tokens; first production video model with matryoshka dims
  - VLM2Vec-V2 ([meng…chen, 2025](https://arxiv.org/abs/2507.04590)) - extends VLM2Vec to videos + visual docs, introduces MMEB-V2
  - WAVE - unified audio-visual embeddings for audio↔video retrieva


# papers with a little trick

- mask removal (masked autoencoder MAE)-time
  - DupMAE = RetroMAE v2: Duplex Masked Auto-Encoder For Pre-Training Retrieval-Oriented Language Models ([xiao & liu, 2022](https://arxiv.org/abs/2211.08769)) - add loss so that CLS token can recover the entire input and individual token embeddings can recover bag-of-words
    - then, use low-dim representation of both embeddings concatenated as the embedding
- training-time
  - GritLM ([meunninghoff...kiela, 2024](https://arxiv.org/abs/2402.09906)) - train a single model that, given different instructions, can produce either generations or embeddings
  - Matryoshka Representation Learning ([kusupati...kakade, jain, & farhadi, 2022](https://arxiv.org/abs/2205.13147)) - in training given an embedding of full dimensionality M (e.g. 2048), learn N different distance functions for each prefix of the embedding (e.g. l2_norm(embedding[:32]), l2_norm(embedding[:64]), l2_norm(embedding[:128]), etc).
    - Beyond Matryoshka: Revisiting Sparse Coding for Adaptive Representation ([wen...you, 2025](https://arxiv.org/abs/2503.01776)) - instead learn sparse mask on top of original embedding
    - AGRAME: Any-Granularity Ranking with Multi-Vector Embeddings ([reddy...potdar, 2024](https://arxiv.org/abs/2405.15028)) - rank at varying levels of granularity while maintaining encoding at a single (coarser) level
  - EvoEmbedding: Evolvable Representations for Long-Context Retrieval and Agentic Memory ([nie, fu, feng & shan, 2026](https://arxiv.org/abs/2606.21649)) - maintains a continuously updated latent memory as it sequentially processes inputs, and uses it alongside the raw content to jointly generate embeddings
  - DREAM: Dense Retrieval Embeddings via Autoregressive Modeling ([tang & yang, 2026](https://arxiv.org/abs/2606.24667)) - instead of contrastive learning, use retriever to replace attention scores for particular heads in next-token prediction task
  - Relevance-Based Embeddings ([shevkunov, ploskonosov & prokhorenkova, 2026](https://arxiv.org/abs/2607.03515)) - rather than biencoder, generate embedding vector by concatenating the cross-encoder similarity of query to a list of support docs
  - Lightweight Fine-Tuning for Flexible Multi-Vector Compression ([josef, 2026](https://arxiv.org/abs/2607.06036)) - lightweight k-means pooling-aware fine-tuning lets ColBERT models compress vectors with no accuracy loss
  - AutoIndex: Learning Representation Programs for Retrieval ([o'nuallain...drozdov, 2026](https://arxiv.org/abs/2607.18603)) - autoresearch for learning how to embed using a fixed BM25 retriever
  - post-hoc
    - Your UnEmbedding Matrix is Secretly a Feature Lens for Text Embeddings ([wu...yan, 2026](https://arxiv.org/abs/2606.07502)) - project out directions for small SVs of unembedding matrix inverse (these are in the null space and where constant bias is held) and for large SVs (these are shared between everything and not helpful for embeddings)
- query inference-time
  - EchoEmbeddings: Repetition Improves LM Embeddings ([springer, kotha, fried, neubig, & raghunathan, 2024](https://arxiv.org/abs/2402.15449.pdf))
    - Feed a prompt such as “Rewrite the sentence: x, rewritten sentence: x” to the LM and pool the contextualized embeddings of the 2nd occurence of x


# datasets / benchmarks

- **[MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard)** - most common (but potentially overfitted) benchmark
  - [MMTEB](https://arxiv.org/abs/2502.13595) - multilingual version
  - mutimodal
    - standard: MMEB ([huang...meng, 2026](https://arxiv.org/abs/2604.23321)), MIEB: Massive Image Embedding Benchmark ([xiao...muennighoff, 2025](https://arxiv.org/abs/2504.10471))
    - visual document retrieval: [ViDoRe](https://arxiv.org/abs/2407.01449), [ViDoRe v2](https://arxiv.org/abs/2505.17166), [MIRACL-VISION](https://arxiv.org/abs/2505.11651)
    - video retrieval: [MSR-VTT](https://openaccess.thecvf.com/content_cvpr_2016/papers/Xu_MSR-VTT_A_Large_CVPR_2016_paper.pdf), [YouCook2](https://arxiv.org/abs/1703.09788), [DiDeMo](https://arxiv.org/abs/1708.01641)
  - PTEB paper ([frank & afli, 2025](https://arxiv.org/abs/2510.06730)) finds that paraphrasing MTEB test sets substantially lowers scores (suggesting overfitting)
  - SAGE: A Realistic Benchmark for Semantic Understanding ([goel, lee & ramchandran, 2025](https://arxiv.org/abs/2509.21310)) - evaluates retreival robustness under adversarial and noisy conditions
  - AIR-Bench: Automated Heterogeneous Information Retrieval Benchmark ([chen...liu, 2024](https://arxiv.org/abs/2412.13102)) - refreshable llm-generated eval data
  - Older: [BEIR benchmark](https://arxiv.org/abs/2104.08663) (part of MTEB)
- newer retrieval benchmarks
  - [RTEB](https://huggingface.co/blog/rteb) - retrieval only benchmark of 48 datasets, with 28 private datasets and 26 code-retrieval datasets; newer and hopes to avoid MMTEB overfitting
  - OBLIQ-Bench: Exposing Overlooked Bottlenecks in Modern Retrievers with Latent and Implicit Queries ([tchuindjo, shah & khattab, 2026](https://arxiv.org/abs/2605.06235))
  - EnterpriseRAG-Bench: A RAG Benchmark for Company Internal Knowledge ([sun...butler, 2026](https://arxiv.org/abs/2605.05253))
  - MAIR (Massive Instructed Retrieval) benchmark ([sun et al. 2024](https://arxiv.org/abs/2410.10127)) - dataset for instruction-informed retrieval
    - BERRI: Task-aware Retrieval with Instructions ([asai...riedel, hajishirzi, & yih, 2023](https://aclanthology.org/2023.findings-acl.225/))
    - FollowIR ([weller...soldaini, 2024](https://arxiv.org/abs/2403.15246))
- agentic search
  - BrowseComp-Plus ([chen...lin, 2025](https://arxiv.org/abs/2508.06600)) - evaluates deep research when searching a fixed corpus
    - extends BrowseComp ([wei...glaese, 2025](https://arxiv.org/abs/2504.12516)) - uses web search to evaluate QA
  - InfoDeepSeek: Benchmarking Agentic Information Seeking for RAG ([xi...yu, 2025](https://arxiv.org/abs/2505.15872))
- Long context datasets
  - [LoCo Benchmark](https://hazyresearch.stanford.edu/blog/2024-01-11-m2-bert-retrieval)
  - Jina Long Context Benchmark ([günther et al. 2023](https://arxiv.org/abs/2310.19923.pdf))
- Misc minor
  - [TREC-RAG](https://trec-rag.github.io/) dataset
  - Instructor eval: Billboard, Prompt retrieval
- Training datasets
  - Nomic 235M curated text pairs (mostly filtered from [here](https://huggingface.co/datasets/sentence-transformers/embedding-training-data))
    - Followed by supervised contrastive fine-tuning on datasets like MSMarco, NQ, NLI, HotpotQA, Fever, WikiAnswers, etc.
  - MEDI (from Instructor paper): combines 300 datasets from Super-NaturalInstructions with 30 datasets from existing collections designed for embedding training

# agentic search

*Agentic search - agent actively plans, executes, and iterates on searches to answer a query, rather than just running a single keyword lookup and handing back results*

- FastContext: Training Efficient Repository Explorer for Coding Agents ([zhang...fu, 2026](https://arxiv.org/abs/2606.14066)) - exploration models from 4B-30B
- Search-R1: Training LLMs to Reason and Leverage Search Engines with RL ([jin...han, 2025](https://arxiv.org/abs/2503.09516))
- Beyond Semantic Similarity: Rethinking Retrieval for Agentic Search via Direct Corpus Interaction ([li...zhang, 2026](https://arxiv.org/abs/2605.05242)) - agent searches the raw corpus directly using **`grep`, `find`, `bash`, shell pipelines** rather than embedding models
- Chroma Context-1: Training a Self-Editing Search Agent ([bashir, hong, jiang, & shi, 2026](https://www.trychroma.com/research/context-1))
- MemReranker: Reasoning-Aware Reranking for Agent Memory Retrieval ([li...li, 2026](https://arxiv.org/abs/2605.06132))
- Are We Ready For An Agent-Native Memory System? ([zhou...wu, 2026](https://arxiv.org/abs/2606.24775))
  - MemoryBank: Enhancing LLMs with Long-Term Memory ([zhong...wang, 2023](https://arxiv.org/abs/2305.10250)) - maintains experiences as timestamped memory streams and periodically summarizes them into higher-level reflections
- Superintelligent Retrieval Agent: The Next Frontier of Information Retrieval ([yang, ma, chen & shrivastava, 2026](https://arxiv.org/abs/2605.06647))
  - asks which terms are likely to separate the desired evidence from corpus-level confusers
  - doc side: LLM enriches each document offline with missing search vocabulary
  - query side: predicts evidence vocabulary omitted by the query & document-frequency statistics as a tool call to filter proposed terms that are absent, overly common, or unlikely to create retrieval margin
  - final retrieval step is weighted BM25 call combining the original query with the validated expansion
- GrepSeek: Training Search Agents for Direct Corpus Interaction ([salemi...zamani, 2026](https://arxiv.org/abs/2605.29307v1)) - trains a compact search agent to find, filter, and compose evidence
  from large text corpora
  - Is Grep All You Need? How Agent Harnesses Reshape Agentic Search ([sen...subbiah, 2026](https://arxiv.org/abs/2605.15184)) - grep generally outperforms vector retrieval in agentic RAG workflows, but overall accuracy depends heavily on agent harness
- MemEx: A Programmable Scratchpad for LLM Agents ([databricks research team, 2026](https://www.databricks.com/blog/memex-programmable-scratchpad-llm-agents)) - improves token efficiency with a wrapper layer over tools, that stores objects in python rather than text every time
- Adapting Embedding Models for Agent Capability Retrieval ([chen...xu, 2026](https://arxiv.org/abs/2607.17347)) - fnetunes 3 retrieval models on synthetic capability-profile data
- https://jbarrow.ai/2026-06-12-searching-fast-and-slow/:
  - ![IR-pareto-frontier](https://jbarrow.ai/2026-06-12-searching-fast-and-slow/IR-pareto-frontier.svg) ([ref](https://jbarrow.ai/2026-06-12-searching-fast-and-slow/))


# searching embeddings (approximate nearest neighbor)

- locality-sensitive hashing (outdated) is a [fuzzy hashing](https://en.wikipedia.org/wiki/Fuzzy_hashing) technique that hashes similar input items into the same "buckets" with high probability
  - idea is to project vector along random dimensions to create buckets, and then match those buckets before searching the rest
  - issue is that the number of dimensions needed to get good performance can quickly grow, obviating the benefit
  - hash collisions are maximized, rather than minimized as they are in dictionaries
  - finding embeddings via DNNs is a special case of this (e.g. might call it "semantic hashing")
<p float="left">
  <img src="../assets/lsh_index_time_dark.svg" width="45%" />
  <img src="../assets/lsh_query_time_dark.svg" width="45%" />
</p>
- k-d (k-dimensional) tree
  - balanced binary tree over data with arbitrary dimensions, where each node splits one dim
  - at inference time, go to leaf and then search all neighbors of the leaf by going back up it
  - [annoy](https://github.com/spotify/annoy) optimized this to instead use a forest of random trees and to do data-driven splitting (take 2 random points and split on the direction between them) rather than the median of a single dim
<p float="left">
  <img src="../assets/kd_tree_index_time_dark.svg" width="45%" />
  <img src="../assets/kd_tree_query_time_dark.svg" width="45%" />
</p>
- inverted file (IVF) - k-means the embeddings into clusters, then at inference first search the cluster centers before searching within the top clusters
  - to improve performance, add neighbors into mutiple clusters
<p float="left">
  <img src="../assets/ivf_index_time_dark.svg" width="45%" />
  <img src="../assets/ivf_query_time_dark.svg" width="45%" />
</p>
- product quantization ([jegou et al. 2011](https://ieeexplore.ieee.org/document/5432202)) - this speeds up the vector comparison time (different from everything else)
  - separate vector into subvectors (e.g. first half, second half), run k-means for each subvector, then replace the subvector with the index of its closest center mean
  - at inference time, split the query into the same subvectors, and pre-compute the squared distance to each of the center means for each subvector
    - then, for each vector, rather than doing the dot-product, just look up the pre-computed distances for each subvector (add them together to get the squared distance for the whole vector)
    - note: splitting vectors and clustering struggles if there are lots of correlations between different subvector parts, one fix for this is [Optimized PQ](https://www.microsoft.com/en-us/research/wp-content/uploads/2013/11/pami13opq.pdf) (OPQ), which learns a rotation to apply before splitting so the variance is balanced and decorrelated across subspaces
<p float="left">
  <img src="../assets/pq_index_time_wide_dark_v2.svg" width="45%" />
  <img src="../assets/pq_query_time_wide_dark_v2.svg" width="45%" />
</p>

- HNSW ([malkov & yashunin, 2016](https://arxiv.org/abs/1603.09320)) - Hierarchical Navigable Small World graphs (most popular modern system including Lucene, pgvector, Qdrant, Weaviate, Milvus, Pinecone's early stack for medium-large scale <10M vectors)
  - idea is to build a proximity graph over the vectors, and answer queries with greedy best-first traversal - start somewhere, repeatedly hop to the neighbor closest to the query, and search its neighbors
    - hierarchy: does search at a higher layer, then drops to neighbors in lower layer which are more refined
    - edge-selection at insert time
      - note: naive graph of neighbors doesn't work because it's very hard to find a new neighbor if you search in the wrong place; instead NSW inserts points in random order and connects each to its M nearest *at insertion time* (this leaves long-range edges from the early added nodes)
  - supports incremental inserts (although build and insert are both expensive)
    - delete is a pain
    - requires a lot of RAM (rather than disk access)
<p float="left">
  <img src="../assets/hnsw_index_time_insert_dark.svg" width="45%" />
  <img src="../assets/hnsw_layered_greedy_walk_dark.svg" width="45%" />
</p>

- moving more stuff to disk instead of RAM (default for very large scale, 100M+ vectors)
  - DiskANN ([subramanya...harsha vardhan simhadri, 2019; CMU, UT austin, & MSR](https://suhasjs.github.io/files/diskann_neurips19.pdf)) - store the full-precision vectors and graph on SSD, keep only PQ-compressed vectors in RAM
    - introduce Vamana graph construction algorithm to produces fewer, longer-range hops in the graph to minimize SSD round-trips
  - SPANN ([chen...wang, 2021](https://arxiv.org/abs/2111.08566)) - same thing but for IVF cluster approach rather than PQ
<p float="left">
  <span style="display: inline-block; width: 45%; text-align: center;">
    <b>DiskANN</b><br>
    <img src="../assets/diskann_index_time_dark.svg" width="100%" />
  </span>
  <span style="display: inline-block; width: 45%; text-align: center;">
    <b>SPANN</b><br>
    <img src="../assets/spann_index_time_dark.svg" width="100%" />
  </span>
</p>
- other considerations
  - modern libraries often deal carefully with quantization and GPU usability
  - building compressions/graphs that are filter-aware, e.g. user issues queries like "nearest neighbors WHERE tenant=X AND date>Y." should not break the search
- libraries:

| Library                                                     | What it is                                                   | Methods it connects to                                       |
| ----------------------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| [Faiss](https://github.com/facebookresearch/faiss) (Meta)   | The field's reference library, CPU and GPU. Nearly every classical index type, composable (e.g. IVF coarse layer + PQ codes + rescoring). | Brute force, IVF, PQ/OPQ, IVF-PQ (asymmetric distance computation), HNSW, scalar/binary quantization |
| [hnswlib](https://github.com/nmslib/hnswlib) (Malkov)       | The canonical lightweight HNSW implementation by the paper's author; embedded inside many engines. Sibling research library: [nmslib](https://github.com/nmslib/nmslib) (original NSW). | HNSW exactly — M, efConstruction, efSearch, diversity pruning |
| [ScaNN](https://github.com/google-research/scann) (Google)  | Partitioning plus anisotropic quantization — the PQ loss reshaped to penalize ranking-relevant error. | IVF + PQ with a smarter estimator ("train the index for the metric") |
| [DiskANN](https://github.com/microsoft/DiskANN) (Microsoft) | Vamana graphs served from SSD; Fresh (streaming) and Filtered variants. | DiskANN — α-prune build, PQ-steered beam search, packed SSD sector reads |
| [SPTAG](https://github.com/microsoft/SPTAG) (Microsoft)     | Tree-plus-graph library; home of the SPANN design used in Bing-scale search. | SPANN — in-RAM centroid routing, closure assignment for boundary vectors |
| [Annoy](https://github.com/spotify/annoy) (Spotify)         | Random-projection tree forest; mmap-friendly, immutable, simple. Largely legacy now but still deployed. | The tree lineage — the KD-tree's randomized, ensembled descendant |
| [FALCONN](https://github.com/FALCONN-LIB/FALCONN)           | Research-grade LSH (cross-polytope and hyperplane families) with multi-probe. | LSH, with the modern hash families and fewer tables          |
| [cuVS](https://github.com/rapidsai/cuvs) (NVIDIA)           | GPU-native ANN: CAGRA graph build and search, GPU IVF-PQ; build speedups that change reindexing economics. | Graph traversal + IVF-PQ, rebuilt for massive parallelism    |

| Engine                                                       | What it is                                                   | Methods it connects to                                       |
| ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| [Lucene](https://lucene.apache.org/) (→ Elasticsearch, OpenSearch, MongoDB Atlas) | Segment-based search engine whose vector support underlies Elasticsearch, OpenSearch, and Atlas Vector Search; immutable segments sidestep graph deletes. | HNSW per segment + int8/binary quantization with exact rescoring |
| [pgvector](https://github.com/pgvector/pgvector)             | Postgres extension; vectors as a column type with SQL filtering and joins. | HNSW, IVF (IVFFlat), and exact brute-force scans             |
| [Milvus](https://github.com/milvus-io/milvus)                | Distributed vector database; its Knowhere engine wraps multiple index families behind one API. | Nearly everything: Faiss indexes, HNSW, DiskANN, GPU variants |
| [Qdrant](https://github.com/qdrant/qdrant)                   | Rust vector database emphasizing payload filtering and compression. | HNSW + scalar/binary quantization; filter-aware traversal    |
| [Weaviate](https://github.com/weaviate/weaviate)             | Go vector database with hybrid (BM25 + vector) search built in. | Custom HNSW with PQ/binary compression and rescoring         |

*Notes: popularity and internals shift quickly — verify against [ann-benchmarks.com](https://ann-benchmarks.com/) before depending on any of these. The engines section contains no new algorithms: each is HNSW-or-IVF plus quantization plus the operational layer (filtering, replication, segments, hybrid search).*

- foundations of vector retrieval book ([bruch, 2024](https://arxiv.org/abs/2401.09350.pdf))
- similarity metrics
  - Anisotropy Decides Cosine vs. Rank Metrics for Text Embeddings ([parupudi, 2026](https://arxiv.org/abs/2606.29571)) - choice of similarity metric depends on embedding geometry: cosine is best when variance spreads evenly & L1-type metrics win when variance concentrates into a few directions
  - euclidean, cosine, and dot product are most common
    - when embeddings normalized to have norm 1, euclidean and dot product yield the same rankings because $$\Vert q - d\Vert ^2 = \Vert q\Vert ^2 + \Vert d\Vert ^2 - 2(q \cdot d) = 2 - 2(q \cdot d)$$


# explainable embeddings

- QA-Emb: Crafting Interpretable Embeddings by Asking LLMs Questions ([benara...gao, 2024](https://arxiv.org/abs/2405.16714)) - use yes/no questions to extract embeddings from text
  - A General Framework for Producing Interpretable Semantic Text Embeddings ([sun...yu, 2024](https://arxiv.org/abs/2410.03435)) - extend QA-Emb to systematically generate highly discriminative, low cognitive load yes/no questions
  - PromptReps: Prompting LLMs to Generate Dense and Sparse Representations for Zero-Shot Document Retrieval ([zhuang...zuccon, 2024](https://arxiv.org/abs/2404.18424))
  - InBedder: Answer is All You Need: Instruction-following Text Embedding via Answering the Question ([peng...jingbo shang, 2024](https://arxiv.org/abs/2402.09642.pdf))
    - embeddings consist of answers to questions
    - answer models are finetuned on QA datasets
    - questions are given ahead of time
  - Meta-Task Prompting Elicits Embedding from LLMs ([lei...yates, 2024](https://arxiv.org/abs/2402.18458.pdf)) - ask a few pre-canned templates e.g. "Categorize into one of these categories ___" and look at logits for the outputs as an embedding
  - Learning Interpretable Style Embeddings via Prompting LLMs ([patel, rao, kothary, mckeown, & callison-burch, 2023](https://arxiv.org/abs/2305.12696))
  - CHiLL: Zero-shot Custom Interpretable Feature Extraction from Clinical Notes with LLMs ([mcinerney...wallace, 2023](https://arxiv.org/abs/2302.12343))
    - extract interpretable feature (e.g. "Does this patient have a chronic illness?") and use in a linear model (use Flan-T5)
    - example features: 10 ICD codes + (1) Does the patient have a chronic illness? (2) Is the condition life-threatening?
  - Concept Induction: Analyzing Unstructured Text with High-Level Concepts Using LLooM ([lam...bernstein, 2024](https://arxiv.org/abs/2404.12259))
  - Explain via Any Concept: Concept Bottleneck Model with Open Vocabulary Concepts ([tan, zhou, & chen, 2024](https://arxiv.org/abs/2408.02265))
  - BC-LLM: Bayesian Concept Bottleneck Models with LLM Priors ([feng...tan, 2024](https://arxiv.org/abs/2410.15555))
    - Learning Interpretable Concept-Based Models with Human Feedback ([lage & doshi-velez, 2020](https://arxiv.org/abs/2012.02898))
    - Interpretable-by-Design Text Understanding with Iteratively Generated Concept Bottleneck ([ludan...callison-burch, 2023](https://arxiv.org/abs/2310.19660))
    - Programmatic Representation Learning with LMs ([poesia & sampaio, 2025](https://arxiv.org/abs/2510.14825)) - build decision trees on llm-extracted features
  - HypotheSAEs ([movva...pierson, 2025](https://arxiv.org/abs/2502.04382))
  - Evaluating scientific theories as predictive models in language neuroscience ([singh...huth, 2025](https://www.biorxiv.org/content/10.1101/2025.08.12.669958v1))
    - Bridging Brains and Concepts: Interpretable Visual Decoding from fMRI with Semantic Bottlenecks ([cammarota, ferrante & toschi, 2025](https://openreview.net/forum?id=K6ijewH34E))
    - Disentangling Superpositions: Interpretable Brain Encoding Model with Sparse Concept Atoms ([zeng & gallant, 2025](https://openreview.net/forum?id=3aNvX9TQTo))
      - apply sparse coding to word embeddings (e.g. eng1000) before fitting linear encoding models to mitigate feature correlations
        - normalize word embeddings before fitting so that highly frequent words (which are closer to the origin) do not end up with the same dictionary codes simply because of their frequency
      - Interpreting Brain Responses to Language with Sparse Features from LMs ([lepori, kay & tuckute, 2026](https://arxiv.org/abs/2606.06857))
- Box Embeddings: An open-source library for representation learning using geometric structures ([chheda...mccallum, 2021](https://arxiv.org/abs/2109.04997)) - allow for learning non-symmetric relations (e.g. entailment)
  - Bridging Continuous and Discrete Spaces: Interpretable Sentence Representation Learning via Compositional Operations ([huang...yu, 2023](https://arxiv.org/abs/2305.14599)) - learn interpretable compositional operations, which helps with similarities for compositional tasks
- Dense Retrievers Know More Than They Can Express ([mixedbread ai blog post, 2026](https://www.mixedbread.com/blog/latent-terms)) - use SAE followed by BM25 on SAE embeddings
- multimodal
  - SPLICE: Interpreting CLIP with Sparse Linear Concept Embeddings ([bhalla…lakkaraju, 2024](https://arxiv.org/abs/2402.10376))
    - given CLIP, build an embedding concept dictionary by taking text embeddings of a bunch of individual semantic words
    - given a new image, get its image embedding and then decompose it into a sparse, nonnegative combination of the concept dictionary (this makes it interpretable)
  - Sparse CLIP: Co-Optimizing Interpretability and Performance in Contrastive Learning ([qin...scherer, 2026](https://arxiv.org/abs/2601.20075)) - post-train CLIP to use sparse features
- Computer-vision focused
  - Axiomatic Explanations for Visual Search, Retrieval, and Similarity Learning ([hamilton, lundberg…freeman, 2021](https://arxiv.org/abs/2103.00370)) - add in “second-order” methods that look at similarities between different image features in the 2 images being compared
  - Why do These Match? Explaining the Behavior of Image Similarity Models ([plummer…saenko, forsyth, 2020](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123560630.pdf)) - generate saliency map + with an attribute based on the salient region
  - Towards Visually Explaining Similarity Models ([zheng…wu, 2020](https://arxiv.org/abs/2008.06035)) - similarity of cnn embeddings
- Interpretable entity representations through large-scale typing ([onoe & durrett, 2020](https://arxiv.org/abs/2005.00147)) - embedding is interpretable predictions for different entities
- Explaining similarity with different outputs
  - Analogies and Feature Attributions for Model Agnostic Explanation of Similarity Learners ([ramamurthy…tariq, 2022](https://arxiv.org/abs/2202.01153.pdf)) - returned explanation is an analogy (pair from the training set) rather than a saliency map
  - Sim2Word: Explaining Similarity with Representative Attribute Words via Counterfactual Explanations ([chen…cao, 2023](https://dl.acm.org/doi/full/10.1145/3563039)) - give both saliency map + counterfactual explanation

# retrieval augmented generation (RAG)

- RAG perspective paper ([asai, zhong, chen, koh, zettlemoyer, hajishirzi, & yih, 2024](https://arxiv.org/abs/2403.03187.pdf))
  - | | Granularity | Incorporation | Frequency | Training | Data order |
    | :------------------------- | :---------- | :------------ | :------------------------- | :----------------------- | :---------------------- |
    | DrQA                       | Chunks      | Input         | One-time                   | Independent              | $O\left(10^9\right)$    |
    | REALM, RAG, ATLAS          | Chunks      | Input         | One-time                   | Joint                    | $O\left(10^9\right)$    |
    | RALM, REPLUG               | Chunks      | Input         | Every $k$ tokens, One-time | Independent*             | $O\left(10^9\right)$    |
    | Active-Retriever, Self-RAG | Chunks      | Input         | Adaptive                   | Independent*, Sequential | $O\left(10^9\right)$    |
    | RETRO, InstructRetro       | Chunks      | Intermediate  | Every $k$ tokens           | Sequential               | $O\left(10^{12}\right)$ |
    | kNN LM, TRIME              | Tokens      | Output        | Every token                | Independent*, Joint      | $O\left(10^9\right)$    |
    | NPM, Copy Generator        | Phrases     | Output        | Every phrase               | Joint                    | $O\left(10^9\right)$    |
    | SPALM, Adaptive kNN        | Tokens      | Output        | Adaptive                   | Independent*, Joint      | $O\left(10^9\right)$    |
  - RAGGED: Towards Informed Design of Retrieval Augmented Generation Systems ([hsia...neubig, 2024](https://arxiv.org/abs/2403.09040.pdf)) - gives benchmark of multi-hop QA questions for evaluating RAG systems holistically
  - https://pageindex.ai/ - popular system that replaces vector-based rag with table-of-contents based search for docs that are already well organized
  - Seven Failure Points When Engineering a Retrieval Augmented Generation System ([barnet...abdelrazek, 2024](https://arxiv.org/abs/2401.05856))
- dynamic systems
  - Active RAG ([jiang...neubig, 2023](https://arxiv.org/abs/2305.06983)) - propose FLARE, which iteratively uses a prediction of the upcoming sentence to anticipate future content, which is then utilized as a query to retrieve relevant documents to regenerate the sentence if it contains low-confidence tokens
  - Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection ([asai...hajishirzi, 2023](https://arxiv.org/abs/2310.11511)) - train an LM that adaptively retrieves passages on-demand, and generates and reflects on retrieved passages and its own generations using special tokens, called reflection token
  - Infer–Retrieve–Rank: In-Context Learning for Extreme Multi-Label Classification ([d’oosterlinck, ..., potts, 2024](https://arxiv.org/abs/2401.12178.pdf))
    - Infer: an LM processes the input document and guesses a set of applicable terms
    - Retrieve: a retriever relates each predicted term to the actual label space
    - Rank: Finally, an LM is used to rerank retrieved labels
  - Adaptive-RAG: Learning to Adapt Retrieval-Augmented LLMs through Question Complexity ([jeong...park, 2024](https://arxiv.org/abs/2403.14403)) - dynamically selects the most suitable retrieval-augmented strategy based on the predicted complexity level of input query
  - From Local to Global: A Graph RAG Approach to Query-Focused Summarization ([edge...larson, 2024](https://arxiv.org/abs/2404.16130)) - build and summarize a graph of documents to be used at query time for summarizing docs
- Original papers
  - RAG for Knowledge-Intensive NLP Tasks ([lewis, perez, ...kiela, 2020](https://arxiv.org/abs/2005.11401)) - introduce idea of end-to-end RAG
  - k-nearest neighbors LM ([khandelwal…zettlemoyer, lewis, 2020](https://arxiv.org/abs/1911.00172))
  - REALM ([guu, ..., chang, 2020](https://arxiv.org/abs/2002.08909)) - retrieves document chunks from corpus and adds them to context, for open-domain QA
  - early systems
    - DrQA ([chen, weston, bordes 2017](https://arxiv.org/abs/1704.00051))
    - ORQA ([lee...toutanova, 2019](https://arxiv.org/abs/1906.00300))
- retrieval-augmented in-context learning (put retrieved info into context, or something very similar)
  - RETRO ([deepmind, 2022](https://arxiv.org/abs/2112.04426)) - nearest neighbors to model's input are retrieved, encoded, and conditioned on with chunked cross-attention
  - Decomposed prompting ([khot et al., 2022](https://arxiv.org/abs/2210.02406.pdf)) - decompose tasks via prompting which are delegated to a shared library of prompting-based LLMs dedicated to these sub-tasks
  - retrieval-in-context approach ([shi, min et al. 2023](https://arxiv.org/abs/2301.12652); [ram…shoham, 2023](https://arxiv.org/abs/2302.00083)) - retrieve docs and preprend to the context
  - LLM-Augmenter ([peng, galley...gao, 2023](https://arxiv.org/abs/2302.12813)) - (1) consolidates evidence from external knowledge for the LLM to generate responses grounded in evidence, and (2) revising LLM’s (candidate) responses using automated feedback
  - DRAGON: Diverse Augmentation Towards Generalizable Dense Retrieval [(Lin et al 2023)](https://arxiv.org/abs/2302.07452)
  - Knowledgeable Prompt-tuning ([hu et al. 2021](https://arxiv.org/abs/2108.02035)) - add knowledge-base info into the prompt search
  - Atlas: Few-shot Learning with Retrieval Augmented LMs ([meta, 2022](https://arxiv.org/abs/2208.03299))
  - GRIT: Generative Representational Instruction Tuning ([muennighoff et al 2024](https://arxiv.org/abs/2402.09906)) - train same model for text generation and retrieval tasks
  - Fine-grained Hallucination Detection and Editing for LMs ([mishra, ..., hajishirzi, 2024](https://arxiv.org/abs/2401.06855)) - train a retrieval-augmented LM to correct fine-grained hallucinations
  - RAG can even outperform LMs fine-tuned on the downstream domain data on QA ([Ovadia et al., 2023](https://arxiv.org/abs/2312.05934); [Gupta et al., 2024](https://arxiv.org/abs/2401.08406))
- Different ideas
  - Transformer Memory as a Differentiable Search Index ([tay at al 2022](https://arxiv.org/abs/2202.06991)) - Same model learns to encode documents and find closest search index (rather than retrieving with maximal inner product search)
    - Self-Retrieval: Building an Information Retrieval System with One LLM ([tang...li, 2024](https://arxiv.org/abs/2403.00801.pdf)) - LLM learns to generate retrieved document from query
  - xRAG: Extreme Context Compression for RAG with One Token ([cheng...furu wei...zhao, 2024](https://arxiv.org/abs/2405.13792))
- interpretable RAG
  - PlugMem: A Task-Agnostic Plugin Memory Module for LLM Agents ([ke yang, ..., galley, wang, gao, han, & zhai, 2026](https://empathyang.github.io/files/PlugMem.pdf)) - optimize performance vs num tokens in memory
  - T-Retriever: Tree-based Hierarchical Retrieval Augmented Generation for Textual Graphs ([wei...chen, 2026](https://arxiv.org/abs/2601.04945))

# universal representations

- Universal Sparse Autoencoders: Interpretable Cross-Model Concept Alignment ([thasarathan…derpanis, 2025](https://arxiv.org/abs/2502.03714))
  - Sparse Crosscoders for Cross-Layer Features and Model Diffing ([anthropic blog post, 2024](https://transformer-circuits.pub/2024/crosscoders/index.html)) - learn SAE across different layers of same model
  - Quantifying Feature Space Universality Across LLMs via Sparse Autoencoders ([lan…barez, 2025](https://arxiv.org/abs/2410.06981))
- From Tokens to Thoughts: How LLMs and Humans Trade Compression for Meaning ([shani, jurafsky, lecun, & shwartz-ziv, 2025](https://arxiv.org/abs/2505.17117))
  - LLM-derived clusters significantly align with human-defined conceptual categories but only modest alignment with human-perceived fine-grained semantic distinctions
  - LLMs demonstrate markedly superior information-theoretic efficiency in their conceptual representations compared to human conceptual structures
- The Platonic Representation Hypothesis ([huh, cheung, wang, & isola, 2024](https://arxiv.org/abs/2405.07987))
  - vec2vec ([jha, zhang, shmatikov, & morris, 2025](https://arxiv.org/abs/2505.12540)) - use cyclegan-style approach to translate embeddings from one space to another (without paired samples)
  - The Universal Weight Subspace Hypothesis ([kaushik...yuille, 2025](https://www.arxiv.org/abs/2512.05117))
  - Anatomy of a ML Ecosystem: 2 Million Models on Hugging Face ([laufer, oderinwale & kleinberg, 2025](https://arxiv.org/abs/2508.06811))
  - Canonicalizing Multimodal Contrastive Representation Learning ([gupta...garg, 2026](https://arxiv.org/abs/2602.17584))
  - Shared Geometry As A Rosetta Stone: Cross-Modal Alignment Without Paired Data ([schnaus...isola, 2026](https://arxiv.org/abs/2610.09411))
- Rosetta Neurons: Mining the Common Units in a Model Zoo ([dravid, ..., efros, shocher, 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Dravid_Rosetta_Neurons_Mining_the_Common_Units_in_a_Model_Zoo_ICCV_2023_paper.html))
  - Multimodal Neurons in Pretrained Text-Only Transformers ([schwettmann...torralba, 2023](https://arxiv.org/abs/2308.01544.pdf))
  - Interpreting CLIP's Image Representation via Text-Based Decomposition ([gandelsman, efros, & steinhardt, 2023](https://arxiv.org/abs/2310.05916))
  - Universal Neurons in GPT2 LMs ([gurnee...nanda, & bertsimas, 2024](https://arxiv.org/abs/2401.12181)) - study the universality of neurons across GPT2 models trained from different initial random seeds
- Text-To-Concept (and Back) via Cross-Model Alignment ([moayeri...feizi, 2023](https://arxiv.org/abs/2305.06386)) - given a new image encoder, if we want to align it to a text encoder, we can just learn a linear transformation from image embeddings to CLIP image embeddings and use the CLIP text encoder

# embedding inversions

- Generative Embedding Inversion Attack to Recover the Whole Sentence ([li...song, 2023](https://arxiv.org/abs/2305.03010)) - train projection to LM jointly to reconstruct input
  - Information Leakage from Embedding in LLMs ([wan...wang, 2024](https://arxiv.org/abs/2405.11916))
    - base embed inversion - directly pass hidden states to the LM head for generation
    - hotmap embed inversion - find input which yields embedding with greatest cosine similarity
    - embed parrot - learn a linear mapping to embedding states that is then
- vec2text ([morris et al. 2023](https://arxiv.org/abs/2310.06816)) - invert embeddings to text without using gradients
  - logit2prompt ([morris, ..., rush, 2024](https://arxiv.org/abs/2311.13647)) - recover prompt from output logits
  - output2prompt ([zhang, morris, & shmatikov, 2024](https://arxiv.org/abs/2405.15012)) - recover prompt from long text outputs (by building a model of the sparse encodings of the outputs)
  - ZSInvert: universal zero-shot embedding inversion ([zhang, morris, & shmatikov, 2025](https://arxiv.org/abs/2504.00147)) - beam search but keep prefixes that have best similarity with given embedding & train text-to-text correction model that helps refine hypotheses
    - builds on adversarial decoding ([zhang, zhang, & shmatikov, 2024](https://arxiv.org/abs/2410.02163)) - use beam search with multiple scorers besides just perplexity (e.g. for defense evasion)
- On the Theoretical Limitations of Embedding-Based Retrieval ([weller, boratko, naim & lee, 2025](https://arxiv.org/abs/2508.21038))
  - Multi-Vector Embeddings are Provably More Expressive than Single Vector Embeddings ([jayaram, 2026](https://arxiv.org/abs/2606.23475))
  - Quantifying and Expanding the Theoretical Capacity of Late-Interaction Retrieval Models ([killingback, ingale, zamani & musco, 2026](https://arxiv.org/abs/2607.05803)) - MaxSim exactly replicates non-negative inner products and extend it for exact real-valued products, improving negation queries.


# external memory enhancements for LLMs

- The AI Hippocampus: How Far are We From Human Memory? ([jia...zhu, 2026](https://arxiv.org/abs/2601.09113))
    - delineate implicit memory (neocortex, learned weights), explicit memory (hippocampus, episodic memory/RAG), agentic memory (PFC, state and scratchpad)
- Memex(RL): Scaling Long-Horizon LLM Agents via Indexed Experience Memory ([wang...wei, 2026](https://arxiv.org/abs/2603.04257))
- Engram: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs ([cheng...liang; deepseek, 2026](https://arxiv.org/abs/2601.07372))
    - STEM: Scaling Transformers with Embedding Modules ([sadhukhan...chen, 2026](https://arxiv.org/abs/2601.10639))
    - Qwen4 uses 20B ngram table of external params
- MeMo: Memory as a Model ([quek...solar-lezama, 2026](https://arxiv.org/abs/2605.15156)) - train a model to learn a corpus (replacing retrieval piece in RAG), and then use it along with a frozen LLM to retrieve knowledge
- memorizing transformers ([wu...szegedy, 2022](https://arxiv.org/abs/2203.08913)) - knn-based learned indexing + retrieval at training time
  - at test time, you just need to index the entire context and the model will be able to use it
  - kNN Prompting: Learning Beyond the Context with Nearest Neighbor Inference ([xu...zhang, 2023](https://openreview.net/forum?id=fe2S7736sNS)) - instead of verbalizer, use nearest-neighbor (nice results for dbpedia)
  - kNN-Prompt: Nearest Neighbor Zero-Shot Inference ([shi...zettlemoyer, 2022](https://arxiv.org/abs/2205.13792.pdf))
- Memory Networks ([weston, chopra, & bordes, 2014](https://arxiv.org/abs/1410.3916)) - external KB that can be read / written to (stores plain text)
    - End-To-End Memory Networks ([sukhbaatar, szlam, weston, & fergus, 2015](https://proceedings.neurips.cc/paper_files/paper/2015/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html)) - trained with less supervision for memory reading/writing
- SILO LMs: Isolating Legal Risk In a Nonparametric Datastore ([min…smith, zettlemoyer, 2023](https://arxiv.org/abs/2308.04430.pdf))
  - Use a parametric LM on open data then one of 2 nonparametric datastores: kNN LM or retrieval in-context
- A Soft and Fast Pattern Matcher for Billion-Scale Corpus Searches ([deguchi...yokoi, 2025](https://openreview.net/pdf?id=Q6PAnqYVpo))
- Hybrid computing using a neural network with dynamic external memory ([graves…hassabis, 2016](https://www.nature.com/articles/nature20101)) [see [blog post](https://jaspock.github.io/funicular/dnc.html)]
    - differentiable neural computer (DNC) - neural network that can read from and write to an external memory matrix
    - stores external memory matrix
        - reads from memory via multiplying by a vector (e.g. one-hot vector would yield single element)
    - extends Neural turing machines ([graves, wayne, & danihelka, 2014](https://arxiv.org/abs/1410.5401))
- Hopfield Networks is All You Need ([ramsaeur...hochreiter, 2020](https://arxiv.org/abs/2008.02217))
    - keys: each input has a key vector which "represents info about this input" (e.g. this is a noun)
    - queries: each input has a query vector which "asks for other inputs that would be useful context" (e.g. what adjectives describe this word)
      - in self-attention these queries also come from the input whereas in just regular attention they come from somewhere else (e.g. the output of a translation task)
    - transformer finds similarity between each key with each query then takes softmax - this provides weights for each of the inputs, as context for the original input
      - in transformer, these weights are used to weight the values but in hopfield nets we would take a weighted sum of the keys and feed it back as the input
    - as we update becomes more skewed towards the things that match the most
- pre-transformers
    - Improving Neural LMs with a Continuous Cache ([grave...usunier, 2016](https://arxiv.org/abs/1612.04426)) - cache previous embeddings as memory from a document to contextualize an LSTM
