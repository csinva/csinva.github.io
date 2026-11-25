---
layout: notes
title: disease
subtitle: Some notes on alzheimer's, parkinson's, and cancer.
category: neuro
---

{:toc}

- ECT - shock therapy given to brain when patient is struggling with severe mental illness (~100k patients in the US / year)


# alzheimer's

- <img style="width: 600px; max-width: 100%;" src="../assets/26_1.svg" alt="Amyloid cascade in Alzheimer&#x27;s disease"/>
- overview
	- age-associated - tons of people get it
	- doesn't kill you, secondary complications like pneumonia will kill you
	- rate is going up
	- very expensive to treat
- *declarative* memories are affected by Alzheimer's
	- these are memories that you know
- first 2 areas to go in Alzheimer's
	1. *hippocampus*
		- patient HM had no hippocampus
			- no *anterograde* memory - learning new things
		- hippocampus stores 1 day of info
			- offloading occurs during sleep (REM sleep) to prefrontal cortex, temporal lobe, V4
			- dreaming - might see images as you are offloading
	2. *basal forebrain* - spread synapses all over cortex
		- uses *Ach*
		- ignition key for entire cortex
- alzheimer's characteristics only found in autopsy
	- *amyloid plaques*
		- maybe *A-beta* causes it
		- A-beta comes from *APP*
		- *A-beta42* binds to itself
			- prion (starts making more of itself)
			- this cycle could be exacerbated by injury
			- clumps and attracts immune system which kills local important cells
				- this could cause Alzheimer's
			- rare genetic mutations in A-beta increase probability you get Alzheimer's
			- anti-inflammation may be too late
			- can take drugs that increase Ach functions - ex. cholinergic agonists, cholinesterase inhibitors
	- *tangles*
		- tangles made of protein called *Tau*
	- most people think these are just dead cells resulting from Alzheimer's but some think they cause it

# parkinson's

- loss of substantia nigra pars compacta dopaminergic neurons
	- when you get down to 20% what you were born with
	- dopaminergic neurons form *melanin* = dark color
	- hits to head can give inflammation
- know what they need to do - don't have enough dopamine to act
- treat with L Dopa -> something like dopamine -> take out globus pallidus
- *Lewy bodies* are clumps of *alpha synuclein* - appear at dopaminergic synapses
	- clumps like A-beta42
	- associated with early-onset Parkinson's (rare) associated with genetic mutations
- *bradykinesia* - slowness of movement
- age can give parksinson's
- no evidence that toxins can induce parkinsons
- *PTP/ pesticides* can induce Parkinson's in test animals
- 1/500 people

# schizophrenia

- background
  - implicates both excitatory (glutamatergic) neurons and inhibitory (GABAergic) interneurons
- drugs
  - early approved antipsychotics blocked the dopamine D2 receptor
    - newer drugs act on muscarinic receptors
  - **rational drug design** seeks to find the biological pathway that genetic risk disrupts, then target that pathway
- GWAS finds 3 sets of resutls
  - The largest genome-wide study estimates heritability at 60–80% and found common-variant associations at 287 distinct genomic loci ([Trubetskoy et al. 2022](https://findanexpert.unimelb.edu.au/scholarlywork/1670306-mapping-genomic-loci-implicates-genes-and-synaptic-biology-in-schizophrenia))
    - many of these SNPs lie outside protein-coding sequence. They probably act by changing how much of a gene is made, not what the protein is
  - **SCHEMA** consortium (Schizophrenia Exome Meta-Analysis) sequenced the exomes of 24,248 people with schizophrenia and 97,322 controls ([Singh et al. 2022](https://abdn.elsevierpure.com/en/publications/rare-coding-variants-in-ten-genes-confer-substantial-risk-for-sch/))
    - found **10 genes at exome-wide significance**, with odds ratios of 3 to 50
  - copy-number variants
    - **22q11.2 deletion**, a loss of about 1.5–3 million DNA letters on one copy of chromosome 22 ([Jonas et al. 2014](https://pmc.ncbi.nlm.nih.gov/articles/PMC3875621))
      - Schizophrenia occurs in about one in four people with the deletion ([Cleynen et al. 2021](https://www.nature.com/articles/s41380-020-0654-3.pdf)), compared with under 1% in the general population

- levels where these different genes may converge to alter the same biological process:

  - 

  - | Level                | The question                                                 | Typical data                    |
    | -------------------- | ------------------------------------------------------------ | ------------------------------- |
    | Gene regulation      | Do risk genes control each other's expression?               | Transcriptomics, CRISPR screens |
    | Protein interactions | Do risk proteins bind the same partners or sit in the same complexes? | Interaction proteomics          |
    | Signalling           | Are risk proteins switched on and off by the same enzymes?   | Phosphoproteomics               |
    | Cell type            | Do risk genes act in the same kind of cell?                  | Single-cell sequencing          |
    | Circuit              | Do different mutations alter the same brain circuits?        | Imaging, electrophysiology      |

    

# virtual cell

- motivation
  - want to rank experiments / targets / drugs before spending wet-lab time
  - long-term: predict patient response before a trial
- **perturbation-response model** - predicts how a cell's state changes after a perturbation
  - input: an unperturbed (control) cell or population, a perturbation *p*, a context *c*; output: the perturbed state, usually a gene expression profile
  - *p* = gene knockdown (CRISPRi), knockout (CRISPR), activation (CRISPRa), drug + dose, cytokine, or combos
  - *c* = cell type / line, donor genotype, time, culture condition
- challenges
  - **destructive measurement** - scRNA-seq kills the cell, so you never see the same cell before + after
    - data is *unpaired*: a population of controls vs a population of perturbed cells
    - so the real task is predicting a *distribution* shift, though many models collapse it to a mean shift (pseudobulk delta)
  - **heterogeneity** - cell cycle, lineage bias, pre-existing epigenetic state can be as large as the perturbation signal ([adduri et al., 2025](https://arcinstitute.org/manuscripts/State))
  - **incomplete perturbation** - knockdown doesn't happen in every targeted cell, so some "perturbed" cells are effectively controls
  - **most perturbations do little** - many genes give weak or no transcriptional phenotype in a given cell type, so averages are dominated by a few strong ones
  - **generalization axes**, roughly increasing difficulty
    - unseen dose / time for a seen perturbation
    - unseen combo of seen singles
    - unseen perturbation, seen cell type
    - seen perturbation, unseen cell type / donor (**context generalization**)
    - unseen drug (needs a chemical representation)
    - the last two are what matter for drug discovery in neurons

## data

- assays
  - **perturb-seq** - pooled CRISPR screen + scRNA-seq readout; each cell carries a guide barcode so you know which gene was hit
    - aka *CROP-seq* (different guide capture)
    - CRISPRi (knockdown via dCas9-KRAB) is the workhorse: cleaner than cutting, works in non-dividing cells like neurons
  - **sci-plex / multiplexed drug screens** - chemical perturbations w/ cell hashing, so thousands of conditions go in one run
  - **cell villages** - pool many cell lines in one well, demultiplex by SNPs afterwards; cuts batch effects (used for tahoe-100M)
  - non-RNA readouts, much less modelled so far
    - imaging / morphology
    - electrophysiology, e.g. multi-electrode arrays (MEA) - key for neurons
    - proteomics, phosphoproteomics
    - label-free chemical imaging, e.g. stimulated raman scattering (SRS)
- key datasets
  - **replogle et al., 2022** - first genome-scale perturb-seq: CRISPRi on all expressed genes, >2.5M cells, K562 + RPE1 ([replogle et al., 2022](https://pmc.ncbi.nlm.nih.gov/articles/9380471))
    - transcriptional signatures predict function for poorly characterized genes
  - **norman et al., 2019** - combinatorial CRISPRa in K562; the standard combo benchmark
  - **tahoe-100M** - >100M transcriptomes, 50 cancer cell lines, ~1,100 small-molecule perturbations ([tahoe, 2025](https://huggingface.co/datasets/zhaoguoqing/Tahoe-100M))
    - 379 drugs x doses, ~53k cell-line-drug conditions; said to be 50x larger than all prior public drug-perturbed data combined ([arc, 2025](https://arcinstitute.org/news/arc-vevo))
    - **arc virtual cell atlas** - curated observational + perturbational data from >300M cells; launched w/ tahoe-100M + scBaseCount (public scRNA-seq reprocessed by AI agents) ([arc](https://arcinstitute.org/tools/virtualcellatlas))
    - **virtual cell challenge 2025 data** - ~300k H1 hESCs, 300 CRISPRi perturbations chosen to span dramatic -> subtle effects ([arc, 2025](https://arcinstitute.org/news/virtual-cell-challenge-2025))
  - neurons data (small, most of the data above is cancer lines / stem cells)
    - CRISPRi platform in iPSC-derived neurons w/ survival, CROP-seq + imaging screens ([tian et al., 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6813890))
      - found genes essential for neurons but *not* for iPSCs or cancer cells, i.e. cell type matters
    - first genome-wide CRISPRi + CRISPRa screens in human neurons; CROP-seq on neurodegeneration genes ([tian et al., 2021](https://www.nature.com/articles/s41593-021-00862-0))

## models

- baselines

  - **no change** - predict perturbed = control
  - **perturbed mean** - predict the average perturbed profile across all perturbations
  - **additive** - for a combo A+B, predict effect(A) + effect(B); hard to beat for doubles
  - **linear / PCA regression** - embed genes from the training data's correlation structure, regress perturbation effects on it ([ahlmann-eltze et al., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12328236/))

- task-specific deep models (~2019-2023)

  - **scGen** - VAE + latent vector arithmetic: learn a perturbation vector in one cell type, apply it in another
  - **CPA** (compositional perturbation autoencoder) - splits a cell's latent into basal state + perturbation + covariate embeddings, w/ an adversary stripping perturbation info out of the basal part ([lotfollahi et al., 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10258562))
  - **GEARS** - GNN over a gene-gene knowledge graph (GO), predicts single + multi-gene perturbations incl. genes never perturbed in training ([roohani et al., 2023](https://link.springer.com/10.1038/s41587-023-01905-6))
    - classifies genetic interaction subtypes: synergy, suppression, neomorphism, epistasis, redundancy
    - caveat: needs *some* combo training data to predict combos ([github](https://github.com/snap-stanford/GEARS))
    - **the prior is swappable** - this is where a neuron-specific PPI network could replace GO

- single-cell foundation models (~2023-2024)

  - idea: pretrain a transformer on tens of millions of *unperturbed* cells, then fine-tune or probe for perturbation
  - **geneformer** - ~30M transcriptomes, each cell = genes ranked by expression, masked-gene pretraining ([theodoris et al., 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10949956))
    - *in silico perturbation* = delete or move a gene's token, see how the cell embedding shifts
    - zero-shot nominated a cardiomyocyte TF that was then experimentally validated
    - fine-tuned on limited patient data to nominate cardiomyopathy targets
  - **scGPT**, **scFoundation** - same family, generative / masked pretraining on 30-50M cells

- set-based "virtual cell" models (2025-)

  - **state** (arc) - two interlocking modules ([arc, 2025](https://arcinstitute.org/news/virtual-cell-model-state))
    - *state embedding (SE)* - per-cell representation, pretrained on ~170M observational cells
    - *state transition (ST)* - transformer over *sets* of cells, mapping a control population to a perturbed population
    - trained on >100M perturbed cells across 70 cell lines; noncommercial license
    - working on sets handles heterogeneity + the unpaired problem rather than pretending cells are matched
    - arc claims it's the first in this area to consistently exceed simple linear methods ([biopharmatrend](https://biopharmatrend.com/post/1302-arc-institute-releases-its-first-virtual-cell-model-trained-on-270-million-cells))
    
  - **stack** (arc) - in-context learning: prompt w/ example cells from a new context, no fine-tuning ([arc](https://arcinstitute.org/news/foundation-model-stack))
    
    - arc's own division of labour: stack to generate hypotheses across contexts, state to extend them once you've run perturbation experiments

## eval

- **deep models vs linear baselines** - 5 foundation models + 2 other DL models benchmarked against deliberately simple baselines; *none* outperformed them for single or double perturbations ([ahlmann-eltze et al., 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12328236/))

  - doubles: the additive model wins
  - unseen singles: PCA-based linear regression wins
- **systematic variation** - perturbed and control cells differ consistently for reasons unrelated to the specific perturbation: panel selection bias, shared stress response, confounders ([viñas torné et al., 2025](https://cris.huji.ac.il/en/publications/systema-a-framework-for-evaluating-genetic-perturbation-response-/))

  - common metrics reward predicting that shared shift, so scores are overestimated
  - across 10 datasets (3 technologies, 5 cell lines), the amount of systematic variation correlated w/ model scores ([brbic lab](https://brbiclab.epfl.ch/?p=1093))
    - *systema*'s fix: score perturbation-*specific* effects, e.g. use the perturbed mean as reference rather than control
- counterpoint: miller et al. argue DL models *do* beat uninformative baselines once metrics are well calibrated, e.g. MSE weighted by DE genes ([huber, 2025 slides](https://www.huber.embl.de/users/whuber/talks/2025-11-19-EMBL-EBI-Industry-Workshop.pdf))
- **virtual cell challenge 2025** - framed as "can a computational model stand in for an actual perturb-seq experiment?" ([genomeweb](https://www.genomeweb.com/node/646871))
- models not yet consistently outperforming naive baselines across all metrics, though core capabilities improved ([arc](https://arcinstitute.org/news/virtual-cell-challenge-2025-wrap-up))
    - a *regression model* (turbine) placed at the top ([turbine](https://turbine.ai/?p=2537))

    - 2026 edition moves to unseen cell contexts

- metrics you'll see

  - pearson delta (correlation of predicted vs true change from control) - most inflated by systematic variation
  - MSE / MAE on top DE genes
  - DE gene overlap (precision / recall of called DE genes)
  - perturbation discrimination - given a profile, can you identify which perturbation produced it?
  - distributional: MMD, energy distance

## applying the virtual cell to neurons (speculative)

- data loop
  - patient-derived iPSCs differentiated into disease-relevant neuron subtypes
  - arrayed + pooled CRISPRi/a and compound perturbations, run by robots
  - readouts: scRNA-seq + MEA + imaging + label-free chemistry (SRS) + proteomics, ideally as time series
  - model proposes the next experiments
    - pick perturbations where the model is most uncertain, or most decision-relevant
    - this is where robotics + model compound: data is generated *for* the model rather than scraped, which is the main argument for owning wet lab + ML in one building
- modelling choices
  - **context = donor genotype** - each patient line is a context *c*
    - *c* carries polygenic score, CNVs (e.g. 22q11.2), rare variants
    - goal: predict drug effect in a donor's neurons not seen in training
  - **multimodal state** - expression alone likely misses the mechanism
    - ex. their in-licensed ACD856 is a Trk positive allosteric modulator, acting through phosphorylation + synaptic function; transcriptional changes may be small, slow, or secondary
    - so you want encoders for MEA traces, imaging, phosphoproteomics, w/ a shared latent space
  - **priors from network biology** - replace GEARS-style GO graphs w/ neuron-specific PPI networks
    - ex. lage lab's schizophrenia modules (GRIA3, HCN4, and the SETD1A/TRIO/RB1CC1/AKAP11/SRRM2 hub) as graph structure
  - pretrain public, fine-tune proprietary - use cancer / stem-cell scale (state, tahoe) for general response structure, fine-tune on neuron data
  - time - neurons mature over weeks, drug effects unfold over hours to days, so dynamics rather than snapshots
  - chemistry - drug embeddings (graph / SMILES) so the model can score analogues of the clinical asset, as CPA does for unseen drugs
- challenges
  - unlike cancer cells, neurons don't keep dividing so they must be differentiated fresh from stem cells regularly
  - models trained on cancer don't seem to generalize to predicitng neurons
    - perturbing *Mef2c* in neurons did not correlate with knockout data from iPSC-derived microglia (R = 0.05) — essentially zero transfer between two human-relevant cell types. [biorxiv](https://www.biorxiv.org/content/10.64898/2026.03.16.711480v1.full)
    - *Grin2a* and *Grin2b*, two subunits of the same receptor, hit overlapping populations but their shared differentially-expressed gene effects were anti-correlated in L2/3 cortical neurons (Pearson R = −0.516). Losing Grin2a raised activity-dependent and presynaptic genes; losing Grin2b raised structural and membrane genes. [biorxiv](https://www.biorxiv.org/content/10.64898/2026.03.16.711480v1.full)
  - existing models (State, Geneformer, scGPT, CPA and GEARS all predict gene expression) tend to predict gene expression, whereas in neurons we care about other stuff (e.g. electrical signalling)


# digital pathology

## basics

- **pathologists** work with tissue samples either visually or chemically
   - *anatomic* pathology relies on the microscope whereas *clinical* pathology does not
- pathologists convert from tissue image into written report
- when case is challenging, may require a second opinion (v rare)
- steps (process takes 9-12 hrs): ![tissue_prep](../assets/tissue_prep.png)
   - tissue is surgically removed
      - more tissue collected is generally better (gives more context)
      - this procedure is called a *biopsy*
      - much is written down at this step (e.g. race, gender, locations in organ, different tumors in an organ) that can't be seen in slide alone
   - fixation: keeps the tissue stable (preserves dna also) - basicallly just soak in formalin
   - dissection: remove the relevant part of the tissue
   - tissue processor - removes water in tissue and substitute with wax (parafin) - hardens it and makes it easy to cut into thin strips
   - microtone - cuts very thin slices of the tissue (2-3 microns)
   - staining
      - **H & E** - hematoxylin and eosin stain - most popular (~80%) - colors the cells in a specific way, bc cells are usually pretty transparent
         - hematoxylin stains nucleic acids blue
         - eosin stains proteins / cytoplasm pink/red
      - **immunohistochemistry (IHC)** - tries to identify cell lineage: 10-15%
         - identifies targets
         - use antibodies tagged with chromophores to tag tissues
      - gram stain - highlights bacteria
      - giemsa - microorganisms
      - others...for muscle, fungi
   - viewing
      - usually analog - put slide on something that can move / rotate
      - whole-slide image (WSI) - resulting entire slide
         - tissue microarray (TMA) - smaller, fits many samples onto the same slide
      - with paige: put slide through digital scanner (only 5% or so of slides are currently digital)
   - later on, board meets to decide on treatment (based on pathology report)
      - usually some discussion betweeon original imaging (pre-biopsy) and pathologist's interpretation
   - resection - after initial diagnosis, often entire tumor is removed (**resection**)
- how can ai help?
	- can help identify small things in large images
	- can help with conflict resolution
- after (successful) neoadjuvant chemotherapy, problem becomes more difficult
   - very few remaining cancer cells
   - cancer/non-cancer cells become harder to distinguish (esp. for prostate)
   - tumor bed is patchily filled with cancer cells - need to better clarify presence of cancer


## papers

- Deep Learning Models for Digital Pathology ([bentaieb & hamarneh, 2019](https://arxiv.org/abs/1910.12329))
   - note: alternative to histopathology are more expensive / slower (e.g. molecular profiling)
   - to promote consistency and objective inter-observer agreement, most pathologists are trained to follow simple algorithmic decision rules that sufficiently stratify patients into reproducible groups based on tumor type and aggressiveness
   - magnification usually given in microns per pixel
   - WSI files are much larger than other digital images (e.g. for radiology)
   - DNNs can be used for many tasks: beyond just classification, there are subtasks (e.g. count histological primitives, like nuclei) and preprocessing tasks (e.g. stain normalization)
   - challenge: multi-magnification + **high dimensions** (i.e. millions of pixels)
      - people usually extract smaller patches and train on these
         - this loses larger context
         - one soln: pyramid representation: extract patches at different magnification levels
         - one soln: stacked CNN - train fully-conv net, then remove linear layer, freeze, and train another fully-conv net on the activations (so it now has larger receptive field)
         - one soln: use 2D LSTM to aggregate patch reprs.
      - challenge: annotations only at the entire-slide level, but must figure out how to train individual patches
         - e.g. use aggregation techniques on patches - extract patch-wise features then do smth simple, like random forest
         - e.g. treat as weak labels or do multiple-instance learning
            - could just give slide-level label to all patches then vote
      - can use transfer learning from related domains with more labels
   - challenge: class imbalance
      - can use boosting approach to increase the likelihood of sampling patches that were originally incorrectly classified by the model
   - challenge: need to integrate in other info, such as genomics
   - when predicting histological primitives, often predict pixel-wise probability maps, then look for local maxima
      - can also integrated domain-knowledge features
      - can also have 2 paths, one making bounding-box proposals and another predicting the probability of a class
      - alternatively, can formulate as a regression task, where pixelwise prediction tells distance to nearest centroid of object
      - could also just directly predict the count
   - can also predict survival analysis
- Clinical-grade computational pathology using weakly supervised deep learning on whole slide images ([campanella et al. 2019](https://www.nature.com/articles/s41591-019-0508-1))
   - use slide-level diagnosis as "weak supervision" for all contained patches
   - 1st step: train patch-level CNNs using MIL
      - if label is 0, then all patches should be 0
      - if label is 1, then only pass gradients to the top-k predicted patches
   - 2nd step: use RNN (or another net) to combine info across *S* most suspicious tiles
- Human-interpretable image features derived from densely mapped cancer pathology slides predict diverse molecular phenotypes ([diao et al. 21](https://www.nature.com/articles/s41467-021-21896-9))
- An artificial intelligence algorithm for prostate cancer diagnosis in whole slide images of core needle biopsies: a blinded clinical validation and deployment study ([pantanowitz et al. 2020 - ibex](https://www.thelancet.com/journals/landig/article/PIIS2589-7500(20)30159-X/fulltext))
   - 549 train, 2501 internal test slides, 1627 external validation
   - predict cancer prob., gleason score 7-10, gleason pattern 5, perneural invasion, cancer percentage
   - algorithm
      - GB classifies background / non-background / blurry using hand-extracted features for each tile
      - each tile gets predicted probability for 18 pre-defined classes (e.g. GP 3)
         - ensemble of 3 CNNs that operate at different magnifications
      - aggregation: 18-probability heatmaps are combined to calculate slide-level scores
         - ex (for predicting cancer): sum the cancer-related channels in the heatmap, apply 2x2 local averaging, then take max

## datasets

- [ARCH](https://warwick.ac.uk/fac/cross_fac/tia/data/arch) - multiple instance captioning dataset to facilitate dense supervision of CP tasks

# cancer

## overview

- **tumor** = neoplasm - a mass formation from an uncontrolled growth of cells
   - benign tumor - typically stays confined to the organ where it is present and does not cause functional damage
   - malignant tumor = cancer - comprises organ function and can spread to other organs (**metastasis**)
- relation network based aggregator on patches
- lymphatic system drains fluids (non-blood) from organs into *lymph nodes*
   - cancer often mestastasize through these
- **staging** - describes where cancer is located and where it has spread
   - **clinical staging** - based on non-tissue things
   - **pathological staging** - elements of staging pTNM
      - size / depth of *tumor* "T"
      - number of lymph *nodes* / how many had cancer "N"
      - number of *metastatic* foci in non-lymph node organ "M"
      - these are combined to determine the cancer stage (0-4)
- **prognosis** - chance of recovery

### treatments

- chemo
   - traditional chemotherapy disrupts cell replication
      - hair loss and gastrointestinal symptoms occur bc these cells also rapidly replicate
   - *adjuvant* chemotherapy - after cancer is removed, most common
   - *neoadjuvant* chemo - after biopsy, but before resection (when very hard to remove)
- targeted therapies
   - ex. address genetic aberration found in cancer cells
   - immunotherapy - enhance body's immune response to cancer cells (so body will attack these cells on its own)
      - want the antigens on the tumor to be as different as possible (so they will be characterized as foreign)
      - to measure this, can conduct total mutational burden (TMB) or miscrosatellite instability (MSI) test
         - genetic tests - hard to do by looking at glass slide
      - some tumors express receptors (e.g. CTLA4, PD1) that shut off immune cells - some drugs try to block these receptors

## prostate cancer

- tests
   - feel with finger
   - antigen test - blood test
   - ultrasound - probe inserted
   - biopsy - needle inserted to take out tissue
- grading
   - stages (they have subdivisions, e.g. IIA, IIB, IIC)
      - I - early, slow-growing
      - II - small, but risky
      - III - likely to spread
      - IV - has spread beyond the prostate
      - recurrent - has come back after treatment
   - in addition to stages 0-4, prostate cancer is also given **Gleason score**
      - look at 2 biggest cancer regions and identifies them as a **Gleason pattern** from 3 (best) to 5 (worst)
      - this results in a sum (e.g. 5+4, 3+4) - note 3+4 is not same as 4+3
- treatments
   - prostatectomy - remove the prostate
   - radiation therapy - kills specifically cancer cells
   - radiative seed implants - implated into prostate to kill cancer cells
   - cryotherapy - kill prostate cancer cells by freezing them
   - hormone therapy - block hormone which grows prostate cancer cells
   - chemotherapy
- human benchmarks
   - [Interobserver Variation in Prostate Cancer Gleason Scoring: Are There Implications for the Design of Clinical Trials and Treatment Strategies?](https://www.clinicaloncologyonline.net/article/S0936-6555(97)80005-2/pdf)
      - 71 patients, 213 scored observations, 3 pathologists
      - weighted pairwise kappas: 0.16, 0.29, 0.23
      - (unweighted): 0.15, 0.29, 0.24
   - [Interobserver reproducibility of Gleason grading of prostatic carcinoma: General pathologists](https://www.sciencedirect.com/science/article/abs/pii/S0046817701974568)
      - 38 biopsies, 41 pathologists
      - consensus grade groups: [2-4, 5-6, 7, 8-10]
      - overall kappa: 0.435
   - [Interobserver variability in Gleason histological grading of prostate cancer](https://pubmed.ncbi.nlm.nih.gov/27416104/)
      - 407 slides, 2 pathologists
      - primary gleason: k=0.34
      - secondary gleason: k=0.37
      - sum: k=0.43
- ai papers
   - Learning Whole-Slide Segmentation from Inexact and Incomplete Labels using Tissue Graphs ([anklin et al. 2021](https://arxiv.org/abs/2103.03129))
      - SegGini, a weakly supervised segmentation method using graphs
         - constructs a tissue-graph for WSI (node is tissue region)
         - weakly-supervised segmentation via node classification
      - data
         - [UZH dataset](https://www.nature.com/articles/sdata201714) - 5 five TMAs with 886 spots (each 3100×3100 pixels) with complete pixel-level annotations and inexact image-level gradess
         - [SICAPv2 dataset](https://www.sciencedirect.com/science/article/abs/pii/S016926072031470X) - 155 WSIs and 18,783 tiles of size 512×512 with complete pixel annotations

## bladder cancer

- tests
   - urinalysis - look for things like blood in urine
   - urine cytology - use microscope to look for cancer cells in urine
   - urine tests for specific tumor parkers
   - cystoscopy - invasive lens takes image of bladder
   - tests lead to a biopsy
- grading
   - invasiveness: can be non-invasive, invasive (grows into deeper layers of bladder)
      - superficial = non-muscle invasive - hasn't grown into main muscle layer of bladder
   - grade: again asigned stages 0 - IV based on TNM
      - low-grade = well-differentiated
      - high-grade (worse) = poorly differentiated, undifferentiated
- human benchmark
   - The reliability of staging and grading of bladder tumours. Impact of misinformation on the pathologist's diagnosis ([olsen et al. 1993](https://pubmed.ncbi.nlm.nih.gov/8290915/))
      - 4 consultant pathologists
      - 40 biopsy specimens of bladder tumours staging invasion
         - grading using Bergkvist classification
      - kappa < 0.50
- ai papers
   - Bladder cancer in the time of machine learning: Intelligent tools for diagnosis and management ([2021](https://journals.sagepub.com/doi/abs/10.1177/0391560320987169))
      - bladder cancel ranks tenth in worldwide absolute cancer incidence
   - non-pathology
      - [Integrating Diagnosis Rules into Deep Neural Networks for Bladder Cancer Staging](https://dl.acm.org/doi/abs/10.1145/3340531.3412122) - bladder cancer staging from MR images
      - [Deep Learning Approach for Assessment of Bladder Cancer Treatment Response](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6403041/) - bladder cancer treatment assessment from CT scans
   - cystoscopy - few DNN papers here
   - pathology
      - Urinary Bladder Tumor Grade Diagnosis Using Online Trained Neural Networks ([2003](https://link.springer.com/chapter/10.1007/978-3-540-45224-9_29))
         - 92 patients with BC
         - 90%, 94.9%, and 97.3%, for Grade I, II, and III respectively
         - builds on Neural network-based segmentation and classification system for automated grading of histologic sections of bladder carcinoma ([2002](https://europepmc.org/article/med/12508689))
      - Deep Learning Predicts Molecular Subtype of Muscle-invasive Bladder Cancer from Conventional Histopathological Slides ([woerl et al. 2020](https://pubmed.ncbi.nlm.nih.gov/32354610/)) - predict *molecular subtype* using histopathology images in Cancer Genome Atlas Urothelial Bladder Carcinoma dataset
- bladder basics
   - muscles in bladder contract and force urine out
      - *urethelium* - inner layer that is able to stretch (has many layers) - this is where cancer originates
         - in situ - cancer only here
         - invasive - goes into the muscle
            - if it goes into the urine, can easily test (also usually triggers blood in the urine)
      - biopsy usually looks mostly at urethelium and vessels right next to it (will not go all the way to the muscle, as this could puncture the bladder)
         - very targeted (unlike prostate biopsy), slide will come with some tag like "in area with redness" from scopy
            - 4 possibilities
               - big mass - should see cancer
               - inflammation - could be cancer or many other things (e.g. atypia vs carcinoma)
         - get many parts / sites of biopsies

**H & E slide**

- shape:

| papillary                                   | flat                                          | can also have a combo |
| ------------------------------------------- | --------------------------------------------- | --------------------- |
| ![pap_blad](../assets/pap_blad-5625041.png) | ![flat_blad](../assets/flat_blad-5625041.png) |                       |

- grade:

| low                                                     | high                                                      |
| ------------------------------------------------------- | --------------------------------------------------------- |
| ![low_grade_blad](../assets/low_grade_blad-5625041.png) | ![high_grade_blad](../assets/high_grade_blad-5625041.png) |

- when shape is flat, grade often can't be determined reliably
   - lots of names for uncertain (e.g. upump - uncertain malignant potential, or atypia)
- much easier to decide shape than grade
- once you find high grade, look for invasiveness (and deeper layers are worse)