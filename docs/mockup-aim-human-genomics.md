# Mockup: add "AI in Medicine" and "Human Genomics" to the knowledge tree

Instructions for an agent building a **hardcoded mockup** for the pitch demo. The goal is to show how two more
courses extend the existing tree, and especially the **links between disciplines** (ML ↔ medicine ↔ genomics).

- **Base tree:** the old ML map in `ML-resources/content/tree.txt` (root `ml` "Machine Learning", sections
  `tree:` / `concepts:` / `related:`). Every id in `backticks` without an `aim-` / `hg-` prefix is an **existing id
  from that file** (e.g. `unet`, `hmm`, `xai`). Don't rename them.
- **Sources:** only the lecture slides.
  AI in Medicine I: `mock-data/AI in Medicine I/VLs/01–13`.
  Human Genomics: `~/Desktop/WS26:27/Human Genomics/lectures/Human Genomics_1–7.pdf`.
  Exercises, exams and notes are not used. `L4 p.52` = lecture 4, slide page 52.
- This is demo data. It is **not** input for the data-processing pipeline.

---

## 1. Where the two topics go in the tree

The old tree has a single root ("Machine Learning"). For the interdisciplinary story, put a new super-root above it
and give each new course its own discipline branch:

```
Science                                   sci        [root]   (new)
  Computer Science                        cs                  (new, category)
    Machine Learning                      ml                  (existing root → now a child, keep its subtree)
  Medicine                                med                 (new, category)
    AI in Medicine                        aim       [med]     (new group/colour)
  Life Sciences                           life                (new, category)
    Human Genomics                        hg        [gen]     (new group/colour)
```

Simpler fallback if the layout can't handle a new root: hang `aim` and `hg` directly below `ml` as two more
families. You lose the "different disciplines" picture, though.

New groups: `med` (AI in Medicine), `gen` (Human Genomics). In ML-resources, `Group` in `src/types.ts` and the
group check in `scripts/build.ts` need these values, plus a colour each in the CSS.

Levels as in the old tree: **category** = family / grouping box, **method** = leaf box.

---

## 2. AI in Medicine (`aim`)

Prof. Rueckert, Prof. Schnabel and guest lecturers. 13 lectures: imaging data → DL architectures → segmentation /
registration → learning with little data → clinical domains → trustworthy AI.

```
AI in Medicine                                    aim                  [med]
  Medical Data                                    aim-data
    Imaging Modalities                            aim-modalities       L1 p.27  X-ray, CT, MRI, ultrasound, SPECT/PET, PET/CT; anatomical vs functional
    Physiological Signals                         aim-signals          L1 p.39  EEG, ECG, wearables
    Large Clinical Datasets                       aim-datasets         L1 p.45  MIMIC, UK Biobank; digitalisation, standardisation
    Multimodal Clinical Data                      aim-multimodal       L10 p.39 imaging + history + clinical exam + lab tests, data integration
  Medical Image Classification                    aim-cls
    Chest X-ray Classification                    aim-cxr              L2 p.76, L3 p.23  CheXpert, CheXNet (DenseNet), Grad-CAM localisation
    Mammography CAD                               aim-mammo            L2 p.86  BI-RADS, lesion detection, computer-aided diagnosis
    Brain Age Estimation                          aim-brainage         L2 p.93  3D ResNet on MRI, bias correction, ensembles, MAE
    Medical Vision Transformers                   aim-medvit           L3 p.93  ViT for medical classification (COVID)
  Medical Image Segmentation                      aim-seg
    Segmentation Challenges                       aim-seg-challenges   L4 p.8   noise, partial volume, intensity inhomogeneity, anisotropy, artefacts, variability
    Segmentation Evaluation                       aim-seg-eval         L4 p.19  ground truth vs gold standard, confusion matrix, Dice/overlap, surface distances
    Random-Forest Segmentation                    aim-seg-rf           L4 p.40  decision-tree ensembles for voxel classification
    Deep Segmentation Networks                    aim-seg-deep         L4 p.52  dense classification, FCN, U-Net, DeepMedic, nnU-Net
    Transformer Segmentation                      aim-seg-trans        L4 p.84  ViT → segmentation, CNN–transformer hybrids
  Image Registration                              aim-reg              L5 p.3   aligning images of patients / time points / modalities
    Spatial Transformations                       aim-reg-transform    L5 p.34  rigid/affine (global), non-linear (local), coordinate systems
    Interpolation & Warping                       aim-reg-warp         L5 p.58  nearest/linear interpolation, forward vs backward mapping
    Similarity Measures                           aim-reg-sim          L5 p.68  SSD / correlation (mono-modal), joint histogram, entropy, mutual information (multi-modal)
    Registration Optimisation                     aim-reg-opt          L5 p.87  objective, line search, gradient-based, multi-resolution
    Atlas-based Segmentation                      aim-atlas            L5 p.19  multi-atlas segmentation via registration
    Learning-based Registration                   aim-reg-learn        L5 p.99  spatial transformer networks, supervised vs unsupervised, VoxelMorph, HyperMorph, AtlasMorph
  Learning with Limited Labels                    aim-limited
    Unsupervised Anomaly Detection                aim-anomaly          L6 p.65  train on healthy samples, AE/VAE reconstruction error, f-AnoGAN
    Self-supervised Pretraining                   aim-ssl              L7 p.3   pretext tasks, masked autoencoders, contrastive learning (SimCLR, MoCo)
    Class Imbalance                               aim-imbalance        L8 p.3   sensitivity vs specificity, balanced accuracy, data-level / algorithmic / hybrid methods
    Medical Data Augmentation                     aim-augment          L8 p.16  simple transforms, VAE/GAN/StyleGAN/CycleGAN synthesis
    Domain Shift & Adaptation                     aim-domain           L8 p.42  scanner/site shift at deployment, domain adaptation
  Clinical Application Domains                    aim-apps
    History of Medical AI                         aim-history          L1 p.20  MYCIN, INTERNIST-1/QMR, LLMs and foundation models
    Neuroimaging                                  aim-neuro            L10 p.1  neuroradiology, reconstruction, synthesis, longitudinal follow-up, neuro-oncology
    Computational Pathology                       aim-pathology        L13 p.2  H&E staining, digital pathology, whole-slide scanners, quality control
      Multiple Instance Learning                  aim-mil              L13 p.66 weakly supervised, slide-level labels, clinical-grade prostate cancer detection
      Pathology Foundation Models                 aim-pathfm           L13 p.78 self-supervised, tiling CNN, large "dark data" archives
  Trustworthy Medical AI                          aim-trust            L9, L11, L12
    Interpretability & Explainability             aim-xai              L9 p.8   PDP, ALE, permutation importance, LIME, SHAP, counterfactuals, saliency, CAM
    Uncertainty Estimation                        aim-uncert           L9 p.64  softmax, ensembles, test-time augmentation, MC dropout, BNNs, probabilistic U-Net
    Privacy-preserving ML                         aim-privacy          L11 p.5  federated learning, k-anonymity, linkage attacks, homomorphic encryption, SMPC, TEEs, differential privacy, DP-SGD
    Attacks on ML Models                          aim-attacks          L11 p.53 model inversion, membership inference, poisoning; L8 p.52 adversarial examples
    Bias & Fairness                               aim-fair             L12 p.9  COMPAS, Gender Shades, pulse oximeter bias, demographic parity, equalised odds, reweighting
    Regulation & Ethics                           aim-regulation       L12 p.4  EU ethics guidelines, EU AI Act
```

---

## 3. Human Genomics (`hg`)

Prof. Enard, 7 lectures: history and genetic mapping → Human Genome Project → sequencing technologies (Sanger, NGS,
long reads) → assembly → resequencing at population scale → sequence alignment and read mapping.

```
Human Genomics                                    hg                   [gen]
  Foundations of Genomics                         hg-foundations
    Genotype × Environment                        hg-gxe               L1 p.9   phenotype = genotype × environment, the omics approach
    Genetic Mapping                               hg-genmap            L1 p.78  Mendelian inheritance, linkage, RFLP markers, genetic maps
    Positional Cloning                            hg-poscloning        L1 p.92  mapping a disease trait to a gene (first disease genes 1986–90)
    Cancer as a Genome Disease                    hg-cancer            L1 p.98  motivation for the HGP, cancer resequencing
  Human Genome Project                            hg-hgp               L1 p.49, L2, L3
    Physical Mapping & Cloning                    hg-physmap           L2 p.45  YAC vs BAC libraries, STS markers, ESTs / cDNA
    Public vs Private Race                        hg-race              L2 p.91  HGP vs Celera, clone-based vs whole-genome shotgun
    Open Science Lessons                          hg-openscience       L3 p.22  Bermuda principles, data sharing, economics of the HGP
    Complete Genome (T2T)                         hg-t2t               L3 p.12, L6 p.38  what "complete" means, 2022 telomere-to-telomere genome, haplotype phasing
    Human Pangenome                               hg-pangenome         L3 p.19, L6 p.42  a reference for many people, graph-based reference
  Sequencing Technologies                         hg-seq
    Sanger Sequencing                             hg-sanger            L2 p.61  dideoxy chain termination, capillary, fluorescent dyes, automated base calling
    Base Quality & Formats                        hg-quality           L2 p.78, L4 p.96  Phred score, FASTA vs FASTQ
    Illumina Sequencing                           hg-illumina          L4 p.9   library prep (tagmentation), flow cells, cluster generation, sequencing by synthesis, paired-end, indexing, demultiplexing, index hopping
    Other Short-read Platforms                    hg-shortread         L5 p.10  454, Ion Torrent (semiconductor), MGI nanoballs, Element Aviti, Ultima
    Long-range Information from Short Reads       hg-hic               L5 p.43  linked reads, Hi-C
    Long-read Sequencing                          hg-longread          L5 p.49  PacBio SMRT / HiFi, Oxford Nanopore, direct RNA, base modifications (methylation)
  Genome Assembly                                 hg-assembly          L2 p.100, L3 p.57, L6 p.22
    Shotgun Sequencing                            hg-shotgun           L2 p.83  fragment → sequence → reassemble
    Coverage & Poisson Model                      hg-coverage          L3 p.50  sequence vs physical coverage, Poisson distribution of gaps
    Assembly Quality (N50)                        hg-n50               L2 p.106 contigs, scaffolds, N50
    Repeat Problem                                hg-repeats           L6 p.26  transposable elements, segmental duplications (~7 % of the genome)
    Assembly Algorithms                           hg-asm-algo          L6 p.44  overlap–layout–consensus, de Bruijn graphs, paired reads
  Resequencing & Human Variation                  hg-reseq             L6 p.49
    De novo vs Resequencing                       hg-denovo-reseq      L6 p.22  build a new genome vs compare against a reference
    Variant Calling Pipeline                      hg-variantcalling    L6 p.56  GATK, coverage strategy, library prep
    Whole Genome vs Whole Exome                   hg-wes               L6 p.57  targeted resequencing, hybrid capture (SureSelect)
    Human Genetic Variation                       hg-variation         L3 p.15, L6 p.65  SNVs (1000 Genomes), structural variation
    Population & Cohort Projects                  hg-cohorts           L1 p.23, L6 p.63  1000 Genomes, cancer genomes, UK Biobank, All of Us, European genome initiative
    Genomic Data Ethics                           hg-ethics            L6 p.71  ethics and data sharing as the biggest challenge
    Single-cell & Cell Atlases                    hg-singlecell        L1 p.26  single-cell RNA-seq of >13 M cells, Human Cell Atlas
    Genomes Beyond Humans                         hg-biodiversity      L6 p.73  Vertebrate Genomes Project, Earth BioGenome Project
  Sequence Analysis                               hg-seqanalysis       L7
    Homology                                      hg-homology          L7 p.7   similarity vs homology, orthologs, paralogs
    Pairwise Alignment                            hg-alignment         L7 p.28  global (Needleman–Wunsch) vs local (Smith–Waterman), dynamic programming matrix, traceback
    Scoring Matrices                              hg-scoring           L7 p.44  match/mismatch/gap scores, BLOSUM62 from protein alignments
    BLAST                                         hg-blast             L7 p.53  heuristic database search, k-letter words, speed vs sensitivity
    Read Mapping                                  hg-readmap           L7 p.66  multiple mappings, hash table / suffix array / FM index, BLAT, STAR for RNA-seq
    Alignment Formats                             hg-formats           L7 p.77  SAM / BAM / CRAM / VCF, samtools
```

---

## 4. Connections

Format as in the `related:` section of `tree.txt`: `from -> to : label`. Draw them as dotted arrows.

**evidence** says where a link comes from:
- **slides**: the lecture shows it.
- **inferred**: it follows from the slides of both courses, but neither course says it explicitly. These are the
  "new research question" links for the pitch. Give them a different style (e.g. a dashed arrow with a 💡).

### 4.1 AI in Medicine → existing ML tree (the course applies these methods)

| from | to | label | evidence |
|---|---|---|---|
| `aim-cxr` | `resnet` | CheXNet is a DenseNet | slides L3 p.25 |
| `aim-cxr` | `xai` | Grad-CAM localises pathologies | slides L2 p.85 |
| `aim-brainage` | `resnet` | 3D ResNet18 regressor | slides L2 p.96 |
| `aim-medvit` | `vit` | ViT for medical classification | slides L3 p.93 |
| `aim-seg-rf` | `rf` | random forest per voxel | slides L4 p.45 |
| `aim-seg-deep` | `unet` | U-Net / nnU-Net | slides L4 p.64 |
| `aim-seg-deep` | `fcn` | segmentation as dense classification | slides L4 p.53 |
| `aim-seg-trans` | `vit` | transformers for segmentation | slides L4 p.84 |
| `aim-seg-eval` | `eval` | precision, recall, F1, overlap | slides L4 p.24 |
| `aim-reg-learn` | `unet` | VoxelMorph predicts deformations with a U-Net | slides L5 p.116 |
| `aim-reg-opt` | `gd` | gradient-based optimisation | slides L5 p.91 |
| `aim-reg-sim` | `kl` | mutual information = KL(joint ‖ product of marginals) | slides L5 p.78 (MI), KL link inferred |
| `aim-anomaly` | `ae` | reconstruction error of healthy-trained AE | slides L6 p.71 |
| `aim-anomaly` | `vae` | VAE-based anomaly detection | slides L6 p.77 |
| `aim-anomaly` | `gan` | f-AnoGAN | slides L6 p.78 |
| `aim-ssl` | `mae` | masked autoencoders | slides L7 p.21 |
| `aim-ssl` | `simclr` | SimCLR, MoCo | slides L7 p.49 |
| `aim-augment` | `gan` | synthetic training images | slides L8 p.32 |
| `aim-domain` | `transfer` | transfer learning & domain adaptation | slides L8 p.40 |
| `aim-pathfm` | `selfsup` | self-supervised foundation models | slides L13 p.79 |
| `aim-history` | `dec` | LLMs in medicine | slides L1 p.22 |
| `aim-xai` | `xai` | applied in medicine | slides L9 |
| `aim-uncert` | `uncert` | MC dropout, ensembles, probabilistic U-Net | slides L9 p.72 |
| `aim-privacy` | `privacy` | federated learning, differential privacy | slides L11 |
| `aim-attacks` | `adv` | adversarial examples | slides L8 p.52 |
| `aim-fair` | `fair` | fairness criteria | slides L12 p.51 |

### 4.2 Inside AI in Medicine

| from | to | label | evidence |
|---|---|---|---|
| `aim-atlas` | `aim-reg` | segmentation by registering labelled atlases | slides L5 p.19 |
| `aim-neuro` | `aim-anomaly` | detecting unseen brain pathology | slides L10 p.24 |
| `aim-neuro` | `aim-multimodal` | integrating history, exams, labs | slides L10 p.46 |
| `aim-mil` | `aim-imbalance` | few positive tiles in a large slide | inferred |
| `aim-augment` | `aim-imbalance` | oversampling the rare class | slides L8 p.10 |
| `aim-attacks` | `aim-privacy` | model inversion, membership inference | slides L11 p.53 |
| `aim-medvit` | `aim-seg-trans` | from classification to segmentation | slides L4 p.84 |

### 4.3 Human Genomics → existing ML tree

| from | to | label | evidence |
|---|---|---|---|
| `hg-alignment` | `hmm` | both are dynamic programming over a matrix (Viterbi ↔ Needleman–Wunsch); profile HMMs align sequences | inferred |
| `hg-coverage` | `dist` | Poisson distribution of coverage | slides L3 p.56 |
| `hg-scoring` | `probinf` | BLOSUM = log-odds of observed vs expected pairs | slides L7 p.48 (log-odds), link inferred |
| `hg-singlecell` | `tsne` | cell atlases are visualised with t-SNE / UMAP | inferred |
| `hg-singlecell` | `clust` | cell types found by clustering | inferred |
| `hg-longread` | `rnn` | nanopore base calling with neural sequence models | inferred (L5 p.71 shows the accuracy gains) |
| `hg-homology` | `esm` | protein language models learn homology from sequences | inferred |

### 4.4 Inside Human Genomics

| from | to | label | evidence |
|---|---|---|---|
| `hg-genmap` | `hg-poscloning` | map first, then clone the gene | slides L1 p.92 |
| `hg-physmap` | `hg-shotgun` | sequence-ready map of BAC clones | slides L2 p.82 |
| `hg-shotgun` | `hg-coverage` | how much to sequence | slides L3 p.50 |
| `hg-repeats` | `hg-asm-algo` | repeats break assemblies | slides L3 p.60 |
| `hg-longread` | `hg-repeats` | long reads span repeats | slides L5 p.40 |
| `hg-hic` | `hg-repeats` | long-range information from short reads | slides L5 p.43 |
| `hg-longread` | `hg-t2t` | T2T genome built with long reads | slides L6 p.41 |
| `hg-pangenome` | `hg-asm-algo` | graph-based reference | slides L6 p.47 |
| `hg-readmap` | `hg-alignment` | fast heuristics instead of full DP | slides L7 p.68 |
| `hg-blast` | `hg-scoring` | uses BLOSUM62 | slides L7 p.58 |
| `hg-variantcalling` | `hg-readmap` | reads are mapped before calling | slides L6 p.56 |
| `hg-variantcalling` | `hg-formats` | output as VCF | slides L7 p.80 |
| `hg-quality` | `hg-illumina` | FASTQ quality scores | slides L4 p.97 |
| `hg-cancer` | `hg-cohorts` | cancer resequencing projects | slides L6 p.66 |

### 4.5 AI in Medicine ↔ Human Genomics (the interdisciplinary links, the key part of the demo)

| from | to | label | evidence |
|---|---|---|---|
| `aim-datasets` | `hg-cohorts` | **UK Biobank** holds both images and genomes of the same people | slides in both (AIM L1 p.47, HG L1 p.23 / L6 p.69) |
| `aim-privacy` | `hg-ethics` | genomes are re-identifiable: linkage attacks, federated analysis, differential privacy | inferred (AIM L11 p.26 linkage attacks + HG L6 p.71 data sharing) |
| `aim-fair` | `hg-pangenome` | dataset bias ↔ one reference genome for everyone; the pangenome adds diversity | inferred (AIM L12 p.39 race & ethnicity + HG L3 p.20) |
| `aim-reg` | `hg-readmap` | same task: align data to a **reference** (atlas ↔ reference genome) | inferred |
| `aim-atlas` | `hg-pangenome` | multi-atlas ↔ pangenome: many references instead of one | inferred |
| `aim-reg-sim` | `hg-scoring` | the objective that defines a good match (mutual information ↔ log-odds scores) | inferred |
| `aim-anomaly` | `hg-variation` | find deviations from a healthy / reference norm | inferred |
| `aim-seg-eval` | `hg-variantcalling` | evaluation against a truth set (gold standard ↔ benchmark genomes): precision, recall | inferred |
| `aim-uncert` | `hg-quality` | Phred score = calibrated per-call error probability | inferred |
| `aim-multimodal` | `hg-variation` | genomic markers as one more modality next to imaging | inferred (AIM L10 p.39 multimodal) |
| `aim-pathology` | `hg-cancer` | the same tumours imaged (H&E) and sequenced, so mutations can be predicted from slides | inferred |
| `aim-pathfm` | `hg-singlecell` | foundation models on huge unlabelled archives (slides ↔ millions of cells) | inferred |
| `aim-history` | `hg-gxe` | personalised medicine: phenotype from genotype + environment + clinical data | inferred (HG L1 p.31) |

---

## 5. Demo story

Click path for the pitch (3 clicks):

1. **UK Biobank** (`aim-datasets` ↔ `hg-cohorts`): two courses from two disciplines use the same dataset, and
   neither lecture mentions the other.
2. **Reference alignment** (`aim-reg` ↔ `hg-readmap`, `aim-atlas` ↔ `hg-pangenome`): image registration and read
   mapping solve the same problem. Research question: *can registration ideas (multi-atlas, learned deformations)
   inform graph-based genome references, or the other way round?*
3. **Privacy and fairness** (`aim-privacy` ↔ `hg-ethics`, `aim-fair` ↔ `hg-pangenome`): what AI in Medicine
   teaches about bias and privacy applies directly to genomic data.

Show the **inferred** links as "suggested connections". This is the pitch argument: the map shows links that no
single lecture teaches.

---

## 6. Notes for the implementation

- Ids: lowercase, `aim-` / `hg-` prefix, unique, no collision with `tree.txt` ids.
- Columns in `tree.txt` style are separated by 2+ spaces. The page references in the trees above are documentation;
  leave them out of `tree.txt` itself (only `label  id  [group]`).
- In ML-resources every box id needs a `content/methods/<id>.md`. For the mockup a stub with frontmatter (`type:`,
  `uses:`) and the one-line description from the tree is enough. Slide links have the form
  `[VL 04, S. 52](<AI in Medicine I/VLs/04_Image Segmentation.pdf#page=52>)`.
- If the mockup's tree component (or anything else) only supports a single root, use the fallback from section 1.
- Totals: AI in Medicine 43 boxes, Human Genomics 41 boxes (including the course boxes and categories), 67 connections
  (26 AIM → ML, 7 inside AIM, 7 HG → ML, 14 inside HG, 13 AIM ↔ HG).
