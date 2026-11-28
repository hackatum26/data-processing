# Mockup: Human Genomics in the knowledge tree, connected to AI in Medicine

Brief for a **hardcoded mockup** for the pitch demo. It adds the **Human Genomics** lecture (7 lectures, slides only)
to a new Biology branch next to the old ML tree and shows how it connects to the **AI in Medicine** topics. Those
topics are partly in the ML tree already (as methods) and partly in Biology > Medicine > AI in Medicine.

---

## 1. Structure

```
Biology                                   new branch
├── Human Genomics                        + its subnodes (section 3)
└── Medicine
    └── AI in Medicine                    the medical application topics (section 2b)
            │
            │  connections (lines, not parent links)
            ▼
Machine Learning                          the old tree, unchanged: U-Net, CNN, autoencoder, uncertainty, …
```

Read it top to bottom as one chain: **Biology → Human Genomics**, **Biology → Medicine → AI in Medicine**, and AI in
Medicine **connects to Machine Learning**. Example: Medical Image Segmentation → U-Net.
Human Genomics connects both to Medicine / AI in Medicine and directly to ML boxes (section 4).

Colours: one for Biology (Human Genomics and Medicine), one for Machine Learning (as before).

---

## 2. Where AI in Medicine is in the old tree

AI in Medicine's methods already have their own boxes in the ML tree. Each box carries the course's material
(slide links into the AI in Medicine lectures). Highlight these boxes in the mockup with a small "AI in Medicine" tag:

| Old tree main topic | Boxes with AI in Medicine material | AI in Medicine lecture |
|---|---|---|
| **Classical Methods** | Decision Tree, Random Forest (segmentation) | VL 4 |
| | Principal Component Analysis | VL 6 |
| **Neural Networks** | Multi-Layer Perceptron, CNN, Classic CNN Architectures | VL 2 |
| | ResNet & DenseNet (CheXNet), RNN, LSTM & GRU, Transformer | VL 3 |
| | Vision Transformer | VL 3, 4 |
| | Fully Convolutional Network, U-Net (nnU-Net, Probabilistic U-Net) | VL 4, 9 |
| | BERT (masked modelling) | VL 7 |
| **Generative Models** | Generative Models, Autoencoder, Variational Autoencoder, GAN | VL 6, 8 |
| | Masked Autoencoder | VL 7 |
| **Contrastive / Self-supervised** | Contrastive Learning (SimCLR, MoCo), Contrastive Loss, Self-Supervised Learning | VL 7 |
| **Learning Paradigms** | Unsupervised Learning (anomaly detection) | VL 6, 10 |
| **Training & Generalization** | Data Splits & Evaluation (ROC/AUC, Dice, class imbalance) | VL 2, 4, 8 |
| | Regularization (data augmentation), Transfer Learning (domain shift) | VL 8 |
| **Trustworthy ML** | Explainability, Uncertainty | VL 9 |
| | Adversarial Examples | VL 8, 9 |
| | Privacy & Federated Learning | VL 11 |
| | Fairness & Bias | VL 12 |

### 2b. AI in Medicine topics with no ML box → Biology > Medicine > AI in Medicine

These are about the medical domain, not about a method, so they have no box in the ML tree:

```
AI in Medicine
├── Medical Data & Imaging          imaging modalities (X-ray, CT, MRI, PET), signals (EEG, ECG), datasets (MIMIC, UK Biobank)   VL 1
├── Clinical Case Studies           chest X-ray (CheXNet), mammography, brain age estimation                                     VL 2, 3
├── Medical Image Segmentation      challenges (noise, partial volume, artefacts), ground truth vs gold standard                VL 4
├── Image Registration              transformations, similarity measures (mutual information), multi-atlas, VoxelMorph           VL 5
├── Neuroimaging                    neuroradiology, anomaly detection, multimodal integration (history, labs, imaging)           VL 10
└── Computational Pathology         digital pathology, multiple instance learning, pathology foundation models                   VL 13
```

These are the **connections from AI in Medicine to Machine Learning** (draw them as lines into the ML tree):

| AI in Medicine | Machine Learning box |
|---|---|
| Medical Image Segmentation | **U-Net** (nnU-Net), Fully Convolutional Network, Random Forest, Vision Transformer |
| Image Registration | **U-Net** (VoxelMorph), Gradient Descent & Optimizers |
| Clinical Case Studies | ResNet & DenseNet (CheXNet, brain age), CNN, Explainability (Grad-CAM) |
| Neuroimaging | Unsupervised Learning, Autoencoder / VAE / GAN (anomaly detection) |
| Computational Pathology | Self-Supervised Learning (foundation models), CNN |
| Medical Data & Imaging | Data Splits & Evaluation, Fairness & Bias, Privacy & Federated Learning |

---

## 3. Human Genomics: subtopics

```
Human Genomics
├── Foundations
│   ├── Genotype × Environment → Phenotype, the omics approach
│   ├── Genetic Mapping (Mendelian inheritance, linkage, RFLP markers)
│   ├── Positional Cloning of Disease Genes                         ↔ Medicine
│   └── Cancer as a Disease of the Genome                           ↔ Medicine
├── Human Genome Project
│   ├── Physical Mapping (YAC/BAC clones, ESTs)
│   ├── Public vs Private Race (HGP vs Celera)
│   ├── Open Science (Bermuda principles)
│   ├── Complete Genome (telomere-to-telomere, haplotype phasing)
│   └── Human Pangenome (graph-based reference)
├── Sequencing Technologies
│   ├── Sanger Sequencing
│   ├── Illumina / Short-read NGS (library prep, sequencing by synthesis, paired-end, indexing)
│   ├── Other Short-read Platforms (Ion Torrent, MGI, Element, Ultima)
│   ├── Long-range from Short Reads (linked reads, Hi-C)
│   ├── Long-read Sequencing (PacBio HiFi, Oxford Nanopore, methylation)
│   └── Base Quality & Formats (Phred score, FASTQ)
├── Genome Assembly
│   ├── Shotgun Sequencing
│   ├── Coverage (Poisson model)
│   ├── Assembly Quality (N50)
│   ├── Repeat Problem (transposons, segmental duplications)
│   └── Assembly Algorithms (overlap–layout–consensus, de Bruijn graphs)
├── Resequencing & Variation
│   ├── De novo vs Resequencing
│   ├── Variant Calling (GATK)
│   ├── Whole Genome vs Exome
│   ├── Human Genetic Variation (SNVs, structural variants)
│   ├── Population Cohorts (1000 Genomes, cancer genomes, UK Biobank, All of Us)   ↔ Medicine
│   ├── Single-cell & Cell Atlases (Human Cell Atlas)
│   ├── Genomic Data Ethics                                         ↔ Medicine
│   └── Genomes Beyond Humans (Vertebrate Genomes, Earth BioGenome)
└── Sequence Analysis
    ├── Homology (orthologs, paralogs)
    ├── Pairwise Alignment (Needleman–Wunsch, Smith–Waterman, dynamic programming)
    ├── Scoring Matrices (BLOSUM62)
    ├── BLAST
    ├── Read Mapping (hash tables, suffix arrays, FM index, STAR)
    └── Alignment Formats (SAM/BAM/VCF)
```

---

## 4. Connections: Human Genomics → AI in Medicine topics

**Solid** = both lectures show it. **Dashed (suggested)** = follows from both lectures, but neither teaches the link.
The dashed ones are the "new research question" links for the pitch.

### 4a. To the Biology > Medicine > AI in Medicine boxes

| Human Genomics | AI in Medicine | Link | Line |
|---|---|---|---|
| Population Cohorts | Medical Data & Imaging | **UK Biobank** holds brain scans and genomes of the same people | solid |
| Read Mapping | Image Registration | the same task: align data to a **reference** (reference genome ↔ atlas) | dashed |
| Human Pangenome | Image Registration (multi-atlas) | many references instead of one | dashed |
| Scoring Matrices | Image Registration (similarity measures) | both define a "good match": log-odds scores ↔ mutual information | dashed |
| Cancer as a Disease of the Genome / cancer genomes | Computational Pathology | the same tumours are imaged (H&E) and sequenced, so mutations can be predicted from tissue | dashed |
| Genotype × Environment | Neuroimaging (multimodal integration) | genome as one more modality next to imaging, history and labs: personalised medicine | dashed |

### 4b. To the ML boxes that carry AI in Medicine material

| Human Genomics | Old tree box (AI in Medicine lecture) | Link | Line |
|---|---|---|---|
| Genomic Data Ethics | Privacy & Federated Learning (VL 11) | genomes are re-identifiable: linkage attacks, federated analysis, differential privacy | dashed |
| Human Pangenome, Population Cohorts | Fairness & Bias (VL 12) | dataset bias ↔ one Eurocentric reference genome; the pangenome and diverse cohorts address it | dashed |
| Human Genetic Variation | Unsupervised Learning: anomaly detection (VL 6, 10) | finding deviations from a healthy / reference norm | dashed |
| Variant Calling | Data Splits & Evaluation (VL 4) | evaluation against a truth set (gold standard ↔ benchmark genomes): precision, recall | dashed |
| Base Quality (Phred) | Uncertainty (VL 9) | a Phred score is a calibrated per-call error probability | dashed |
| Other Short-read Platforms, indexing | Transfer Learning: domain shift (VL 8) | platform and batch effects ↔ scanner and site shift | dashed |
| Long-read Sequencing | RNN, LSTM & GRU (VL 3) | nanopore base calling turns signal sequences into bases with neural sequence models | dashed |
| Single-cell & Cell Atlases | PCA (VL 6), Self-Supervised Learning (VL 7) | dimensionality reduction of cell profiles; foundation models on millions of unlabelled cells, like pathology foundation models (VL 13) | dashed |
| Homology, Pairwise Alignment | BERT / Masked Autoencoder (VL 7) | masked modelling on sequences → protein language models (ESM) learn homology | dashed |

### 4c. To other ML boxes (no AI in Medicine material, but worth one line each)

| Human Genomics | Old tree box | Link | Line |
|---|---|---|---|
| Pairwise Alignment | Hidden Markov Model | both use dynamic programming (Needleman–Wunsch ↔ Viterbi) | dashed |
| Coverage | Probability Distributions | Poisson model of coverage | solid |

### 4d. Inside Human Genomics (short arrows in the subtree)

Genetic Mapping → Positional Cloning · Physical Mapping → Shotgun Sequencing → Coverage · Repeat Problem ← Long-read
Sequencing / Long-range from Short Reads · Long-read Sequencing → Complete Genome (T2T) · Human Pangenome → Assembly
Algorithms (graph reference) · Read Mapping → Variant Calling → Alignment Formats (VCF) · BLAST → Scoring Matrices ·
Cancer genomes → Population Cohorts.

---

## 5. Demo click path

1. **Follow the chain:** Biology → Human Genomics, Biology → Medicine → AI in Medicine → U-Net in the ML tree.
2. **UK Biobank** (Population Cohorts ↔ Medical Data & Imaging): two courses from two disciplines use the same
   dataset, and neither mentions the other.
3. **Aligning to a reference** (Read Mapping ↔ Image Registration, Pangenome ↔ multi-atlas): genomics and medical
   imaging solve the same problem. Research question: *can multi-atlas and learned-deformation ideas help
   graph-based genome references, or the other way round?*
4. **Privacy and fairness** (Genomic Data Ethics ↔ Privacy & Federated Learning, Pangenome ↔ Fairness & Bias): the
   ML tree's Trustworthy ML boxes light up for genomic data.

The pitch argument: the map shows links that no single lecture teaches.
