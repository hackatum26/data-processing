# Mockup: AI in Medicine and Human Genomics in the knowledge tree

Brief for a **hardcoded mockup** for the pitch demo. Two new courses are added to the old ML tree, and the mockup
shows how their subtopics connect to the old tree's main topics and to each other.

Only the lecture slides of both courses were used.

---

## 1. Layout

```
Science
├── Machine Learning            (the old tree, unchanged)
├── AI in Medicine              (new)
└── Human Genomics              (new)
```

The two new topics sit next to Machine Learning, each in its own colour. Connections are drawn as lines between the
boxes:

- **solid**: the lecture itself shows the link;
- **dashed (suggested)**: not taught in either lecture, but follows from both. These are the "new research
  question" links for the pitch.

### Main topics of the old tree (connection targets)

| Main topic | Contains (examples) |
|---|---|
| **Classical Methods** | k-NN, decision trees, random forest, linear models, HMM, clustering, PCA, t-SNE/UMAP |
| **Neural Networks** | CNN, ResNet, U-Net, RNN/LSTM, transformer, vision transformer, protein language models (ESM), LLMs |
| **Generative Models** | autoencoder, VAE, masked autoencoder, GAN, diffusion |
| **Contrastive / Self-supervised Learning** | SimCLR, MoCo, pretext tasks |
| **Math & Inference** | probability distributions, probabilistic inference, information theory |
| **Optimization** | gradient descent, backpropagation |
| **Loss Functions** | cross-entropy, KL divergence |
| **Training & Generalization** | evaluation metrics, regularization, data augmentation, transfer learning |
| **Trustworthy ML** | explainability, uncertainty, adversarial examples, fairness, privacy |

---

## 2. AI in Medicine: subtopics

```
AI in Medicine
├── Medical Data
│   ├── Imaging Modalities (X-ray, CT, MRI, ultrasound, PET/SPECT)
│   ├── Physiological Signals (EEG, ECG, wearables)
│   ├── Large Clinical Datasets (MIMIC, UK Biobank)
│   └── Multimodal Clinical Data (imaging + history + labs)
├── Medical Image Classification
│   ├── Chest X-ray Classification (CheXpert, CheXNet)
│   ├── Mammography / Computer-aided Diagnosis
│   ├── Brain Age Estimation
│   └── Medical Vision Transformers
├── Medical Image Segmentation
│   ├── Segmentation Challenges (noise, partial volume, artefacts)
│   ├── Segmentation Evaluation (ground truth, Dice, precision/recall)
│   ├── Random-Forest Segmentation
│   ├── U-Net / nnU-Net
│   └── Transformer Segmentation
├── Image Registration
│   ├── Spatial Transformations (rigid, affine, non-linear)
│   ├── Similarity Measures (SSD, mutual information)
│   ├── Atlas-based Segmentation
│   └── Learning-based Registration (VoxelMorph)
├── Learning with Limited Labels
│   ├── Anomaly Detection
│   ├── Self-supervised Pretraining
│   ├── Class Imbalance
│   ├── Data Augmentation
│   └── Domain Shift & Adaptation
├── Clinical Domains
│   ├── History of Medical AI (expert systems → LLMs)
│   ├── Neuroimaging
│   └── Computational Pathology (multiple instance learning, foundation models)
└── Trustworthy Medical AI
    ├── Explainability (LIME, SHAP, saliency, CAM)
    ├── Uncertainty (MC dropout, ensembles)
    ├── Privacy (federated learning, differential privacy, k-anonymity)
    ├── Attacks (model inversion, membership inference, adversarial examples)
    ├── Bias & Fairness
    └── Regulation (EU AI Act)
```

## 3. Human Genomics: subtopics

```
Human Genomics
├── Foundations
│   ├── Genotype × Environment → Phenotype
│   ├── Genetic Mapping (Mendelian inheritance, markers)
│   └── Positional Cloning of Disease Genes
├── Human Genome Project
│   ├── Physical Mapping (BAC clones, ESTs)
│   ├── Public vs Private Race
│   ├── Open Science (Bermuda principles)
│   ├── Complete Genome (telomere-to-telomere)
│   └── Human Pangenome
├── Sequencing Technologies
│   ├── Sanger Sequencing
│   ├── Illumina / Short-read NGS
│   ├── Long-read Sequencing (PacBio, Nanopore)
│   └── Base Quality (Phred scores, FASTQ)
├── Genome Assembly
│   ├── Shotgun Sequencing
│   ├── Coverage (Poisson model)
│   ├── Repeat Problem (transposons, segmental duplications)
│   └── Assembly Algorithms (de Bruijn graphs)
├── Resequencing & Variation
│   ├── Variant Calling (GATK)
│   ├── Whole Genome vs Exome
│   ├── Human Genetic Variation (SNVs, structural variants)
│   ├── Population Cohorts (1000 Genomes, UK Biobank, cancer genomes)
│   ├── Single-cell & Cell Atlases
│   └── Genomic Data Ethics
└── Sequence Analysis
    ├── Homology (orthologs, paralogs)
    ├── Pairwise Alignment (Needleman–Wunsch, Smith–Waterman)
    ├── Scoring Matrices (BLOSUM)
    ├── BLAST
    └── Read Mapping (hash tables, suffix arrays, FM index)
```

---

## 4. Connections

### AI in Medicine → old tree

| AI in Medicine subtopic | Old tree main topic | Why |
|---|---|---|
| Chest X-ray Classification | Neural Networks | CheXNet is a DenseNet / CNN |
| Brain Age Estimation | Neural Networks | 3D ResNet |
| Medical Vision Transformers | Neural Networks | vision transformer |
| U-Net / nnU-Net | Neural Networks | U-Net, fully convolutional networks |
| Random-Forest Segmentation | Classical Methods | random forest per voxel |
| Segmentation Evaluation | Training & Generalization | precision, recall, F1 |
| Learning-based Registration | Neural Networks | VoxelMorph uses a U-Net |
| Registration (optimisation) | Optimization | gradient-based optimisation |
| Similarity Measures | Math & Inference | mutual information, entropy |
| Anomaly Detection | Generative Models | autoencoder / VAE / GAN trained on healthy data |
| Self-supervised Pretraining | Contrastive / Self-supervised Learning | masked autoencoders, SimCLR, MoCo |
| Data Augmentation | Generative Models | synthetic images with GANs / VAEs |
| Domain Shift & Adaptation | Training & Generalization | transfer learning |
| Pathology Foundation Models | Contrastive / Self-supervised Learning | pretrained on unlabelled slides |
| History of Medical AI | Neural Networks | LLMs and foundation models |
| Trustworthy Medical AI (all) | Trustworthy ML | explainability, uncertainty, adversarial examples, fairness, privacy |

### Human Genomics → old tree

| Human Genomics subtopic | Old tree main topic | Why |
|---|---|---|
| Coverage | Math & Inference | Poisson distribution |
| Scoring Matrices | Math & Inference | log-odds scores |
| Pairwise Alignment | Classical Methods (HMM) | *suggested:* both use dynamic programming (Needleman–Wunsch ↔ Viterbi) |
| Single-cell & Cell Atlases | Classical Methods (clustering, t-SNE/UMAP) | *suggested:* cell types found by clustering and embeddings |
| Long-read Sequencing | Neural Networks (RNN) | *suggested:* nanopore base calling with neural networks |
| Homology | Neural Networks (protein language models) | *suggested:* ESM learns homology from sequences alone |

### AI in Medicine ↔ Human Genomics (the highlight of the demo)

| AI in Medicine | Human Genomics | Link |
|---|---|---|
| Large Clinical Datasets | Population Cohorts | **UK Biobank** holds both brain scans and genomes of the same people (in both lectures) |
| Privacy | Genomic Data Ethics | *suggested:* genomes are re-identifiable; federated learning and differential privacy apply |
| Bias & Fairness | Human Pangenome | *suggested:* dataset bias ↔ one reference genome for everyone; the pangenome adds diversity |
| Image Registration | Read Mapping | *suggested:* the same task, aligning data to a reference (atlas ↔ reference genome) |
| Atlas-based Segmentation | Human Pangenome | *suggested:* many references instead of one |
| Similarity Measures | Scoring Matrices | *suggested:* both define what a "good match" is |
| Anomaly Detection | Human Genetic Variation | *suggested:* finding deviations from a healthy / reference norm |
| Segmentation Evaluation | Variant Calling | *suggested:* evaluation against a truth set with precision / recall |
| Uncertainty | Base Quality | *suggested:* a Phred score is a per-call error probability |
| Multimodal Clinical Data | Human Genetic Variation | *suggested:* genomics as one more modality next to imaging |
| Computational Pathology | Population Cohorts (cancer genomes) | *suggested:* the same tumours imaged and sequenced, so mutations can be predicted from tissue slides |

---

## 5. Demo click path

1. **UK Biobank:** two courses from two disciplines use the same dataset, and neither mentions the other.
2. **Aligning to a reference:** image registration and read mapping solve the same problem. Research question:
   *can ideas from multi-atlas registration help graph-based genome references, or the other way round?*
3. **Privacy and fairness:** what AI in Medicine teaches about bias and privacy applies directly to genomic data.

The pitch argument: the map shows links that no single lecture teaches.
