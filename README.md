# EcoRestore Gen — Reconstruction de Zones Nuageuses par Diffusion Conditionnelle (Fiche 08)

**Auteurs :** Saad-Eddine ID HAISSOUN, EL MESKINI Mahdi  
Implémentation complète et reproductible de la **Fiche 08 — EcoRestore Gen** du module *Intelligence Artificielle Générative Visuelle*.

---

## Vue d'Ensemble

| Volet | Spécification |
| :--- | :--- |
| **Problématique** | Reconstruire les régions occultées par les nuages dans des images satellites optiques Sentinel-2 RGB tout en conservant fidèlement les zones claires observables. |
| **Architecture Générative** | **DDPM conditionnel à U-Net (`4,70 M` paramètres)** avec paramétrisation en vitesse (**`v-prediction`**), auto-attention spatiale (`16×16`, `8×8`), modulation temporelle FiLM, EMA (`0,996`), **entraîné strictement depuis zéro** (`aucun poids préentraîné`). |
| **Variantes & Ablations** | **A (Référence)** : DDPM conditionné sur l'observation RGB `y` seule (`6` canaux)<br>**B** : + Conditionnement spatial explicite par le masque binaire de nuages `M` (`7` canaux)<br>**C (Complet)** : + Perte L1 de préservation hors nuages $\mathcal{L}_{\text{pres}}$ sur $(1 - M)$ |
| **Données & Partition** | **SEN12MS-CR** (`ROIs2017_winter`, bandes RGB `B4, B3, B2`, écrêtage documenté `[0, 3200] DN`), recadrages natifs **`64×64 px`** (10 m/px), partition stricte **par ROI avant découpage** (`18` Train / `4` Val / `5` Test — **0 chevauchement géographique**). |
| **Évaluation Applicative Aval** | Classifieur d'occupation du sol **ResNet-18 gelé**, entraîné séparément sur **EuroSAT** (`64×64 px`, 10 classes) avec **3 graines indépendantes** (`98,60 % ± 0,06 %` exactitude val), jamais utilisé dans la perte du générateur. |

---

## Résultats Principaux sur ROIs de Test Tenues à l'Écart ($N = 300$ par protocole, IC 95 % Bootstrap)

### 1. Protocole Contrôlé (Nuages réels extraits superposés à des tuiles claires — Vérité terrain exacte)

| Méthode | PSNR Nuages (dB) ↑ | IC 95 % PSNR | SSIM Nuages ↑ | Erreur Hors Masque (MAE) ↓ | LPIPS ↓ | Accord EuroSAT (3 graines) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Observation nuageuse** | `6,16` | `[5,93 ; 6,38]` | `0,2188` | `0,0651` | `0,4585` | `22,22 % ± 2,08 %` |
| **Inpainting classique (Telea)** | `13,46` | `[13,06 ; 13,85]` | `0,5254` | `0,0659` | `0,3880` | `29,11 % ± 3,36 %` |
| **Variante A (DDPM RGB)** | `25,91` | `[25,42 ; 26,34]` | `0,7253` | `0,0246` | `0,1834` | `44,11 % ± 2,51 %` |
| **Variante B (+ Masque $M$)** | `25,98` | `[25,53 ; 26,41]` | **`0,7268`** | `0,0244` | `0,1839` | `43,22 % ± 0,83 %` |
| **Variante C (+ Masque + $\mathcal{L}_{\text{pres}}$)** | **`26,14`** | **`[25,79 ; 26,50]`** | `0,7110` | **`0,0213`** (`-13,4 %`) | `0,1932` | **`45,00 % ± 1,25 %`** |

### 2. Protocole Réaliste (Vraies paires multi-temporelles SEN12MS-CR prises à des dates différentes)

| Méthode | PSNR Nuages (dB) ↑ | IC 95 % PSNR | SSIM Nuages ↑ | Erreur Hors Masque (MAE) ↓ | LPIPS ↓ | Accord EuroSAT (3 graines) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Observation nuageuse** | `6,28` | `[6,02 ; 6,55]` | `0,2440` | `0,1601` | `0,4928` | `16,89 % ± 2,01 %` |
| **Inpainting classique (Telea)** | `12,72` | `[12,40 ; 13,04]` | `0,5467` | `0,1588` | `0,4048` | `21,89 % ± 0,87 %` |
| **Variante A (DDPM RGB)** | **`22,29`** | `[21,76 ; 22,79]` | **`0,6945`** | **`0,0714`** | **`0,3056`** | `33,00 % ± 2,05 %` |
| **Variante B (+ Masque $M$)** | `22,00` | `[21,45 ; 22,50]` | `0,6803` | `0,0790` | `0,3096` | **`33,56 % ± 2,08 %`** |
| **Variante C (+ Masque + $\mathcal{L}_{\text{pres}}$)** | `21,88` | `[21,45 ; 22,27]` | `0,6624` | `0,0770` | `0,3304` | `29,78 % ± 2,01 %` |

### 3. Contributions Avancées : Benchmark Multi-Familles Génératives, Halo-Aware RePaint & Extension `256×256`

Afin de comparer rigoureusement les grandes familles de l'*IA Générative Visuelle* sous le **même budget exact** (`4 500` pas × batch `32`, mêmes entrées `[cloudy, mask]`, même sélection sur validation), nous avons entraîné depuis zéro un **U-Net déterministe (`UNet-L1`, `4,34 M`)** et un **GAN conditionnel `Pix2Pix` (`U-Net 4,34 M` + `Spectral PatchGAN 1,26 M`)**, et conçu **Halo-Aware RePaint** (adaptation physique de RePaint CVPR 2022 excluant le halo translucide de cirrus de 4 px autour du masque binaire $M$) :

| Famille Générative | Méthode | PSNR Nuages (dB) ↑ | MAE Hors Masque ↓ | LPIPS ↓ | **FID-512** ↓ | **Accord EuroSAT** ↑ | Incertitude |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Entrée dégradée* | **Nuageux** | `6,16` | `0,0651` | `0,4585` | `0,525` | `22,11 %` | Non |
| *PDE Classique* | **Telea (2004)** | `13,46` | `0,0659` | `0,3880` | `0,389` | `29,11 %` | Non |
| *CNN Déterministe* | **UNet-L1 (`4,34 M`)** | **`27,85`** *(flou)* | `0,0255` | `0,2808` | `0,225` | `34,44 %` | Non |
| *GAN Conditionnel* | **Pix2Pix cGAN (`PatchGAN`)** | `25,64` | `0,0277` | `0,2188` | `0,151` | `42,89 %` | Non |
| *Diffusion ($v$-pred)* | **DDPM Variante C (`4,70 M`)** | `26,20` | `0,0211` | **`0,1922`** | `0,116` | `44,00 %` | **Oui ($K=5$)** |
| *Diffusion Harmonisée* | **DDPM Var. C + Halo-Aware RePaint** | `26,75` | `0,0174` | `0,2063` | `0,069` | `48,22 %` | **Oui ($K=5$)** |
| *Fine-Tuning Phase 2* | **Var. D Fine-Tunée (`LPIPS+Sobel`)** | `26,82` | `0,0188` | **`0,1698`** | `0,088` | `48,56 %` | **Oui ($K=5$)** |
| *Meilleur Diffusion ★* | **Var. D Fine-Tunée + Halo-RePaint** | `27,38` | `0,0165` | `0,1955` | **`0,051`** | `52,44 %` | **Oui ($K=5$)** |
| *Transfer Learning* | **ResNet-18 ImageNet U-Net (`15,6 M`)** | **`28,94`** | **`0,0134`** | **`0,1174`** | `0,057` | **`57,00 %`** | Non |
| *Hybride Two-Stage ★* | **Hybrid TL + Var. D Halo-RePaint ★** | `28,74` | `0,0137` | `0,1503` | `0,052` | `52,78 %` | **Oui ($K=5$) · `NGRDI R²=0,85`** |

* **Compromis Perception–Distorsion (Blau & Michaeli, CVPR 2018) :** `UNet-L1` maximise le PSNR pixel en moyennant les textures (flou sévère : mauvais `LPIPS = 0,2808`, mauvais `FID-512 = 0,225`, faible accord sémantique `34,44 %`). `Pix2Pix cGAN` améliore la netteté (`FID-512 = 0,151`, EuroSAT `42,89 %`) mais dégrade la fidélité radiométrique hors nuages (`MAE_out = 0,0277`). **DDPM + Halo-Aware RePaint** domine sur la qualité distributionnelle (**`FID-512 = 0,069`**), la préservation hors nuages (**`MAE_out = 0,0174`**) et la reconnaissance sémantique aval (**`48,22 %`**), tout en fournissant une carte d'incertitude calibrée.
* **Extension Multi-Échelle `256×256` (`2,56 km × 2,56 km`) :** Restauration sans couture de scènes Sentinel-2 larges par fenêtres glissantes `64×64` pondérées par fenêtre de Hann 2D (`scripts/large_scene_stitching.py`, `MAE_out = 0,0055`, `fig10_repaint_and_256x256_scene.png`).
* **Application Web Interactive (`EcoRestore Studio`) :** Lancer `LANCER_ECORESTORE_STUDIO.bat` (ou `python app/ecorestore_studio.py` sur `http://127.0.0.1:7860`) pour dessiner des nuages personnalisés au pinceau sur une image satellite et comparer en direct sur GPU (`1,27 s`) `Telea` vs `UNet-L1` vs `Pix2Pix cGAN` vs `Halo-Aware RePaint` + carte d'incertitude + Top-3 EuroSAT.

---

## Structure du Dépôt

```text
projet-eco-recon/
├── configs/
│   └── config.yaml                          # Configuration reproductible complète
├── data/
│   ├── dataset.py                           # Datasets PyTorch (Contrôlé, Réaliste, Hybride)
│   └── processed_64/partition_manifest.json # Manifeste figé des 27 ROIs disjointes
├── models/
│   └── ddpm.py                              # U-Net conditionnel + Diffusion Gaussienne (v-prediction, DDIM)
├── training/
│   ├── train.py                             # Entraînement FP16 + EMA des Variantes A, B, C
│   └── train_eurosat.py                     # Entraînement ResNet-18 EuroSAT sur 3 graines (42, 123, 456)
├── evaluation/
│   └── evaluate.py                          # Protocole complet, IC 95% bootstrap, audit mémorisation & figures
├── scripts/
│   ├── prepare_paired_dataset.py            # Extraction appariée 64×64, détecteur de nuages & vérif. visuelle
│   ├── generate_architecture_diagram.py     # Génération du schéma d'architecture annoté
│   └── inference.py                         # Inférence DDIM + carte de variance sur image externe
├── checkpoints/                             # Poids sauvegardés (variant_A/B/C_best.pth, eurosat_seed*.pth)
├── logs/                                    # Historiques JSON d'entraînement et temps GPU consommé
├── results/
│   ├── evaluation/                          # Métriques complètes JSON (full_evaluation_results.json)
│   ├── figures/                             # Figures scientifiques (fig0 à fig8)
│   └── generated_restorations/              # Sorties restaurées organisées + métadonnées + README
├── DATA_CARD.md                             # Fiche de données complète
├── RAPPORT_SCIENTIFIQUE.md                  # Rapport final sous forme d'article scientifique
└── GUIDE_SOUTENANCE_PROF.md                 # Synthèse directe pour la présentation orale
```

---

## Reproduction Complète (Pas à Pas)

```bash
# 1. Préparer les recadrages appariés 64x64 par ROI et vérifier visuellement les masques
python scripts/prepare_paired_dataset.py

# 2. Entraîner le classifieur aval EuroSAT sur 3 graines (42, 123, 456)
python training/train_eurosat.py --epochs 12 --batch-size 256 --seeds 42 123 456

# 3. Entraîner depuis zéro les trois variantes génératives A, B et C (budget identique : 4 500 pas)
python training/train.py --config configs/config.yaml --variant A
python training/train.py --config configs/config.yaml --variant B
python training/train.py --config configs/config.yaml --variant C

# 4. Exécuter l'évaluation complète (Contrôlé + Réaliste + Strates + Bootstrap + Figures)
python evaluation/evaluate.py --config configs/config.yaml
```

---

## Déclaration des Ressources Calcul, Code Existant et Outils IA

- **Temps GPU réellement consommé :** `31,3 minutes` au total sur GPU **NVIDIA GeForce RTX 4050 Laptop (6 Go VRAM, FP16)** :
  - EuroSAT ResNet-18 (3 graines × 12 époques) : `4,81 min`
  - DDPM Variante A (4 500 pas, batch 32) : `8,80 min`
  - DDPM Variante B (4 500 pas, batch 32) : `9,18 min`
  - DDPM Variante C (4 500 pas, batch 32) : `8,51 min`
  - Évaluation DDIM-40 ($K = 5$ échantillons × 600 tuiles de test) : `3,9 min` (`43,3 ms` / échantillon).
- **Code de départ et bibliothèques :** Architecture U-Net inspirée des principes de Ho et al. (DDPM, NeurIPS 2020), Nichol & Dhariwal (ICML 2021) et Salimans & Ho (*v-prediction*, ICLR 2022), réimplémentée en PyTorch natif sans aucun poids génératif préentraîné. Évaluation perceptuelle via `lpips` (Zhang et al., CVPR 2018) et `torchvision.models.resnet18` pour l'évaluateur aval EuroSAT gelé.
- **Déclaration d'assistance IA (conformément aux consignes p. 2) :** Un assistant d'IA générative (Google Antigravity) a été utilisé pour le débogage du pipeline PyTorch, la structuration des scripts d'évaluation statistique par bootstrap et la mise en forme documentaire. L'ensemble des choix expérimentaux, vérifications visuelles et analyses critiques ont été validés sur les données réelles SEN12MS-CR et EuroSAT.
