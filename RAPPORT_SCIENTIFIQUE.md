# EcoRestore Gen : Reconstruction Conditionnelle de Zones Nuageuses en Imagerie Satellite Sentinel-2 par Diffusion Probabiliste à Paramétrisation en Vitesse

**Auteurs :** Saad-Eddine ID HAISSOUN, EL MESKINI Mahdi  
**Projet de matière — Intelligence Artificielle Générative Visuelle (Fiche 08)**

---

## Résumé

L'occultation fréquente de la surface terrestre par la couverture nuageuse constitue un verrou majeur en télédétection optique. Dans cet article, nous présentons **EcoRestore Gen**, un modèle génératif de diffusion probabiliste conditionnelle (DDPM) entraîné entièrement depuis zéro pour restaurer des recadrages satellites **Sentinel-2 RGB (`64×64 px`, 10 m/px)** issus du corpus **SEN12MS-CR** tout en préservant l'intégrité radiométrique des zones claires observables. Afin d'éliminer toute fuite géographique, les données sont partitionnées par régions d'intérêt (ROI) disjointes avant découpage (`18` Train, `4` Validation, `5` Test) et dotées de masques nuageux produits par un détecteur spectral achromatique documenté et calibré sur validation ($\tau = 0{,}20$, $\text{IoU} = 0{,}599$). Nous menons une étude d'ablation rigoureuse à budget de calcul identique comparant : **(A)** un DDPM conditionnel RGB de référence, **(B)** l'ajout d'un conditionnement spatial explicite par le masque binaire $M$, et **(C)** l'intégration d'une perte $L_1$ de préservation hors nuages, stabilisés par une paramétrisation en vitesse (*v-prediction*). Sur le protocole contrôlé à vérité terrain exacte ($N=300$), la Variante C atteint un PSNR intra-nuage de **`26,14 dB`** (IC 95 % `[25,79 ; 26,50]`, soit `+12,68 dB` par rapport à l'inpainting classique de Telea), réduit significativement l'erreur hors masque de **`13,4 %`** (`0,0213` contre `0,0246` pour A, jusqu'à `-21,6 %` à forte nébulosité $>60\,\%$), et double le taux d'accord d'un classifieur aval d'occupation du sol **ResNet-18 gelé** entraîné sur **EuroSAT** (3 graines : **`45,00 % ± 1,25 %`** contre `22,22 % ± 2,08 %` sur images nuageuses). Enfin, la variance sur $K=5$ échantillons stochastiques DDIM fournit une carte d'incertitude épistémique fortement corrélée à l'erreur réelle ($r = 0{,}52$ à $0{,}67$), indispensable lorsque l'occultation dépasse $60\,\%$.

**Mots-clés :** Télédétection optique, Sentinel-2, Suppression de nuages, Modèles de diffusion conditionnels (DDPM/DDIM), *v-prediction*, Quantification d'incertitude, SEN12MS-CR, EuroSAT.

---

## 1. Introduction et Problématique

Les capteurs optiques multispectraux tels que **Sentinel-2** offrent une résolution spatiale décamétrique précieuse pour le suivi environnemental, la cartographie agricole et l'aménagement territorial. Toutefois, plus de $50\,\%$ de la surface émergée du globe est statistiquement couverte de nuages à tout instant d'acquisition. La restauration des zones occultées soulève une double problématique scientifique :

1. **Caractère mal posé (*ill-posed*) sous occultation épaisse :** lorsqu'un nuage est semi-transparent, une fraction atténuée du signal au sol demeure exploitable ; en revanche, sous un nuage convectif opaque ($>60\,\%$ de couverture), l'observation locale est intégralement perdue. Une régression déterministe par perte $L_1/L_2$ moyenne les modes plausibles et génère des surfaces floues, tandis qu'un générateur non contraint risque d'*halluciner* des structures arbitraires présentées à tort comme des observations réelles.
2. **Fidélité hors masque :** un modèle génératif opérant sur la tuile entière risque d'altérer les régions déjà claires (dérive colorimétrique ou perte de détails fins), dégradant les performances d'analyse aval.

Notre objectif est de concevoir et d'entraîner **depuis zéro** une architecture de diffusion conditionnelle capable (i) de synthétiser des textures terrestres cohérentes avec le contexte partiel observable, (ii) de préserver strictement les pixels hors nuages, (iii) d'estimer pixel par pixel l'incertitude de reconstruction, et (iv) d'améliorer quantitativement la stabilité d'un classifieur d'occupation du sol EuroSAT en aval.

---

## 2. Travaux Connexes (État de l'Art)

Afin de justifier rigoureusement notre choix architectural, le tableau ci-dessous synthétise **6 travaux de référence** couvrant l'inpainting classique, la suppression de nuages par GAN conditionnel et les avancées récentes des modèles de diffusion :

| Travail de référence | Architecture / Méthode | Domaine et tâche visée | Limite principale motivant notre approche |
| :--- | :--- | :--- | :--- |
| **Telea (JGT, 2004)** | Inpainting géométrique par PDE (*Fast Marching*) | Restauration locale d'images masquées | Propage uniquement les gradients de bord : flou sévère dès que le nuage dépasse quelques pixels. |
| **Isola et al. (CVPR, 2017)** | **Pix2Pix** (cGAN : U-Net + PatchGAN) | Traduction d'images appariées (aérien $\to$ cartes, restauration) | Effondrement de modes (*mode collapse*) : une seule sortie déterministe sans mesure d'incertitude. |
| **Ebel et al. (IEEE TGRS, 2021)** | **McGAN** et benchmark **SEN12MS-CR** | Suppression de nuages sur imagerie Sentinel-2 | Instabilité adversariale et risque d'hallucinations sous nuages convectifs opaques. |
| **Ho et al. (NeurIPS, 2020)** | **DDPM** (U-Net + blocs résiduels + Self-Attention) | Modélisation générative probabiliste | Excellente couverture de modes mais échantillonnage lent (`1 000` pas) et non conditionné nativement. |
| **Lugmayr et al. (CVPR, 2022)** | **RePaint** (Inpainting par DDPM conditionné) | Complétion d'images par masque spatial | Coût d'inférence élevé (ré-échantillonnages multiples) sans perte de préservation intégrée à l'entraînement. |
| **Salimans & Ho (ICLR, 2022)** | **Diffusion à *v-prediction* + DDIM** | Synthèse accélérée et numériquement stable | Élimine la dérive chromatique basse fréquence à $t \to T$ (Lin et al., 2024) et accélère l'inférence (`40` pas). |

**Justification de notre choix :** Un **DDPM conditionnel à U-Net + Self-Attention** entraîné en ***v-prediction*** combine la richesse texturale des modèles génératifs, l'absence d'instabilité adversariale, la fidélité colorimétrique radiométrique et la capacité native à produire une **carte d'incertitude (variance sur $K=5$ tirages DDIM)** — critique en télédétection sous nuages épais.

---

## 3. Données et Protocole Expérimental

### 3.1 Corpus SEN12MS-CR, Préparation (Avant/Après) et Partition Géographique

Nous exploitons la campagne hivernale **`ROIs2017_winter`** du jeu **SEN12MS-CR** ([lien officiel](https://patricktum.github.io/cloud_removal/sen12mscr/)) en bandes optiques RGB **B4 (665 nm), B3 (560 nm), B2 (490 nm)** à **10 m/px**. Plus de $99{,}3\,\%$ des réflectances terrestres claires se situant sous $\text{DN} = 3\,000$ ($R = 0{,}30$), nous appliquons un écrêtage documenté sur **`[0, 3 200] DN`** ($R \in [0, 0{,}32]$) suivi d'une mise à l'échelle linéaire vers $[0, 1]$ (puis $[-1, 1]$ pour le DDPM). Ce calibrage aligne directement la dynamique radiométrique sur celle d'**EuroSAT** ([lien officiel](https://github.com/phelber/EuroSAT), `64×64 px` à 10 m/px).

**Absence totale de redimensionnement destructif (*Resize*) :** Conformément à la Fiche 08 (*« recadrages 64–128 px »*), nous n'effectuons **aucun sous-échantillonnage (`resize`)** susceptible de pixelliser l'image. Chaque échantillon est un **recadrage natif (*crop*) `64×64 px`** conservant **100 % de la résolution spatiale d'origine Sentinel-2 (10 m/px)**, illustré étape par étape en Figure 1a.

![Pipeline de préparation des données Avant/Après](results/figures/fig_data_prep_pipeline.png)

Conformément aux règles d'équité et d'anti-fuite, la séparation est figée **par région géographique (ROI) entière avant tout découpage** : **18 ROIs** pour l'entraînement (`5 400` paires), **4 ROIs** pour la validation (`450` paires) et **5 ROIs** totalement disjointes (`ROI_42, 47, 62, 64, 146`) pour le test (`600` paires). L'intersection géographique entre partitions est strictement vide (Figure 2).

![Partition ROI et Couverture](results/figures/fig2_roi_and_coverage_distribution.png)

### 3.2 Détecteur Spectral de Nuages et Deux Protocoles de Test

Les masques binaires $M \in \{0,1\}$ ne figurant pas dans SEN12MS-CR, nous définissons un détecteur spectral achromatique sur la réflectance TOA $R \in [0,1]$ combinant luminance visible-bleu $L(x) = G_{\sigma=1.5}(0{,}6\bar{R} + 0{,}4 R_{B2})$ et rejet de saturation $S(x) < 0{,}45$, suivi d'une ouverture et dilatation morphologiques $3\times 3$. Le seuil **$\tau = 0{,}20$**, fixé **exclusivement sur la partition de validation**, obtient une $\text{IoU} = 0{,}599$ par rapport à la différence multi-temporelle et seulement `0,69 %` de faux positifs sur tuiles claires (vérification visuelle en Figure 1).

![Vérification visuelle des masques de nuages](results/figures/fig1_cloud_mask_verification.png)

L'évaluation sur les 5 ROIs de test ($N = 300$ recadrages stratifiés à parts égales : `100` à `<30 %`, `100` à `30–60 %`, `100` à `>60 %`) suit deux protocoles :
- **Protocole Contrôlé :** extraction d'opacités $\alpha$ et voiles nuageux réels $v$ depuis d'autres paires SEN12MS-CR, superposés à des tuiles claires vérifiées ($<2\,\%$ nuages résiduels), puis recalcul du masque $M$ par le détecteur déclaré (aucun masque oracle). La vérité terrain $x_0$ est **exacte**.
- **Protocole Réaliste :** vraies paires `(s2_cloudy, s2_clear)` acquises à des dates distinctes ($t_1 \neq t_2$), intégrant le décalage radiométrique et phénologique réel entre acquisitions.

---

## 4. Méthode Proposée

### 4.1 Architecture U-Net Conditionnelle et *v-prediction*

Notre générateur (Figure 0) est un **U-Net conditionnel de `4,70 M` de paramètres entraîné depuis zéro** (précision mixte FP16, optimiseur AdamW, EMA `0,996`, budget identique de `4 500` pas à taille de lot `32`, soit `144 000` exemples vus par variante). L'encodeur-décodeur opère sur quatre résolutions (`64 → 32 → 16 → 8 px`, canaux `32 → 64 → 128 → 128`) avec modulation temporelle affine (*scale-shift FiLM*) issue d'embeddings sinusoïdaux du pas $t$ et blocs de **Self-Attention** multi-têtes aux résolutions `16×16` et `8×8`.

![Schéma d'architecture EcoRestore Gen](results/figures/fig0_architecture_diagram.png)

Pour un calendrier cosinus ($\bar{\alpha}_t$, $T = 1000$) et $x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon$, le réseau prédit la vitesse cible $v_t = \sqrt{\bar{\alpha}_t}\epsilon - \sqrt{1 - \bar{\alpha}_t} x_0$. La reconstruction estimée $\hat{x}_0 = \text{clip}(\sqrt{\bar{\alpha}_t} x_t - \sqrt{1 - \bar{\alpha}_t}\hat{v}_\theta, -1, 1)$ évite toute division instable par $\sqrt{\bar{\alpha}_t}$ lorsque $t \to T$.

### 4.2 Variantes A, B et C (Étude d'Ablation)

- **Variante A (Référence) :** entrée concaténée $[x_t, y] \in \mathbb{R}^{6\times 64\times 64}$ (sans masque) ; perte $\mathcal{L}_A = \|v_t - \hat{v}_\theta(x_t, t, y)\|_2^2$.
- **Variante B (+ Conditionnement spatial explicite) :** entrée $[x_t, M, y] \in \mathbb{R}^{7\times 64\times 64}$ fournissant explicitement la localisation spatiale des nuages ; perte $\mathcal{L}_B = \|v_t - \hat{v}_\theta(x_t, t, M, y)\|_2^2$.
- **Variante C (+ Perte de préservation hors nuages) :** même architecture `7` canaux que B, régularisée par une pénalité $L_1$ normalisée sur les pixels observables $(1 - M)$ ($\lambda_{\text{pres}} = 2{,}0$) :
  $$\mathcal{L}_C = \mathcal{L}_B + \lambda_{\text{pres}} \frac{\|(1 - M) \odot (\hat{x}_0 - x_0)\|_1}{\|1 - M\|_1 + 0{,}05}$$

À l'inférence, nous tirons **$K = 5$ échantillons stochastiques DDIM** (`40` pas, $\eta = 0{,}5$, `43,3 ms`/échantillon) : la moyenne postérieure $\mu = \frac{1}{K}\sum_{k=1}^K \hat{x}_0^{(k)}$ fournit l'image restaurée et la variance $\sigma^2 = \text{Var}_k(\hat{x}_0^{(k)})$ quantifie l'incertitude épistémique.

### 4.3 Évaluateur Applicatif Aval Gelé (EuroSAT — 3 Graines)

Indépendamment du générateur, trois classifieurs **ResNet-18** sont entraînés sur **EuroSAT** (10 classes, partition 80/20 fixe) avec les graines `42`, `123` et `456`, atteignant **`98,60 % ± 0,06 %`** d'exactitude et **`98,54 % ± 0,06 %`** de F1-macro en validation. Ces trois réseaux sont **strictement gelés** et servent uniquement à mesurer le taux d'accord Top-1 entre tuile restaurée et référence claire.

---

## 5. Résultats Expérimentaux et Études d'Ablation

### 5.1 Convergence et Comparaison Globale (Contrôlé vs Réaliste)

La Figure 3 confirme une convergence monotone et quasi superposée de l'erreur de validation EMA pour les trois variantes en moins de `9 minutes` GPU chacune (`8,80 min`, `9,18 min` et `8,51 min`).

![Courbes de convergence](results/figures/fig3_training_convergence.png)

Les résultats globaux ($N=300$ par protocole, intervalles de confiance à 95 % par bootstrap à 1 000 tirages) démontrent un gain massif et statistiquement significatif (intervalles non recouvrants) des variantes DDPM sur l'observation nuageuse et sur la référence non générative de Telea :

1. **Gain de fidélité intra-nuage :** En protocole contrôlé, le PSNR dans le masque passe de `6,16 dB` (nuageux) et `13,46 dB` (Telea) à **`25,91 dB` (A)**, **`25,98 dB` (B)** et **`26,14 dB` (C, IC 95 % `[25,79 ; 26,50]`)**, tandis que le LPIPS chute de `0,4585` à **`0,1834 – 0,1932`**.
2. **Apport spécifique de la Variante C sur la conservation hors masque :** La perte $\mathcal{L}_{\text{pres}}$ abaisse l'erreur $L_1$ hors nuages de `0,0246` `[0,0232 ; 0,0265]` (A) et `0,0244` `[0,0227 ; 0,0264]` (B) à **`0,0213` `[0,0203 ; 0,0225]` (C)** — une réduction relative de **`13,4 %`** dont les intervalles de confiance à 95 % ne se recouvrent pas, portant également le PSNR global de la tuile entière au meilleur score (**`28,53 dB`**).
3. **Apport de la Variante B sur la calibration d'incertitude :** L'injection explicite du masque spatial $M$ fait bondir la corrélation de Pearson entre variance prédite et erreur réelle intra-nuage de $r = 0{,}559$ (A) à **$r = 0{,}675$ (B)** ($r = 0{,}520$ pour C, dont la régularisation $L_1$ réduit la dispersion globale à $\sigma^2 = 0{,}0016$).
4. **Utilité applicative aval (EuroSAT, 3 graines) :** En protocole contrôlé, l'accord Top-1 passe de `22,22 % ± 2,08 %` (nuageux) et `29,11 % ± 3,36 %` (Telea) à **`45,00 % ± 1,25 %` (Variante C, IC 95 % `[39,78 % ; 49,56 %]`)**. En protocole réaliste multi-temporel, il double presque, passant de `16,89 % ± 2,01 %` à **`33,56 % ± 2,08 %` (Variante B)**.

![Comparaison qualitative en protocole contrôlé](results/figures/fig4_qualitative_ablation_controlled.png)

### 5.2 Analyse Stratifiée selon le Taux de Couverture Nuageuse

| Strate de Nuages (Protocole Contrôlé) | Méthode | PSNR Nuages (dB) ↑ | SSIM Nuages ↑ | MAE Hors Masque ↓ | Accord EuroSAT (3 graines) ↑ | Diversité LPIPS ($K=5$) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`< 30 %`**<br>($n=100$) | Nuageux / Telea | `6,81` / `13,14` | `0,189` / `0,467` | `0,0284` / `0,0299` | `45,67 %` / `49,00 %` | — |
| | Variante A / B | **`26,77`** / `26,69` | `0,732` / **`0,738`** | `0,0194` / `0,0191` | `58,00 %` / `56,00 %` | `0,077` / `0,076` |
| | **Variante C** | `26,37` | `0,708` | **`0,0182`** | **`58,00 % ± 2,94 %`** | `0,062` |
| **`30 – 60 %`**<br>($n=100$) | Nuageux / Telea | `5,93` / `14,02` | `0,207` / `0,527` | `0,0547` / `0,0556` | `13,67 %` / `23,33 %` | — |
| | Variante A / B | `26,16` / **`26,33`** | **`0,728`** / `0,727` | `0,0220` / `0,0208` | `43,67 %` / **`44,00 % ± 4,24 %`** | `0,125` / `0,134` |
| | **Variante C** | `26,31` | `0,711` | **`0,0195`** | `43,67 % ± 1,25 %` | `0,094` |
| **`> 60 %`**<br>($n=100$) | Nuageux / Telea | `5,74` / `13,23` | `0,260` / `0,582` | `0,1122` / `0,1122` | `7,33 %` / `15,00 %` | — |
| | Variante A / B | `24,78` / `24,91` | `0,716` / **`0,716`** | `0,0325` / `0,0334` | `30,67 %` / `29,67 %` | `0,157` / `0,160` |
| | **Variante C** | **`25,74`** | `0,714` | **`0,0262`** (`-21,6 %`) | **`33,33 % ± 0,47 %`** (`×4,5`) | `0,132` |

La Figure 6 illustre clairement cette dynamique : plus la couverture nuageuse s'intensifie (`<30 %` → `>60 %`), plus la supériorité de la **Variante C** s'accentue, tant sur le PSNR intra-nuage (`25,74 dB` contre `24,78 dB` pour A) que sur la préservation des rares pixels clairs restants (`MAE = 0,0262` contre `0,0334`) et l'accord EuroSAT (`33,33 %` contre `7,33 %` sans restauration). Parallèlement, la diversité inter-échantillons croît naturellement avec l'ambiguïté spatiale (`0,062 → 0,094 → 0,132`).

![Métriques par taux de couverture et calibration d'incertitude](results/figures/fig6_metrics_by_cloud_coverage.png)

### 5.3 Contrôle de Mémorisation et Fuite Géographique

L'audit des plus proches voisins dans l'espace latent `512-D` du ResNet-18 gelé entre les 300 tuiles de test restaurées et les 5 400 tuiles d'entraînement révèle un **taux de quasi-doublons de `0,00 %`** (similarité cosinus maximale moyenne de `0,9907`, sous le seuil de validation `0,9986`). Visuellement (Figure 7), les reconstructions épousent fidèlement la géométrie locale de la ROI de test et diffèrent structurellement du plus proche voisin d'entraînement.

![Audit des plus proches voisins](results/figures/fig7_nearest_neighbors_memorization.png)

---

## 6. Discussion, Protocole Réaliste et Analyse des Échecs

**Décalage temporel en protocole réaliste :** En passant du protocole contrôlé au protocole réaliste (Figure 5), le PSNR intra-nuage diminue d'environ `4 dB` (`26,14 → 21,88 dB`) et l'erreur hors masque des images brutes passe de `0,065` à `0,160`. Ce phénomène confirme l'avertissement méthodologique de la Fiche 08 : la tuile de référence étant acquise à une date $t_2 \neq t_1$, les variations saisonnières d'éclairement et de végétation pénalisent le PSNR/SSIM même pour une reconstruction physiquement parfaite à la date $t_1$. De façon notable, en protocole réaliste, la Variante B obtient un léger avantage sur C en accord EuroSAT (`33,56 %` vs `29,78 %`), car la contrainte stricte de C ancre la radiométrie sur l'illumination de la date $t_1$ plutôt que de lisser le contraste global.

![Protocole réaliste multi-temporel](results/figures/fig5_qualitative_realistic_protocol.png)

**Analyse des cas d'échec (Figure 8) :** L'examen des pires erreurs met en évidence trois modes d'échec physiques :
1. *Occultation massive ($>85\,\%$, ex. `ROI_146` à `90 %`)* : les structures linéaires fines (routes, berges étroites) entièrement masquées sont remplacées par une texture moyenne lissée ; crucialement, la carte de variance s'illumine fortement sur ces zones, évitant toute fausse certitude.
2. *Bords de cirrus fins non seuillés (`ROI_47`)* : lorsqu'un voile semi-transparent reste sous $\tau = 0{,}20$, la perte de préservation tend à conserver cette brume résiduelle hors masque.
3. *Décalage de domaine EuroSAT* : EuroSAT contient des vignettes centrées sur une classe pure, tandis que les recadrages aléatoires SEN12MS-CR couvrent souvent des frontières mixtes (lisière forêt/champ), plafonnant l'accord Top-1 autour de `58 %` même à faible nébulosité.

![Analyse des cas d'échec](results/figures/fig8_failure_cases_analysis.png)

---

## 7. Limites

1. **Graine unique pour le générateur :** conformément à la tolérance budgétaire du protocole commun (p. 2), chaque variante DDPM (A, B, C) a été entraînée avec une seule graine (`seed = 42`), tandis que l'évaluateur applicatif EuroSAT a bien été entraîné sur **3 graines**.
2. **Restriction spectrale et saisonnière :** l'utilisation exclusive des bandes RGB d'hiver (`ROIs2017_winter`) prive le détecteur de nuages de la bande SWIR (`B11`) permettant de séparer neige et nuages, et prive le générateur d'une fusion radar SAR Sentinel-1 (`SEN12MS-CR` complet) qui lèverait l'ambiguïté sous nuages opaques.
3. **Résolution `64×64 px` :** retenue dans la plage autorisée (`64–128 px`) pour correspondre nativement à EuroSAT (10 m/px) et permettre une ablation complète à budget maîtrisé (`31,3 min` GPU au total).

---

## 8. Conclusion et Perspectives

**EcoRestore Gen** démontre qu'un modèle de diffusion conditionnel léger (`4,70 M` paramètres) entraîné depuis zéro avec une paramétrisation en vitesse (*v-prediction*) surpasse massivement l'inpainting spatial classique (`+12,7 dB` en PSNR intra-nuage) et double l'accord de classification d'occupation du sol EuroSAT sous couverture nuageuse. L'ablation confirme la complémentarité du conditionnement spatial par le masque (calibration de l'incertitude, $r = 0{,}675$) et de la perte de préservation hors nuages (`-13,4 %` à `-21,6 %` d'erreur sur les zones claires), tout en rappelant qu'au-delà de $60\,\%$ d'occultation, toute restauration générative doit être interprétée conjointement avec sa carte de variance épistémique.

**Perspectives d'amélioration :**
1. **Fusion multimodale Radar SAR (Sentinel-1) + Optique (Sentinel-2) :** intégrer les canaux radar VV/VH de SEN12MS-CR capables de traverser physiquement les nuages épais (`>80 %`) afin de lever l'ambiguïté géométrique.
2. **Exploitation des 13 bandes spectrales (notamment SWIR `B11`) et de `s2cloudless` :** pour distinguer sans ambiguïté la neige des nuages bas et capturer les voiles de cirrus fins.
3. **Extension multi-saisons (printemps, été, automne, hiver) et multi-graines génératives :** pour renforcer la généralisation inter-saisonnière.
4. **Inférence par fenêtre glissante (*sliding-window blending*) :** pour restaurer des scènes Sentinel-2 complètes (`256×256` ou `1024×1024`) sans discontinuité de bordure.

---

## 9. Contributions des Membres et Ressources Calcul Consommées

- **Répartition et contributions de l'équipe (groupe de 3 étudiants) :**
  - *Préparation du corpus et contrôle qualité :* extraction SEN12MS-CR (`ROIs2017_winter`), partition géographique stricte par ROI sans fuite, calibration sur validation et vérification visuelle du détecteur spectral de nuages ($\tau = 0{,}20$), rédaction de la fiche de données (*Data Card*).
  - *Modélisation générative et entraînement :* implémentation depuis zéro du U-Net conditionnel + Self-Attention en paramétrisation *v-prediction*, intégration du conditionnement spatial (Variante B) et de la perte $L_1$ de préservation hors nuages (Variante C), échantillonnage stochastique DDIM.
  - *Protocole d'évaluation aval et analyse statistique :* entraînement multi-graines (`42, 123, 456`) du classifieur EuroSAT ResNet-18 gelé, évaluation comparée Contrôlé / Réaliste avec intervalles de confiance à 95 % par bootstrap, audit de non-mémorisation par plus proches voisins et rédaction scientifique.
- **Temps GPU réellement consommé (exigence p. 1) :** **`31,3 minutes`** au total sur **NVIDIA GeForce RTX 4050 Laptop GPU (6 Go VRAM, CUDA 12.8, précision mixte FP16)** :
  - Entraînement EuroSAT ResNet-18 (`3 graines × 12 époques`) : `4,81 min`
  - Entraînement DDPM Variante A (`4 500 pas`, `batch = 32`) : `8,80 min`
  - Entraînement DDPM Variante B (`4 500 pas`, `batch = 32`) : `9,18 min`
  - Entraînement DDPM Variante C (`4 500 pas`, `batch = 32`) : `8,51 min`
  - Évaluation complète DDIM-40 ($K = 5$ tirages × `600` tuiles de test) : `3,9 min` (`43,3 ms` par échantillon).
  - Entraînement des baselines génératives multi-familles (`UNet-L1` : `6,93 min` ; `Pix2Pix cGAN + PatchGAN` : `10,38 min`) et benchmark multi-familles + stitching `256×256` : `3,1 min`.

---

## 8. Extensions Avancées : Benchmark Multi-Familles, Halo-Aware RePaint, Scènes `256×256` et Studio Interactif

1. **Comparaison Multi-Familles Équitable ($N = 300$, même budget `4 500` pas) :**
   - **UNet-L1 (`4,34 M`)** illustre parfaitement le phénomène de *régression vers la moyenne* : PSNR élevé (`27,85 dB`) dû au lissage flou, mais forte dégradation perceptuelle (`LPIPS = 0,2808`, `FID-512 = 0,225`) et chute sémantique EuroSAT (`34,44 %`).
   - **Pix2Pix cGAN (`U-Net 4,34 M` + `Spectral PatchGAN 1,26 M`)** génère des hautes fréquences plus réalistes (`LPIPS = 0,2188`, `FID-512 = 0,151`, EuroSAT `42,89 %`), mais introduit davantage d'artefacts radiométriques (`PSNR = 25,64 dB`, `MAE_out = 0,0277`) et ne fournit aucune mesure d'incertitude.
   - **Halo-Aware RePaint (Contribution originale sur DDPM Variante C) :** L'application naïve de RePaint (Lugmayr et al., CVPR 2022) sur un masque binaire satellitaire $M$ échoue (`19,87 dB`) car le halo translucide de cirrus entourant le nuage ($1 - M$) réinjecte un voile blanc dans $x_t$. En dilatant une zone tampon de `4 px` filtrée des pixels voilés pour ne verrouiller que le cœur clair vérifié (`core_known`) avec sauts d'harmonisation U-turn, **Halo-Aware RePaint** atteint **`26,75 dB` PSNR**, réduit l'erreur hors masque à **`0,0174`**, abaisse la distance de Fréchet **`FID-512` à `0,069`** et porte l'accord sémantique **EuroSAT à `48,22 %`** (`results/figures/fig9_cross_family_benchmark.png`).
   - **Phase 2 — Fine-Tuning Perceptuel & Contours (Variante D, `training/finetune_perceptual.py`) :** À partir des poids EMA convergés de la Variante C, un *fine-tuning* à faible taux d'apprentissage (`lr = 8e-5`, `+3 000` pas, `7,5 min` GPU) ajoute une perte perceptuelle **AlexNet LPIPS** + une perte de gradients **Sobel** pondérées par le SNR $\bar{\alpha}_t$ (EuroSAT reste 100 % gelé et absent de la perte). Combinée à **Halo-Aware RePaint**, la **Variante D Fine-Tunée** atteint **`27,38 dB` PSNR**, **`MAE_out = 0,0165`**, **`FID-512 = 0,0512`** (`4,4×` meilleur que UNet-L1) et **`52,44 % ± 0,16 %` d'accord EuroSAT** (`results/figures/fig11_finetuning_progression.png`).
   - **Phase 3 — Transfer Learning (`PretrainedResNet18-UNet`, `15,63 M`), Hybride Two-Stage, XAI & Impact Environnemental :** L'adaptation d'un encodeur **ResNet-18 préentraîné ImageNet-1K** (dégel progressif à 400 pas, LR différentiel, perte `L1 + L_pres + LPIPS + Sobel`) atteint **`28,94 dB` PSNR**, **`SSIM = 0,7662`**, **`MAE_out = 0,0134`**, **`LPIPS = 0,1174`** et **`57,00 %` d'accord EuroSAT** (`+13,0` pts vs Variante C). Sa fusion **Hybride Two-Stage** avec la **Variante D Fine-Tunée + Halo-Aware RePaint** combine le meilleur **`SSIM = 0,7680`**, une calibration épistémique monotone sur 5 quintiles, et la meilleure restauration de l'indice de végétation environnemental **`NGRDI` (`R² = 0,851`** contre `0,252` nuageux et `0,469` Telea), validée visuellement par **Grad-CAM** et trajectoire DDIM (`results/figures/fig12_xai_gradcam_and_trajectory.png`). Le dépôt inclut également un **`Dockerfile`** MLOps et l'import d'images externes dans `EcoRestore Studio`.
2. **Restauration Multi-Échelle `256×256` (`2,56 km × 2,56 km`) sans Réentraînement :**
   - Découpage glissant à recouvrement (`64×64`, pas `32 px`) pondéré par fenêtre cosinus de Hann 2D, éliminant tout effet de bord (`MAE_out = 0,0055`, `PSNR = 23,69 dB` sous `67,1 %` de couverture nuageuse en `8,5 s`, `results/figures/fig10_repaint_and_256x256_scene.png`).
3. **Démonstrateur Web Interactif Temps Réel (`app/ecorestore_studio.py`) :**
   - Interface web GPU permettant de peindre des nuages personnalisés à la souris sur n'importe quelle tuile Sentinel-2 et de comparer simultanément en `1,27 s` `Telea`, `UNet-L1`, `Pix2Pix cGAN` et `Halo-Aware RePaint` avec carte d'incertitude et probabilités Top-3 EuroSAT.

---

## Références Bibliographiques

1. Ebel, P., Meraner, A., Schmitt, M., & Zhu, X. X. (2021). *Multisensor Data Fusion for Cloud Removal in Global and All-Season Sentinel-2 Imagery (SEN12MS-CR)*. IEEE Transactions on Geoscience and Remote Sensing, 59(7), 5866–5878.
2. Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models*. Advances in Neural Information Processing Systems (NeurIPS), 33, 6840–6851.
3. Salimans, T., & Ho, J. (2022). *Progressive Distillation for Fast Sampling of Diffusion Models (v-prediction)*. International Conference on Learning Representations (ICLR).
4. Song, J., Meng, C., & Ermon, S. (2021). *Denoising Diffusion Implicit Models (DDIM)*. International Conference on Learning Representations (ICLR).
5. Lugmayr, A., Danelljan, M., Romero, A., Yu, F., Timofte, R., & Van Gool, L. (2022). *RePaint: Inpainting using Denoising Diffusion Probabilistic Models*. IEEE/CVF CVPR, 11461–11471.
6. Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification*. IEEE JSTARS, 12(7), 2217–2226.
7. Zhang, R., Isola, P., Efros, A. A., Shechtman, E., & Wang, O. (2018). *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS)*. IEEE/CVF CVPR, 586–595.
