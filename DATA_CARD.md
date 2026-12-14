# Fiche de Données (Data Card) — EcoRestore Gen (Fiche 08)

## 1. Identification et Sources des Données

| Champ | Description |
| :--- | :--- |
| **Projet** | Fiche 08 — *EcoRestore Gen : Reconstruction de zones nuageuses par diffusion conditionnelle* |
| **Jeu principal (génération / restauration)** | **SEN12MS-CR** (*Cloud Removal in Sentinel-2 Multi-Spectral Imagery*, Ebel et al., IEEE TGRS 2021), sous-ensemble saisonnier **`ROIs2017_winter`** |
| **Modalité retenue** | Optique **Sentinel-2 L1C RGB** : bandes **B4** (Rouge, 665 nm), **B3** (Vert, 560 nm), **B2** (Bleu, 490 nm) à résolution spatiale native de **10 m/pixel** |
| **Jeu applicatif aval (évaluation gelée)** | **EuroSAT RGB** (Helber et al., IEEE JSTARS 2019) — 27 000 tuiles Sentinel-2 `64×64 px` à 10 m/px réparties en 10 classes d'occupation du sol |
| **Licence et redistribution** | SEN12MS-CR est distribué sous licence **CC BY 4.0** (TUM DataTUM) ; EuroSAT sous licence **MIT**. Conformément aux consignes du cours, les archives brutes volumineuses ne sont pas redistribuées dans le dépôt Git ; seuls les scripts reproductibles, le manifeste de partitions (`partition_manifest.json`) et un échantillon organisé des sorties restaurées avec métadonnées sont fournis. |

---

## 2. Prétraitement Radiométrique et Géométrique Documenté

1. **Mise à l'échelle et écrêtage des réflectances (exigence Fiche 08) :**
   - Les nombres numériques bruts Sentinel-2 L1C ($\text{DN} \in [0, 10\,000]$, soit réflectance TOA $R = \text{DN}/10\,000 \in [0, 1]$) présentent plus de $99{,}3\,\%$ des pixels terrestres clairs sous $R = 0{,}30$.
   - Conformément aux standards *Sentinel-2 True Color* (ESA) et à l'échelle radiométrique d'**EuroSAT**, les réflectances sont écrêtées sur **`[0, 3 200] DN`** ($R \in [0, 0{,}32]$) puis projetées linéairement sur $[0, 1]$, et enfin sur $[-1, 1]$ ($x_{\text{ddpm}} = 2x - 1$) pour le processus de diffusion gaussienne.
2. **Recadrages spatiaux natifs `64×64 px` :**
   - Découpage en quadrants natifs **`64×64` pixels** (empreinte au sol de $640\text{ m} \times 640\text{ m}$ à 10 m/px), sans aucun sur-échantillonnage ni sous-échantillonnage destructif, garantissant une correspondance d'échelle exacte avec le classifieur aval EuroSAT (`64×64 px` à 10 m/px).
   - Vérification de propreté des références claires (`s2`) : rejet de tout recadrage de référence présentant plus de $2\,\%$ de nuages résiduels détectés.

---

## 3. Production et Validation Visuelle des Masques de Nuages

Les masques de nuages n'étant pas fournis dans SEN12MS-CR, nous implémentons un **détecteur spectral achromatique déclaré et documenté** opérant uniquement sur l'image RGB non écrêtée $R \in [0, 1]$ :

1. **Score de luminance visible-bleu :** $L(x) = G_{\sigma=1.5}\!\left(0{,}6 \cdot \frac{R_{B4} + R_{B3} + R_{B2}}{3} + 0{,}4 \cdot R_{B2}\right)$ (les nuages diffusent fortement dans le canal bleu $B2$, contrairement aux sols nus arides brillants en rouge $B4$).
2. **Rejet chromatique (blancheur) :** saturation $S(x) = G_{\sigma=1.5}\!\left(\frac{\max_c R_c - \min_c R_c}{\max_c R_c + 10^{-6}}\right) < 0{,}45$.
3. **Seuillage et morphologie :** $M = \text{Dilatation}_{3\times 3}\!\left(\text{Ouverture}_{3\times 3}(\mathbb{I}[L(x) > \tau \wedge S(x) < 0{,}45])\right)$.
4. **Calibration sans fuite de test :** le seuil **$\tau = 0{,}20$** a été sélectionné **exclusivement sur la partition de validation** (jamais sur le test), atteignant une **IoU de `0,599`** vis-à-vis de la différence radiométrique multi-temporelle $(I_{\text{nuageux}} - I_{\text{clair}} > 0{,}08)$ et un taux de faux positifs sur scènes claires limité à **`0,69 %`**.
5. **Vérification visuelle :** documentée dans `results/figures/fig1_cloud_mask_verification.png` sur les trois strates de couverture (`< 30 %`, `30–60 %`, `> 60 %`).

---

## 4. Partition Géographique par ROI et Contrôle des Fuites

Afin d'éliminer toute fuite géographique (*spatial leakage* entre tuiles adjacentes ou chevauchantes), la séparation **Train / Validation / Test** est figée **par région d'intérêt (ROI) entière avant tout découpage** (`data/processed_64/partition_manifest.json`) :

| Partition | Nombre de ROIs (0 chevauchement) | Identifiants des ROIs figés | Recadrages `64×64` (Contrôlé / Réaliste) | Strates `<30%` / `30–60%` / `>60%` (Réaliste) |
| :--- | :---: | :--- | :---: | :---: |
| **Train** | **18 ROIs** (17 actives après filtrage strict) | `ROI_8, 21, 22, 25, 49, 55, 59, 61, 63, 75, 81, 84, 94, 104, 107, 108, 116, 130` | `5 400` / `5 400` | `1 800` / `1 800` / `1 800` |
| **Validation** | **4 ROIs** | `ROI_68, 102, 112, 135` | `450` / `450` | `150` / `150` / `150` |
| **Test (tenu à l'écart)** | **5 ROIs** | `ROI_42, 47, 62, 64, 146` | `600` / `600` | `200` / `200` / `200` |

*Intersection géographique vérifiée programmatiquement :* $\text{ROI}_{\text{train}} \cap \text{ROI}_{\text{val}} = \emptyset$, $\text{ROI}_{\text{train}} \cap \text{ROI}_{\text{test}} = \emptyset$, $\text{ROI}_{\text{val}} \cap \text{ROI}_{\text{test}} = \emptyset$.

---

## 5. Deux Protocoles d'Évaluation Complémentaires

1. **Protocole Contrôlé (`test_controlled.npz`, $N = 600$) :** extraction physique de couches nuageuses réelles (opacité spatiale $\alpha$ et voile spectral $v$ extraits d'autres paires SEN12MS-CR) superposées à des tuiles claires vérifiées des ROIs de test ; le masque $M$ fourni au modèle est recalculé sur l'image composite par le détecteur déclaré (aucun masque oracle). **Vérité terrain exacte** sans biais temporel.
2. **Protocole Réaliste (`test_realistic.npz`, $N = 600$) :** vraies paires multi-temporelles `(s2_cloudy, s2_clear)` issues de dates d'acquisition distinctes sur les 5 ROIs de test. Permet de mesurer la robustesse opérationnelle et le biais induit par les changements saisonniers de réflectance au sol.

---

## 6. Biais Connus, Limites et Éthique d'Usage

- **Biais saisonnier :** le sous-ensemble `ROIs2017_winter` présente des angles solaires plus bas et une végétation hivernale ; la généralisation aux scènes estivales ou tropicales nécessiterait l'inclusion des quatre saisons.
- **Ambiguïté neige / nuage en RGB :** en l'absence des bandes SWIR (`B11`, 1610 nm), une couverture neigeuse dense peut présenter une signature RGB proche d'un nuage bas.
- **Précaution d'interprétation critique :** sous une occultation totale ($>60\,\%$), la sortie d'un modèle de diffusion est une **reconstruction conditionnelle statistiquement plausible** et **non une observation physique directe** ; toute utilisation aval doit être accompagnée de la **carte de variance multi-échantillons** produite par le modèle.
