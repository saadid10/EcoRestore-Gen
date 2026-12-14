# Dossier des Données Produites — EcoRestore Gen (Fiche 08)

Ce dossier contient les sorties restaurées produites par **EcoRestore Gen — Variante C** (*DDPM conditionnel entraîné depuis zéro + conditionnement spatial explicite par le masque $M$ + perte de préservation hors nuages $\mathcal{L}_{\text{pres}}$*), évaluées sur les **5 régions géographiques (ROIs) tenues à l'écart du jeu de test** (`ROI_42`, `ROI_47`, `ROI_62`, `ROI_64`, `ROI_146`).

## Organisation du Dossier

```text
generated_restorations/
├── README.md                     # Ce fichier de documentation
├── controlled/                   # Protocole Contrôlé (vérité terrain exacte)
│   ├── metadata.json             # Métadonnées, ROI, taux de nuages et hyperparamètres DDIM
│   ├── lt30/                     # Couverture nuageuse < 30 % (.png + _bundle.npz)
│   ├── 30_60/                    # Couverture nuageuse 30 % – 60 % (.png + _bundle.npz)
│   └── gt60/                     # Couverture nuageuse > 60 % (.png + _bundle.npz)
└── realistic/                    # Protocole Réaliste (vraies paires multi-temporelles SEN12MS-CR)
    ├── metadata.json             # Métadonnées, ROI, taux de nuages et hyperparamètres DDIM
    ├── lt30/
    ├── 30_60/
    └── gt60/
```

## Format des Fichiers Réutilisables

- **`*_restored.png`** : image satellite RGB (`64×64 px`, 10 m/px) restaurée (moyenne postérieure sur $K = 5$ échantillons stochastiques DDIM).
- **`*_bundle.npz`** : archive NumPy compressée contenant :
  - `restored` : `(3, 64, 64)` `float32` $\in [0, 1]$ — reconstruction moyenne sur $K=5$ réalisations DDIM.
  - `uncertainty_var` : `(3, 64, 64)` `float32` — variance pixel-à-pixel sur $K=5$ réalisations (carte d'incertitude épistémique).
  - `cloudy` : `(3, 64, 64)` `float32` $\in [0, 1]$ — observation nuageuse d'entrée.
  - `clear_ref` : `(3, 64, 64)` `float32` $\in [0, 1]$ — référence claire associée (pour évaluation uniquement).
  - `mask` : `(1, 64, 64)` `uint8` $\in \{0, 1\}$ — masque binaire produit par le détecteur spectral déclaré ($\tau = 0{,}20$).

## Paramètres de Génération

- **Architecture :** U-Net conditionnel $v$-prédiction (`4,70 M` paramètres), entraîné **depuis zéro** (`seed = 42`, EMA `0,996`).
- **Échantillonnage :** `DDIM` à `40` pas ($\eta = 0{,}5$, $K = 5$ échantillons indépendants par tuile).
- **Licence :** Les données sources brutes SEN12MS-CR (CC BY 4.0, TUM) ne sont pas redistribuées intégralement ; seuls ces échantillons restaurés d'évaluation et leurs métadonnées sont inclus à des fins de reproductibilité académique.
